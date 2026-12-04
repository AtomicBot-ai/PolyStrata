#include "qwen4_ops.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstring>
namespace strata::poly::q4_device {
#include "../../metal/src/poly/qwen4.metal"
}
void strata::poly::q4_run(void* stream, unsigned groups, Q4Args a) {
    q4_device::Q4Args args;
    static_assert(sizeof(args) == sizeof(a));
    std::memcpy(&args, &a, sizeof(a));
    q4_device::q4_op<<<groups, 256, 0, static_cast<cudaStream_t>(stream)>>>(args);
}

#if !defined(STRATA_USE_HIP)
namespace strata::poly {
// Two top-eight lists, each distinct. Put a shared expert's second
// activation immediately after its first. Keep Poly's original output
// indices and resolve addresses through the current slot table on device.
static __global__ void plan_pair(Q4PairPlan* p, const void* const* slots, const int* ids, int entries) {
    int i = threadIdx.x;
    int id = i < entries ? ids[i] : -1;
    int other = -1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = i < 8 ? j + 8 : j;
        if (k < entries && ids[k] == id) other = k;
    }
    unsigned first = __ballot_sync(0xffffffffu, i < entries && (i < 8 || other < 0));
    unsigned twice = __ballot_sync(0xffffffffu, i < 8 && other >= 0);
    if (!i) {
        p->count = __popc(first);
        p->start[__popc(first)] = entries;
    }
    if (!(first & (1u << i))) return;
    unsigned before = (1u << i) - 1;
    int g = __popc(first & before);
    int at = g + __popc(twice & before);
    p->ptr[g] = reinterpret_cast<unsigned long long>(slots[id]);
    p->start[g] = at;
    p->dst[at] = i;
    p->token[at] = i / 8;
    if (other >= 0) {
        p->dst[at + 1] = other;
        p->token[at + 1] = 1;
    }
}

void q4_plan_pair(void* stream, Q4PairPlan* plan, const void* const* slots, const int* ids, int entries) {
    plan_pair<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(plan, slots, ids, entries);
}
} // namespace strata::poly
#endif

#if !defined(STRATA_USE_HIP)
#include <cub/block/block_scan.cuh>
namespace strata::poly {
static __global__ void identity_pages(int* pages, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) pages[i] = i;
}

void q4_pages(void* stream, int* pages, int n) {
    identity_pages<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(pages, n);
}

// Preserve Poly's exact pool rule: 512 complete groups of four, ties in
// chronological order, then the current causal group (one to four cells).
// Strata's attention consumes ascending cell IDs and the live count per row.
static __global__ void compact_cells(const float* scores, int stride, const long long* live, int pos,
                                     int* ids, int* steps) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ int hist[256], digit, remaining;
    int i = threadIdx.x, row = blockIdx.x;
    int last = (live ? int(*live) : pos) + row, count = last / 4;
    scores += size_t(row) * stride;
    ids += row * 2052;
    steps += row * 4;
    int full = min(count, 512), tail = last % 4 + 1;
    if (!i) {
        steps[0] = last;
        steps[1] = last + 1;
        steps[2] = (last + 1) / 4;
        steps[3] = full * 4 + tail;
    }
    if (i < tail) ids[full * 4 + i] = count * 4 + i;
    if (count <= 512) {
        for (int j = i; j < count * 4; j += 256) ids[j] = j;
        return;
    }
    unsigned prefix = 0, mask = 0;
    int need = 512;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[i] = 0;
        __syncthreads();
        for (int j = i; j < count; j += 256) {
            unsigned k = __float_as_uint(scores[j]);
            if ((k & mask) == prefix) atomicAdd(hist + ((k >> shift) & 255), 1);
        }
        __syncthreads();
        int n = hist[255 - i], above;
        Scan(temp).ExclusiveSum(n, above);
        if (above < need && need <= above + n) {
            digit = 255 - i;
            remaining = need - above;
        }
        __syncthreads();
        prefix |= unsigned(digit) << shift;
        mask |= 255u << shift;
        need = remaining;
        __syncthreads();
    }
    int lo = int((long long)count * i / 256), hi = int((long long)count * (i + 1) / 256);
    int equal = 0, greater = 0, before, offset;
    for (int j = lo; j < hi; ++j) {
        unsigned k = __float_as_uint(scores[j]);
        equal += k == prefix;
        greater += k > prefix;
    }
    Scan(temp).ExclusiveSum(equal, before);
    __syncthreads();
    int take = min(equal, max(0, need - before));
    Scan(temp).ExclusiveSum(greater + take, offset);
    for (int j = lo; j < hi; ++j) {
        unsigned k = __float_as_uint(scores[j]);
        if (k > prefix || (k == prefix && take > 0)) {
            if (k == prefix) --take;
            reinterpret_cast<int4*>(ids)[offset++] = make_int4(4*j, 4*j+1, 4*j+2, 4*j+3);
        }
    }
}

void q4_cells(void* stream, const float* scores, int stride, const long long* live, int pos, int n,
              int* ids, int* steps) {
    compact_cells<<<n, 256, 0, static_cast<cudaStream_t>(stream)>>>(scores, stride, live, pos, ids, steps);
}
} // namespace strata::poly
#endif
