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
