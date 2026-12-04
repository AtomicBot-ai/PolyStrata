// Shared Metal/CUDA operations for Qwen4-35B. One group per stream or token.
// The host checks the fixed geometry before dispatch.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define HALF half
#define BITS(x) as_type<uint>(x)
#define WARP_SUM(x) simd_sum(x)
#define PTR device
#define LOCAL threadgroup
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define ENTRY                                                                                                          \
    kernel void q4_op(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],                     \
                      uint b [[threadgroup_position_in_grid]])
#else
#define HALF __half
#define BITS(x) __float_as_uint(x)
__device__ float warp_sum(float x) {
    for (int d = 16; d; d /= 2)
        x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}
#define WARP_SUM(x) warp_sum(x)
#define PTR
#define LOCAL __shared__
#define SYNC __syncthreads()
#define ENTRY __global__ void q4_op(Q4Args a)
#endif
struct Q4Args {
    PTR float *x, *y, *z, *w, *u, *v;
    int op, n, pos, stride;
    float theta;
};
ENTRY {
#ifndef __METAL_VERSION__
    unsigned i = threadIdx.x, b = blockIdx.x;
#endif
    LOCAL float tmp[256];
    const unsigned h = b % 4, t = b / 4, base = b * 2048;
    if (a.op == 0 || a.op == 4) {
        // Independent RMS per stream. The learned scale differs across streams.
        float sum = 0;
        for (unsigned j = i; j < 2048; j += 256) {
            float x = a.x[base + j];
            sum += x * (a.op == 0 ? x : a.y[base + j]);
        }
        tmp[i] = sum;
        SYNC;
        for (unsigned d = 128; d; d /= 2) {
            if (i < d)
                tmp[i] += tmp[i + d];
            SYNC;
        }
        if (a.op == 0) {
            float s = 1.f / sqrt(tmp[0] / 2048.f + 1.e-6f);
            for (unsigned j = i; j < 2048; j += 256)
                a.z[base + j] = a.x[base + j] * s * a.y[h * 2048 + j];
        } else {
            float s = tmp[0] / sqrt(2048.f);
            float g = s == 0 ? 0 : copysign(sqrt(fmax(fabs(s), 1.e-6f)), s);
            for (unsigned j = i; j < 2048; j += 256)
                a.z[base + j] = a.w[t * 2048 + j] / (1.f + exp(-g));
        }
    } else if (a.op == 1) { // LowSilu
        float x = .25f * a.x[b * 256 + i];
        a.x[b * 256 + i] = x / (1.f + exp(-x));
    } else if (a.op == 2) { // MixStreams
        for (unsigned j = i; j < 2048; j += 256) {
            float s = 0;
            for (unsigned k = 0; k < 4; ++k) {
                unsigned p = b * 8192 + k * 2048 + j;
                s += a.x[p] / (1.f + exp(-a.y[p]));
            }
            a.z[b * 2048 + j] = .25f * s;
        }
    } else if (a.op == 3) { // Inject
        float s = 2.f / (1.f + exp(-.25f * a.y[b]));
        for (unsigned j = i; j < 2048; j += 256)
            a.x[base + j] += s * a.z[t * 2048 + j];
    } else if (a.op == 5) { // PleConv
        // Dilated causal convolution. Each lane owns its channel's nine samples.
        unsigned j = b * 256 + i;
        for (int r = 0; r < a.n; ++r) {
            float sum = a.w[4 * j + 3] * a.y[r * 8192 + j];
            for (int k = 0; k < 3; ++k)
                sum += a.w[4 * j + k] * a.u[3 * k * 8192 + j];
            for (int k = 0; k < 8; ++k)
                a.u[k * 8192 + j] = a.u[(k + 1) * 8192 + j];
            a.u[8 * 8192 + j] = a.y[r * 8192 + j];
            a.x[r * 8192 + j] += a.z[r * 8192 + j] + sum / (1.f + exp(-sum));
        }
    } else if (a.op == 6) { // StoreIndex
        // Keep the raw keys. A rejected token can complete a pool, but its
        // summary is invisible until the replacement fourth key overwrites it.
        a.y[(a.pos + b) * 256 + i] = i < 128 ? float(HALF(a.x[b * 128 + i])) : 0.f;
    } else if (a.op == 7) { // PoolIndex
        unsigned end = a.pos + b;
        if ((end & 3) != 3)
            return;
        unsigned first = end - 3;
        float x = 0;
        if (i < 128)
            for (unsigned j = 0; j < 4; ++j)
                x += .25f * a.x[(first + j) * 256 + i];
        tmp[i] = x * x;
        SYNC;
        for (unsigned d = 64; d; d /= 2) {
            if (i < d)
                tmp[i] += tmp[i + d];
            SYNC;
        }
        float inv = 1.f / sqrt(tmp[0] / 128.f + 1.e-6f);
        SYNC;
        if (i < 128)
            tmp[i] = x * inv * a.y[i];
        SYNC;
        if (i < 128) {
            float y = tmp[i];
            if (i < 64) {
                float angle = float(first) * pow(a.theta, float(i % 32));
                y = y * cos(angle) + (i < 32 ? -tmp[i + 32] : tmp[i - 32]) * sin(angle);
            }
            a.x[end * 256 + 128 + i] = y;
        }
    } else if (a.op == 8) { // ScorePools
        // Sum the four rectified index scores. The common positive scale
        // cancels in top-k. The current pool always attends causally.
        unsigned row = b / a.stride, pool = b % a.stride;
        if (pool >= (a.pos + row) / 4)
            return;
        unsigned lane = i % 32, head = i / 32;
        float dot = 0;
        if (head < 4)
            for (unsigned j = lane; j < 128; j += 32)
                dot += a.x[row * 512 + head * 128 + j] * a.y[(4 * pool + 3) * 256 + 128 + j];
        dot = WARP_SUM(dot);
        if (!lane)
            tmp[head] = fmax(dot, 0.f);
        SYNC;
        if (!i)
            a.z[b] = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    } else if (a.op == 9) { // SelectPools
        // Nonnegative float bit patterns sort in unsigned order. Resolve
        // ties by pool index so that exactly 512 complete pools survive.
        unsigned count = (a.pos + b) / 4;
        PTR float* scores = a.x + b * a.stride;
        if (count <= 512) {
            for (unsigned j = i; j < count; j += 256)
                scores[j] = 1;
            return;
        }
        unsigned threshold = 0, rank = 512;
        for (unsigned bit = 0x40000000u; bit; bit >>= 1) {
            unsigned candidate = threshold | bit, hits = 0;
            for (unsigned j = i; j < count; j += 256)
                hits += BITS(scores[j]) >= candidate;
            tmp[i] = float(hits);
            SYNC;
            for (unsigned d = 128; d; d /= 2) {
                if (i < d)
                    tmp[i] += tmp[i + d];
                SYNC;
            }
            if (tmp[0] >= float(rank))
                threshold = candidate;
            SYNC;
        }
        if (!i) {
            for (unsigned j = 0; j < count; ++j)
                if (BITS(scores[j]) > threshold)
                    --rank;
            for (unsigned j = 0; j < count; ++j) {
                unsigned v = BITS(scores[j]);
                bool tie = v == threshold && rank > 0;
                scores[j] = (v > threshold || tie) ? 1.f : 0.f;
                if (tie)
                    --rank;
            }
        }
    } else if (a.op == 10) { // ScoreKeys
        unsigned tiles = (a.stride + 7) / 8, head = b / tiles, row = head / 16;
        unsigned cell = (b % tiles) * 8 + i / 32, lane = i % 32;
        if (cell > a.pos + row)
            return;
        unsigned pools = (a.stride + 3) / 4;
        bool live = cell / 4 == (a.pos + row) / 4 || a.z[row * pools + cell / 4] > 0;
        PTR HALF* keys = (PTR HALF*)a.y;
        float dot = 0;
        if (live)
            for (unsigned j = lane; j < 256; j += 32)
                dot += a.x[head * 256 + j] * float(keys[cell * 512 + (head % 16) / 8 * 256 + j]);
        dot = WARP_SUM(dot);
        if (!lane)
            a.w[head * a.stride + cell] = live ? dot / 16.f : -INFINITY;
    } else if (a.op == 12) { // JoinDraft
        for (unsigned j = i; j < 2048; j += 256) {
            a.z[b * 4096 + j] = a.x[t * 2048 + j];
            a.z[b * 4096 + 2048 + j] = a.y[base + j];
        }
    } else if (a.op == 11) { // SumValues
        unsigned count = a.pos + b / 16 + 1;
        PTR float* scores = a.x + b * a.stride;
        PTR HALF* vals = (PTR HALF*)a.y;
        float mx = -INFINITY;
        for (unsigned j = i; j < count; j += 256)
            mx = fmax(mx, scores[j]);
        tmp[i] = mx;
        SYNC;
        for (unsigned d = 128; d; d /= 2) {
            if (i < d)
                tmp[i] = fmax(tmp[i], tmp[i + d]);
            SYNC;
        }
        mx = tmp[0];
        SYNC;
        float denom = 0;
        for (unsigned j = i; j < count; j += 256) {
            float w = exp(scores[j] - mx);
            scores[j] = w;
            denom += w;
        }
        tmp[i] = denom;
#ifdef __METAL_VERSION__
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
#else
        SYNC;
#endif
        for (unsigned d = 128; d; d /= 2) {
            if (i < d)
                tmp[i] += tmp[i + d];
            SYNC;
        }
        float sum = 0;
        for (unsigned j = 0; j < count; ++j)
            if (scores[j] > 0)
                sum += scores[j] * float(vals[j * 512 + (b % 16) / 8 * 256 + i]);
        a.z[b * 256 + i] = sum / tmp[0];
    }
}
