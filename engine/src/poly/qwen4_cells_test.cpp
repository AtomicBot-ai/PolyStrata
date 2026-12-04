// Compare the CUDA selector with Qwen4's chronological, stable pool rule.
#include "qwen4_ops.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

// Splitting the same rows into short calls exercises the serial recurrence.
static void check_ple() {
    using namespace strata::poly;
    constexpr int h = 8192, n = 32, size = h * n;
    float* x;
    check(cudaMallocManaged(&x, 6 * size * sizeof(float)));
    std::mt19937 rng(77);
    std::normal_distribution<float> sample;
    for (int i = 0; i < 6 * size; ++i) x[i] = sample(rng);
    float *y = x + size, *z = y + size, *w = z + size, *past = w + size, *serial = past + size;
    std::copy_n(x, size, serial);
    q4_run(nullptr, 32 * n, {{x, y, z, w, past}, Q4Op::PleConv, n});
    for (int r = 0; r < size; r += 8 * h)
        q4_run(nullptr, 32, {{serial + r, y + r, z + r, w, past}, Q4Op::PleConv, 8});
    check(cudaDeviceSynchronize());
    if (!std::equal(x, x + size, serial)) throw std::runtime_error("parallel PLE differs from serial");
    check(cudaFree(x));
    std::puts("Qwen4 parallel PLE matches serial CUDA");
}

int main() {
    check_ple();
    constexpr int max_stride = 17000, cap = 2052;
    float* scores;
    int *ids, *steps;
    long long* live;
    check(cudaMallocManaged(&scores, 64 * max_stride * sizeof(float)));
    check(cudaMallocManaged(&ids, 64 * cap * sizeof(int)));
    check(cudaMallocManaged(&steps, 64 * 4 * sizeof(int)));
    check(cudaMallocManaged(&live, sizeof(long long)));
    for (int n : {1, 2, 64}) {
        for (int pos : {2051, 2055, 32767, 65535}) {
            const int stride = pos < 3000 ? 1024 : pos < 40000 ? 8448 : max_stride;
            for (int bins : {1, 13, 65521}) {
                *live = pos;
                for (int j = 0; j < n * stride; ++j)
                    scores[j] = float((unsigned(j) * 2654435761u) % bins);
                strata::poly::q4_cells(nullptr, scores, stride, n <= 2 ? live : nullptr, n <= 2 ? 0 : pos,
                                       n, ids, steps);
                check(cudaDeviceSynchronize());
                for (int r = 0; r < n; ++r) {
                    const int last = pos + r, pools = last / 4;
                    std::vector<int> chosen(pools);
                    std::iota(chosen.begin(), chosen.end(), 0);
                    const float* row = scores + r * stride;
                    std::stable_sort(chosen.begin(), chosen.end(), [row](int a, int b) { return row[a] > row[b]; });
                    chosen.resize(std::min(pools, 512));
                    std::sort(chosen.begin(), chosen.end());
                    chosen.push_back(pools);
                    int k = 0;
                    for (int p : chosen)
                        for (int j = 4 * p; j <= std::min(last, 4 * p + 3); ++j)
                            if (ids[r * cap + k++] != j) throw std::runtime_error("wrong selected cell");
                    if (steps[4 * r + 3] != k) throw std::runtime_error("wrong attention width");
                }
            }
        }
    }
    check(cudaFree(live));
    check(cudaFree(steps));
    check(cudaFree(ids));
    check(cudaFree(scores));
    std::puts("Qwen4 CUDA cell selection matches stable CPU reference");
}
