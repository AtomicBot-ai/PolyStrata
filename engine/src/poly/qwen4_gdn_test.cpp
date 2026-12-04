// A rejected draft must leave the same recurrence as consuming the first token alone.
#include "strata/poly/kernels.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

namespace {
constexpr int channels = 8192, state_size = 32 * 128 * 128;

struct Buffers {
    float proj[2 * channels], conv[4 * channels], past[3 * channels], qkv[2 * channels];
    float alpha[64], beta[64], dt[32], decay[32], state[state_size];
    float z[8192], norm[128], out[8192], saved_conv[3 * channels], saved_state[state_size];
};

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

void reference(Buffers& b, int rows) {
    using namespace strata::poly;
    conv4_silu(b.proj, b.past, b.conv, b.qkv, channels, rows, nullptr, b.saved_conv, 0, rows - 1);
    gdn_step(b.qkv, b.alpha, b.beta, b.dt, b.decay, b.state, b.z, b.norm, b.out, 128, 32, 16, rows,
             1.e-6f, nullptr, b.saved_state, 0, rows - 1, true);
}
} // namespace

int main() {
    Buffers *original, *expected, *actual;
    for (auto p : {&original, &expected, &actual}) check(cudaMallocManaged(p, sizeof(Buffers)));
    std::mt19937 rng(42);
    std::normal_distribution<float> sample(0, 0.15f);
    auto fill = [&](auto& values) {
        for (float& x : values) x = sample(rng);
    };
    std::memset(original, 0, sizeof(Buffers));
    fill(original->proj);
    fill(original->conv);
    fill(original->past);
    fill(original->alpha);
    fill(original->beta);
    fill(original->dt);
    fill(original->decay);
    fill(original->state);
    fill(original->z);
    fill(original->norm);
    for (int rows : {1, 2}) {
        *actual = *expected = *original;
        reference(*expected, rows);
        auto& b = *actual;
        strata::poly::qwen4_gdn_decode(b.proj, b.past, b.conv, b.qkv, b.alpha, b.beta, b.dt, b.decay,
                                       b.state, b.z, b.norm, b.out, rows, 1.e-6f, nullptr,
                                       rows == 2 ? b.saved_conv : nullptr, rows == 2 ? b.saved_state : nullptr);
        check(cudaDeviceSynchronize());
        if (std::memcmp(expected, actual, sizeof(Buffers))) throw std::runtime_error("GDN differs from reference");
    }
    reference(*original, 1);
    check(cudaDeviceSynchronize());
    if (std::memcmp(original->past, actual->saved_conv, sizeof(original->past)) ||
        std::memcmp(original->state, actual->saved_state, sizeof(original->state)))
        throw std::runtime_error("rejected draft would restore the wrong state");
    for (auto p : {original, expected, actual}) check(cudaFree(p));
    std::puts("Qwen4 CUDA GDN and first-token rollback match the reference");
}
