// A rejected draft must leave the same recurrence as consuming the first token alone.
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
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
    // Compare the bytes consumed by the next projection, including the
    // half-precision scale and sum, against the separate native quantizer.
    using namespace strata::poly;
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    void *packed, *plain;
    const size_t bytes = strata::kernels::native_q8_1_bytes(channels);
    check(cudaMallocManaged(&packed, bytes));
    check(cudaMallocManaged(&plain, bytes));
    auto compare = [&](const float* values, int n, const char* error) {
        strata::kernels::native_quantize_q8_1(values, plain, n, 1, stream);
        check(cudaStreamSynchronize(stream));
        if (std::memcmp(packed, plain, strata::kernels::native_q8_1_bytes(n))) throw std::runtime_error(error);
    };
    auto& b = *actual;
    b = *original;
    *expected = b;
    reference(*expected, 2);
    check(cudaDeviceSynchronize());
    qwen4_gdn_decode(b.proj, b.past, b.conv, b.qkv, b.alpha, b.beta, b.dt, b.decay,
                     b.state, b.z, b.norm, b.out, 2, 1.e-6f, stream, b.saved_conv, b.saved_state, packed);
    compare(expected->out, channels, "packed GDN differs");
    qwen4_swiglu_q8(b.proj, b.z, 0.2f, packed, 1024, stream);
    swiglu_clamp(b.proj, b.z, b.out, 1024, 0.2f, stream);
    compare(b.out, 1024, "packed shared expert differs");
    qwen4_gate_q8(b.z, b.proj + 256, packed, channels, stream);
    mul_sigmoid(b.z, b.proj + 256, 256, 32, 512, false, stream);
    compare(b.z, channels, "packed attention differs");
    check(cudaFree(plain));
    check(cudaFree(packed));
    check(cudaStreamDestroy(stream));
    std::puts("Qwen4 packed activations match the native quantizer");
    for (auto p : {original, expected, actual}) check(cudaFree(p));
    std::puts("Qwen4 CUDA GDN and first-token rollback match the reference");
}
