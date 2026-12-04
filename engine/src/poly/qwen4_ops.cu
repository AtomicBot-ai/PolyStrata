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
