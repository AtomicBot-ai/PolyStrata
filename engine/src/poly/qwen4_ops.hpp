#pragma once
namespace strata::poly {
// Operation numbers are the dispatch ABI shared with qwen4.metal.
enum class Q4Op : int {
    StreamNorm = 0,
    LowSilu = 1,
    MixStreams = 2,
    Inject = 3,
    PleGate = 4,
    PleConv = 5,
    StoreIndex = 6,
    PoolIndex = 7,
    ScorePools = 8,
    SelectPools = 9,
    ScoreKeys = 10,
    SumValues = 11,
    JoinDraft = 12,
};
struct Q4Args {
    const void* p[6];
    Q4Op op;
    int n, pos = 0, stride = 0;
    float theta = 0;
};
} // namespace strata::poly
#ifdef STRATA_GPU_METAL
#include "strata/gpu/metal.hpp"
#include "../../metal/src/poly/launch.hpp"
namespace strata::poly {
inline void q4_run(void* stream, unsigned groups, Q4Args a) {
    for (auto& p : a.p)
        if (p) {
            void* mapped = nullptr;
            auto rc = gpu::host_device_pointer_raw(&mapped, const_cast<void*>(p));
            if (rc != gpu::kSuccess)
                throw std::runtime_error(gpu::error_string(rc));
            p = mapped;
        }
    static const auto source = metal_detail::read_source(STRATA_POLY_Q4_SOURCE);
    std::string error;
    auto* pipeline = gpu::metal::pipeline("poly_qwen4", source.c_str(), "q4_op", error);
    if (!pipeline)
        throw std::runtime_error(error);
    auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipeline, &a, sizeof(a), {groups, 1, 1},
                                   {256, 1, 1}, 0, {a.p, 6, true});
    if (rc != gpu::kSuccess)
        throw std::runtime_error(gpu::error_string(rc));
}
} // namespace strata::poly
#else
namespace strata::poly {
void q4_run(void* stream, unsigned groups, Q4Args a);
} // namespace strata::poly
#endif
