#include "test_utils.hpp"
#include "qwen4_ops.hpp"
#include "ggml.h"
#include "strata/poly/kernels.hpp"
#include <string_view>
#include <numeric>
#include <algorithm>
#include <random>

using namespace strata::poly;
namespace {
struct Matrix {
    int cols;
    std::vector<float> w;
    std::vector<unsigned char> data;
    Matrix(int rows, int width, ggml_type type)
        : cols(width), w(rows * width), data(rows * ggml_row_size(type, width)) {
        std::mt19937 rng(rows + width);
        for (float& v : w)
            v = std::uniform_real_distribution<float>(-.04f, .04f)(rng);
        ggml_quantize_chunk(type, w.data(), data.data(), 0, rows, width, nullptr);
        ggml_get_type_traits(type)->to_float(data.data(), w.data(), w.size());
    }
    float dot(int row, const float* x) const {
        const float* p = w.data() + row * cols;
        return float(std::inner_product(p, p + cols, x, 0.0));
    }
    void upload(Buffer& b) const { b.put(data.data(), data.size()); }
};

int shared(g::Stream s) {
    Matrix w(1024, 2048, GGML_TYPE_Q8_0);
    auto x = values(2048), router = values(257 * 2048, .002f), d = values(8 * 2048), weights = values(8, .15f),
         fo = values(2048, .2f), inj = values(4), residual = values(8192);
    Buffer input(x), r(router), gate(w.data.size() / 2), up(w.data.size() / 2), scores(256 * 4), sg(4), hidden(512 * 4),
        experts(d), wt(weights), down(fo), inject(inj), out(residual);
    gate.put(w.data.data(), w.data.size() / 2);
    up.put(w.data.data() + w.data.size() / 2, w.data.size() / 2);
    // Keep the shared router in a separate allocation, as in the model.
    Buffer scalar(2048 * 4);
    scalar.put(router.data() + 256 * 2048, 2048 * 4);
    q4_dispatch(s, 193,
                Q4SharedArgs{{input.ptr, r.ptr, scalar.ptr, gate.ptr, up.ptr, scores.ptr, sg.ptr, hidden.ptr}, .3f},
                "q4_shared", 128);
    q4_dispatch(s, 8, Q4Args{{experts.ptr, wt.ptr, down.ptr, sg.ptr, inject.ptr, out.ptr}, Q4Op::Inject, 1},
                "q4_combine", 256);
    ck(g::stream_synchronize(s));
    std::vector<float> logits(257), h(512);
    for (int j = 0; j < 257; ++j)
        logits[j] = std::inner_product(x.begin(), x.end(), router.begin() + j * 2048, 0.);
    for (int j = 0; j < 512; ++j) {
        float z = std::min(.3f, w.dot(j, x.data()));
        h[j] = z / (1 + std::exp(-z)) * std::clamp(w.dot(j + 512, x.data()), -.3f, .3f);
    }
    for (int j = 0; j < 2048; ++j) {
        float v = fo[j] / (1 + std::exp(-logits.back()));
        for (int k = 0; k < 8; ++k)
            v += weights[k] * d[k * 2048 + j];
        for (int c = 0; c < 4; ++c)
            residual[c * 2048 + j] += 2 * v / (1 + std::exp(-.25f * inj[c]));
    }
    auto actual = scores.read(256);
    actual.push_back(sg.read(1)[0]);
    return compare(actual, logits, "router") + compare(hidden.read(512), h, "shared") +
           compare(out.read(8192), residual, "combine");
}

int recurrent(g::Stream s) {
    Buffer x(values(8192)), alpha(values(32)), beta(values(32, .5f)), dt(values(32, .2f)),
        decay(std::vector<float>(32, -.4f)), state(values(32 * 128 * 128, .1f)), refstate(values(32 * 128 * 128, .1f)),
        z(values(4096)), norm(values(128)), out(4096 * 4), ref(4096 * 4);
    q4_dispatch(s, 32, Q4GdnArgs{{x.ptr, alpha.ptr, beta.ptr, dt.ptr, decay.ptr, state.ptr, z.ptr, norm.ptr, out.ptr}},
                "q4_gdn", 512);
    gdn_step(x.as(), alpha.as(), beta.as(), dt.as(), decay.as(), refstate.as(), z.as(), norm.as(), ref.as(), 128, 32,
             16, 1, 1.e-6f, s, nullptr, 0, 0, true);
    ck(g::stream_synchronize(s));
    return compare(out.read(4096), ref.read(4096), "GDN output") +
           compare(state.read(32 * 128 * 128), refstate.read(32 * 128 * 128), "GDN state");
}

int experts(g::Stream s, int wide) {
    Matrix gu(1024, 2048, wide ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K),
        down(2048, 512, wide ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K);
    auto packed = gu.data;
    packed.insert(packed.end(), down.data.begin(), down.data.end());
    Buffer slot(packed.size()), table(sizeof(void*)), ids(16 * sizeof(int));
    slot.put(packed.data(), packed.size());
    table.put(&slot.ptr, sizeof(void*));
    ck(g::metal::register_indirect(table.ptr, &slot.ptr, 1));
    ids.put(std::vector<int>(16).data(), 16 * sizeof(int));
    auto x = values(4096);
    Buffer input(x), h(16 * 512 * 4), y(16 * 2048 * 4);
    q4_run(s, 16 * 128, {{table.ptr, ids.ptr, input.ptr, h.ptr}, Q4Op::ExpertGate, 2, wide, 0, INFINITY});
    q4_run(s, 16 * 32, {{table.ptr, ids.ptr, h.ptr, y.ptr}, Q4Op::ExpertDown, 2, wide, int(gu.data.size())});
    ck(g::stream_synchronize(s));
    std::vector<float> hr(16 * 512), yr(16 * 2048);
    for (int r = 0; r < 16; ++r) {
        auto* v = x.data() + r / 8 * 2048;
        for (int j = 0; j < 512; ++j) {
            float z = gu.dot(j, v);
            hr[r * 512 + j] = z / (1 + std::exp(-z)) * gu.dot(j + 512, v);
        }
        for (int j = 0; j < 2048; ++j)
            yr[r * 2048 + j] = down.dot(j, hr.data() + r * 512);
    }
    return compare(h.read(hr.size()), hr, "gate/up") + compare(y.read(yr.size()), yr, "down");
}

int attention(g::Stream s) {
    // Ties across the cutoff, a partial group and a newly completed group.
    constexpr int pos = 8194, stride = pos + 2, pools = (stride + 3) / 4;
    auto scores = values(2 * pools);
    for (size_t j = 0; j < scores.size(); ++j)
        scores[j] = float(j % 7);
    Buffer mask(scores), raw(scores), ids(1024 * 4), q(values(8192, .1f));
    std::vector<_Float16> kv(stride * 512);
    for (size_t j = 0; j < kv.size(); ++j)
        kv[j] = std::sin(float(j) * .017f);
    Buffer k(kv.size() * 2), v(kv.size() * 2);
    k.put(kv.data(), kv.size() * 2);
    std::reverse(kv.begin(), kv.end());
    v.put(kv.data(), kv.size() * 2);
    Buffer logits(32 * stride * 4), ref(8192 * 4), part(32 * 64 * 258 * 4), out(8192 * 4);
    q4_run(s, 2, {{mask.ptr}, Q4Op::SelectPools, 2, pos, pools});
    q4_run(s, 32 * ((stride + 7) / 8), {{q.ptr, k.ptr, mask.ptr, logits.ptr}, Q4Op::ScoreKeys, 2, pos, stride});
    q4_run(s, 32, {{logits.ptr, v.ptr, ref.ptr}, Q4Op::SumValues, 2, pos, stride});
    q4_run(s, 2, {{raw.ptr, ids.ptr}, Q4Op::CompactPools, 2, pos, pools});
    q4_run(s, 32 * 64, {{q.ptr, k.ptr, v.ptr, ids.ptr, part.ptr}, Q4Op::PartialValues, 2, pos, 64});
    q4_run(s, 32, {{part.ptr, out.ptr}, Q4Op::MergeValues, 2, 0, 64});
    ck(g::stream_synchronize(s));
    auto m = mask.read(2 * pools);
    std::vector<int> expected;
    for (int t = 0; t < 2; ++t)
        for (int j = 0; j < (pos + t) / 4; ++j)
            if (m[t * pools + j])
                expected.push_back(j);
    if (ids.read<int>(1024) != expected)
        throw std::runtime_error("pool order or tie mismatch");
    int bad = compare(out.read(8192), ref.read(8192), "sparse attention");
    // The first two positions have no complete pools and fewer scores than lanes.
    q4_run(s, 32, {{q.ptr, k.ptr, nullptr, logits.ptr}, Q4Op::ScoreKeys, 2, 0, 2});
    q4_run(s, 32, {{logits.ptr, v.ptr, ref.ptr}, Q4Op::SumValues, 2, 0, 2});
    q4_run(s, 32, {{q.ptr, k.ptr, v.ptr, nullptr, part.ptr}, Q4Op::PartialValues, 2, 0, 1});
    q4_run(s, 32, {{part.ptr, out.ptr}, Q4Op::MergeValues, 2, 0, 1});
    ck(g::stream_synchronize(s));
    return bad + compare(out.read(8192), ref.read(8192), "causal attention");
}

int hc(g::Stream s) {
    Matrix down(256, 8192, GGML_TYPE_Q8_0), inj(4, 8192, GGML_TYPE_Q8_0), up(8192, 256, GGML_TYPE_Q8_0);
    Buffer d(down.data.size()), g(inj.data.size()), u(up.data.size());
    down.upload(d);
    inj.upload(g);
    up.upload(u);
    auto x = values(16384);
    Buffer in(x), low(512 * 4), inject(8 * 4), out(4096 * 4), dense(16384 * 4);
    q4_run(s, 520, {{d.ptr, g.ptr, in.ptr, low.ptr, inject.ptr}, Q4Op::HcDown, 2, 260});
    q4_run(s, 256, {{u.ptr, low.ptr, in.ptr, out.ptr}, Q4Op::HcUp, 2});
    q4_run(s, 2048, {{u.ptr, low.ptr, dense.ptr}, Q4Op::DenseQ8, 2, 8192, 256});
    ck(g::stream_synchronize(s));
    std::vector<float> l(512), a(8), o(4096), y(16384);
    for (int t = 0; t < 2; ++t) {
        for (int j = 0; j < 256; ++j) {
            float z = down.dot(j, x.data() + 8192 * t) * .25f;
            l[256 * t + j] = z / (1 + std::exp(-z));
        }
        for (int j = 0; j < 4; ++j)
            a[4 * t + j] = inj.dot(j, x.data() + 8192 * t);
        for (int j = 0; j < 8192; ++j) {
            float z = y[8192 * t + j] = up.dot(j, l.data() + 256 * t);
            o[2048 * t + j % 2048] += .25f * x[8192 * t + j] / (1 + std::exp(-z));
        }
    }
    Buffer original(x), scale(values(8192)), normalized(16384 * 4), expected(16384 * 4);
    q4_run(s, 8, {{original.ptr, inject.ptr, out.ptr}, Q4Op::Inject, 2});
    q4_run(s, 8, {{original.ptr, scale.ptr, expected.ptr}, Q4Op::StreamNorm, 2});
    q4_run(s, 8, {{in.ptr, scale.ptr, normalized.ptr, out.ptr, inject.ptr}, Q4Op::HcNorm, 2});
    ck(g::stream_synchronize(s));
    return compare(in.read(16384), original.read(16384), "residual") +
           compare(normalized.read(16384), expected.read(16384), "injected RMS") +
           compare(inject.read(8), a, "injection") + compare(out.read(4096), o, "HC") +
           compare(dense.read(16384), y, "Q8");
}
} // namespace
int main(int argc, char** argv) {
    g::Stream s;
    ck(g::stream_create(&s));
    const std::string_view which = argc == 2 ? argv[1] : "all";
    int bad = 0;
    if (which == "all" || which == "shared")
        bad += shared(s);
    if (which == "all" || which == "gdn")
        bad += recurrent(s);
    if (which == "all" || which == "experts")
        bad += experts(s, 0) + experts(s, 1);
    if (which == "all" || which == "attention")
        bad += attention(s);
    if (which == "all" || which == "hc")
        bad += hc(s);
    if (which != "all" && which != "shared" && which != "gdn" && which != "experts" && which != "attention" &&
        which != "hc")
        throw std::runtime_error("unknown Qwen4 case");
    ck(g::stream_destroy(s));
    return bad != 0;
}
