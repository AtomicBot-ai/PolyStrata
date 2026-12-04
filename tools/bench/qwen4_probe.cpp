// Feed identical IDs to either reference. Output matches Strata --dump-logits
// --logits-stride 1026 --max-new 1. The first sparse query is position 2052.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>
#ifdef Q4_LLAMA
#include "llama.h"
#include "ggml-backend.h"
#else
#include "engine.hpp"
#endif

int main(int argc, char** argv) {
    const bool whole = argc == 5 && std::string_view(argv[4]) == "--kv-whole";
    if (argc != 4 && !whole)
        throw std::runtime_error("usage: probe model.gguf ids.txt output.bin [--kv-whole]");
    std::ifstream in(argv[2]);
    std::vector<int32_t> ids;
    for (int32_t t; in >> t;)
        ids.push_back(t);
    if (ids.size() != 8192)
        throw std::runtime_error("expected 8192 space-separated IDs");
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
#ifdef Q4_LLAMA
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    auto* model = llama_model_load_from_file(argv[1], mp);
    if (!model)
        throw std::runtime_error("load llama model");
    auto cp = llama_context_default_params();
    cp.n_ctx = 9216;
    cp.n_batch = 1024;
    auto* ctx = llama_init_from_model(model, cp);
    if (!ctx)
        throw std::runtime_error("create llama context");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
#else
    strata::poly::Options o;
    o.model = argv[1];
    o.max_context = 9216;
    o.kv_format = strata::poly::KvFmt::kFp16;
    o.qwen4_mtp = true;
    if (whole) {
        o.kv_grow = false;
        o.prompt_batch = 256;
        o.ple_io = "mmap";
    }
    auto e = strata::poly::Engine::open(o);
    const int vocab = e->n_vocab();
#endif
    const int32_t header[] = {vocab, 9};
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    for (int at = 0, end = 1; at < 8192; end = std::min(8192, end + 1026)) {
        while (at < end) {
            int n = std::min(whole ? 256 : 1024, end - at);
#ifdef Q4_LLAMA
            if (llama_decode(ctx, llama_batch_get_one(ids.data() + at, n)))
                throw std::runtime_error("llama decode");
#else
            e->eval(ids.data() + at, n, at + n == end);
#endif
            at += n;
        }
#ifdef Q4_LLAMA
        auto* scores = llama_get_logits_ith(ctx, -1);
#else
        auto* scores = e->logits();
#endif
        if (!scores)
            throw std::runtime_error("missing logits");
        out.write(reinterpret_cast<const char*>(scores), vocab * sizeof(float));
        std::cerr << "position " << end - 1 << " top " << std::max_element(scores, scores + vocab) - scores << '\n';
    }
#ifdef Q4_LLAMA
    llama_free(ctx);
    llama_model_free(model);
#else
    // Save both recurrent state and KV, then exercise rejection across a
    // pool boundary and compare a restored continuation to straight replay.
    e->eval(ids.data(), 2, false); // the rejected fourth cell completes a pool
    const auto pos = e->pos();
    std::vector<uint8_t> state(e->state_bytes()), rows(e->row_bytes() * pos);
    e->save_state(state.data());
    e->save_rows(0, pos, rows.data());
    auto replay = [&](bool reject) {
        int32_t pair[] = {2, 248044};
        float prob;
        auto guess = e->draft(pair[0], 0, &prob);
        e->window(pair, reject ? 2 : 1);
        e->keep(1);
        auto next = e->draft(2500, 0, &prob);
        e->eval(ids.data() + 10, 4, true);
        return std::make_pair(std::make_pair(guess, next), std::vector<float>(e->logits(), e->logits() + vocab));
    };
    auto before = replay(true);
    e->reset();
    e->load_rows(rows.data(), 0, pos, 0, pos);
    e->load_state(state.data(), pos);
    auto after = replay(false);
    if (before.first != after.first)
        throw std::runtime_error("draft changed after restore");
    double worst = 0;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(before.second[i]) || !std::isfinite(after.second[i]))
            throw std::runtime_error("nonfinite");
        worst = std::max(worst, std::abs(double(before.second[i]) - after.second[i]));
    }
    std::cerr << "restore/rejection max absolute logit difference " << worst << '\n';
    if (worst > 0.001)
        throw std::runtime_error("restore/rejection mismatch");
#endif
}
