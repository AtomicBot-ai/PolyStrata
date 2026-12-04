// Profile only warmed, single-token greedy decode. STRATA_METAL_PROF=1.
// Build with build_qwen4_probe.py --t1-only. Pass a GGUF and space-separated IDs.
#include "engine.hpp"
#include "strata/gpu/metal.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
int main(int argc, char** argv) {
    if (argc != 3)
        throw std::runtime_error("usage: t1 model.gguf prompt.txt");
    std::ifstream in(argv[2]);
    std::vector<int32_t> ids;
    for (int32_t t; in >> t;)
        ids.push_back(t);
    if (ids.empty())
        throw std::runtime_error("empty prompt");
    strata::poly::Options o;
    o.model = argv[1];
    o.max_context = 9216;
    o.ple_io = "mmap";
    o.window = 1;
    o.draft = false;
    o.kv_format = strata::poly::KvFmt::kFp16;
    auto e = strata::poly::Engine::open(o);
    for (size_t i = 0; i + 1 < ids.size();) {
        int n = std::min<size_t>(1024, ids.size() - 1 - i);
        e->eval(ids.data() + i, n, false);
        i += n;
    }
    int32_t token = ids.back();
    auto step = [&] {
        e->eval_picks();
        e->eval(&token, 1, true);
        token = e->picked(0);
    };
    for (int i = 0; i < 16; ++i)
        step();
    strata::gpu::metal::prof_reset();
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 128; ++i)
        step();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cerr << "128 steps, ms/token " << ms / 128 << ", final ID " << token << '\n';
    strata::gpu::metal::prof_report(stderr);
}
