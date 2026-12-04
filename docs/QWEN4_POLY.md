# Qwen4-35B-A3B on strata-poly

This fork has two text engines for the AtomicChat GGUFs. Keep `--family qwen4` for Strata.
Choose `--family qwen4-poly` for Poly's expert cache, CPU experts, growing KV cache and parked
conversations. They can read the same weights. Setup gives Poly its own tokenizer directory,
expert profile and launch configuration.

Use Apple Silicon with Metal or one NVIDIA GPU with CUDA. From the checkout, run

```sh
python3 terminal/setup.py --family qwen4-poly --model AD-Q4_K_M-Compact --context 9216 --mtp off
```

On Windows use `python` in place of `python3`. Add `--gguf-dir DIR` to reuse downloaded files.
The catalog includes AD-IQ2_XS, AD-IQ3_S, AD-IQ4_XS, AD-Q4_K_M-Compact, AD-Q4_K_M,
AD-Q5_K_M, AD-Q6_K and Q8_0. Keep both numbered Q8 files together. Directory checks cover all
eight. See the benchmark results for the files actually run.

The local server accepts OpenAI chat requests at `/v1/chat/completions` and Anthropic requests at
`/v1/messages`. It serves one request at a time. Image input, external draft models, HIP and
multiple GPUs are outside this port.

## Memory and guesses

* `--ple-io mmap` lets the operating system page the n-gram embedding table in as needed.
* `--ple-io ram` requires the entire table to stay in physical RAM. Startup fails if the OS refuses
  the lock. Compact needs about 10.73 GiB for this table alone.
* The default `--ple-io auto` attempts the lock only when available host memory exceeds the GGUF
  size by 4 GiB. It falls back to mmap. Check the startup line for the actual choice. Poly budgets
  its expert cache after this decision.
* MTP defaults to off. With `--mtp on`, the embedded layer proposes one token from the full
  vocabulary. The trunk verifies it. Rejected rows are discarded. No extra download is needed.
  Direct binary users select `--qwen4-mtp --window 2 --lookup 0` or `--no-draft --window 1 --lookup 0`.

Poly keeps four residual streams, the recurrent layers, the two previous token IDs and nine
convolution rows. The attention index groups four positions at a time. A query sees up to 512
earlier groups and its own causal tail. The first query that must drop a group is at zero-based
position 2052. The saved KV rows include raw index keys and completed summaries. This costs
30 KiB per context token for the trunk and another 3 KiB with MTP, before allocation rounding,
recurrent state and scratch space. The port uses FP16 attention KV. On Metal, Poly can replay the fixed recurrent
layers. It still computes the position-dependent PLE lookup and attention for each request.
Use `--no-graphs` to disable replay or `--no-metal-optimize` to disable the specialized path.

### Metal decode and memory

The Qwen4 kernels read the current Poly expert slots. They keep no second copy of the experts.
When all slots are present, supported Compact layers can read the selected weights directly.
Single-token decode without MTP can also run the router and shared projections together.
When the cache shrinks, Poly discards recordings that reference the old buffers and resumes
hybrid routing. Split attention uses the existing score buffer only when the partial results fit.
Metal recordings themselves can hold resources while active.

On an M4 Max with 48 GiB, Compact, mmap PLE and MTP off, increasing the requested reserve
to 22000 MiB reduced the expert cache from 10240 slots to 906 with polling enabled. The split depends on
free memory. The hybrid request reused 8191 prompt tokens and ran 2555 of 10560 expert calls on the CPU. After releasing the reserve,
Poly returned to 10240 slots during generation. Reopening the original 8192-token prompt
reused 8191 tokens and reproduced all 16 greedy output IDs. This checks recovery in one
process. It does not establish identical output across different CPU/GPU splits.

To exercise that transition, pass the 8192 space-separated input IDs from the benchmark.
The check needs room for full residency at startup and after releasing the reserve.

```sh
STRATA_POLY_QWEN4_SPIN=1 python3 tools/bench/qwen4_resize.py "$POLY" "$GGUF" ids.txt
cmake --build "$BUILD" --target poly_qwen4_parity
"$BUILD/poly_qwen4_parity" shared
```

Other individual kernel cases are `hc`, `attention`, `experts` and `gdn`. Several short-row
products now accumulate directly from float activations. Rounding can change generated tokens.
Strata's Metal attention window uses scaled int8 keys and values and selects positions differently.
Treat its speed as a separate implementation comparison. The two engines have no established
logit equivalence.

The embedded-draft probe restored a checkpoint and rejected a token at a pool boundary.
Its next logits matched the restored replay exactly. On the nine forced-history samples,
the most likely token matched the original Poly port at seven positions and llama.cpp at
eight. Some distributions differed substantially. These samples do not measure answer quality.

Set `STRATA_POLY_QWEN4_SPIN=1` to poll the Metal completion signal for up to 20 ms
while waiting for single-token logits. This can occupy a CPU core. It defaults to off.
It applies only with Metal optimization enabled, all experts resident and MTP off.
Hybrid requests use the regular wait even when the variable is set. The reserve,
eviction policy and conversation cache settings stay the same.

### Compact measurements

On the same M4 Max with 48 GiB, the original Poly port decoded 48.43 tokens/s after
43 input tokens and 29.39 after 8192. With four SIMD groups per Q8 dispatch group and
`STRATA_POLY_QWEN4_SPIN=1`, the medians were **89.57** and **83.40**. These runs used
one-token windows, no lookup and no MTP. The earlier Strata run reached 91.51 and 89.22.
These were separate runs on the same machine. See the [optimized medians](qwen4-metal-optimized.csv)
and the original results below. Set the polling variable explicitly to reproduce the optimized run.

## Reproducing the measurements

Run `tools/bench/qwen4_metal.py` once per engine and quantization, sequentially. Give it the
executable, GGUF, Strata pack containing the tokenizer and an output JSONL path. The Strata run
also needs a neutral 40 by 256 expert profile. Example from the repository root

```sh
python3 tools/bench/qwen4_metal.py poly --exe "$POLY" --model "$GGUF" --pack "$PACK" --out poly.jsonl
python3 tools/bench/qwen4_metal.py mtp --exe "$POLY" --model "$GGUF" --pack "$PACK" --out mtp.jsonl
python3 tools/bench/qwen4_metal.py strata --exe "$STRATA" --model "$GGUF" --pack "$PACK" --profile "$PROFILE" --out strata.jsonl
python3 tools/bench/qwen4_metal.py llama --exe "$LLAMA_SERVER" --model "$GGUF" --pack "$PACK" --out llama.jsonl
python3 tools/bench/qwen4_summary.py poly.jsonl mtp.jsonl strata.jsonl llama.jsonl
```

All four runs use the same input token IDs, greedy decoding, thinking off, 9216 context positions
and no prompt reuse. The script warms each process, then takes three samples per input. Decode
counts confirmed output tokens after the first, divided by elapsed time between first and last
streamed tokens. llama.cpp can group UTF-8 pieces, so its final prediction count supplies the
numerator. Prefill uses each engine's reported time. TTFT includes request handling. Load time
includes startup and depends on the OS file cache. RSS is sampled process memory and can miss
Metal allocations. Swap and free memory are machine-wide. Tokens per step are inferred from
the number of accepted single-token guesses. See [the measured medians](qwen4-metal.csv).

For a forced-history comparison, build the Poly target with CMake Unix Makefiles and build
llama.cpp with shared libraries. Run `tools/bench/build_qwen4_probe.py POLY_BUILD LLAMA_SRC LLAMA_BUILD`.
Both probes take a GGUF, a file of 8192 space-separated IDs and an output path. Use the last input
from `cases()` in the benchmark. Compare the outputs with Strata's `--dump-logits FILE --logits-stride
1026 --max-new 1` on those IDs using `tools/bench/qwen4_compare.py`. Each line gives the sample
index, both top IDs, top-ten overlap and KL divergence in nats. The Poly probe also restores a
checkpoint after rejecting a token that completed an attention group.
