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
recurrent state and scratch space. The port uses FP16 attention KV. Graph replay is disabled for
this model because the PLE lookup and sparse selection depend on the current position.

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
