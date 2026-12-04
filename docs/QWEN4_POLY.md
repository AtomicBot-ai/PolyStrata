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

### MSI CUDA measurements and defaults

See [the MSI results](qwen4-msi.csv) for the RTX 5090 Laptop (24 GiB VRAM,
32 GiB system RAM, Windows). These switches apply only to Qwen4 in strata-poly.
The q4_lite CUDA build detects a Q5_K stream mixer in layer zero, as in
AtomicChat IQ2_XS. It defaults to BF16 expansion, graph replay and attention
replay for that layout. The extra dense memory can leave fewer expert slots
on smaller GPUs. Set `STRATA_POLY_QWEN4_CUDA_MIX=1` to keep the smaller packed
weights with replay, or set all three switches to 0 for the original path.
Other layouts, including IQ3_S and Compact, default to all three switches off.
MTP still needs explicit selection. Set overrides before starting the engine.

* `STRATA_POLY_QWEN4_CUDA_GRAPHS=1` enables the original replay experiment below.
* Add `STRATA_POLY_QWEN4_CUDA_ATTN=1` to replay attention while the query sees
  every completed group. The index kernels read the live position on the GPU
  and keep building summaries. A window reaching position 2052 falls back to
  ordinary sparse selection. Host PLE and ring KV attention stay outside replay.
  `--no-graphs` disables both replay switches.
* `STRATA_POLY_QWEN4_CUDA_MIX=1` uses Strata's fused stream mixer for compatible
  Q8 projections on one or two rows in a q4_lite build. It reads the GGUF blocks
  directly. This changes arithmetic. On IQ3 the first 67 output IDs matched
  the original replay run, then the replies differed. On IQ2 the Q5_K projections
  instead share one quantization of their input. All 128 IQ2 IDs matched on this prompt.
* `STRATA_POLY_QWEN4_CUDA_MIX=bf16` additionally expands Q5_K mixers at load
  for Strata's BF16 kernels. Poly budgets this before placing experts. For IQ2
  this adds about 423 MiB of dense weights, calculated from the GGUF shapes.
  With MTP, decode rose from 150.90 to 163.47 tokens/s, but TTFT rose from
  78.49 to 103.84 ms. The ninth output token changed. Use `--compare bf16`
  to measure this option against the original replay.

For single-token CUDA decode without MTP, the experimental `pass+fusion` rows
use these settings together. IQ2 keeps its BF16 expansion. IQ3 and Compact
keep their Q8 mixers in the original format.

```powershell
$env:STRATA_POLY_QWEN4_CUDA_GRAPHS = "1"
$env:STRATA_POLY_QWEN4_CUDA_ATTN = "1"
$env:STRATA_POLY_QWEN4_CUDA_MIX = "bf16"
$env:STRATA_POLY_QWEN4_CUDA_PASS = "1"
$env:STRATA_POLY_QWEN4_CUDA_QFUSE = "1"
```

Use `--no-draft --window 1 --lookup 0` with the native engine. PASS prepares
the layer 1 embedding from the saved token history before launching the layers.
This lets one CUDA graph run the layers with GPU routing and a paired router
and shared gate projection. It reads Poly's live expert slots. When some experts
are on the CPU, Poly can signal the host from the GPU for missing experts.
Set `STRATA_POLY_BELL=0` to disable this option. At the sparse cutoff (position
2052), or when a snapshot is needed, Poly uses its layer path. QFUSE lets
the stream mixer write the quantized input for the following products directly.
PASS and QFUSE default off and are ignored with embedded drafting.

For the experimental CUDA MTP path (`paired`), keep GRAPHS, ATTN and MIX as
above. Set the following before starting with `--qwen4-mtp --window 2 --lookup 0`.
The second switch selects Strata's Blackwell layout for compatible Q8 products.

```powershell
$env:STRATA_POLY_QWEN4_CUDA_MTP = "1"
$env:STRATA_Q80_ROWS1 = "1"
```

The first switch defaults off. It enables replay of a verification pair with a
checkpoint after its first token, including the embedding history needed on
rejection. Greedy verification can return the selected IDs from the GPU.
Sampling, penalties and requests for logits keep the host path. Prompt and
accepted rows only update the draft attention caches. The draft graph reads
a separate slot table while all experts fit. A partial cache uses the usual
draft router and can send verification misses to the CPU. Poly tracks draft
timings separately for full and partial placement so a slow hybrid request
does not suppress proposals once the cache grows back.

For the opt-in CUDA path marked `grouped`, keep the paired settings and add
the following on the RTX 5090 Laptop used here.

```powershell
$env:STRATA_POLY_QWEN4_CUDA_GROUP = "1"
$env:STRATA_EXP_MODE = "8"
```

Poly resolves the current slot addresses for each group of one or two rows.
Compatible layers use Strata's native grouped products, including the draft
layer when resident. Other layouts keep the existing products. Placement,
CPU misses and eviction still go through Poly. Set `STRATA_POLY_QWEN4_TRACE=1`
to log the first grouped calls and draft graph sizes.

After accepting a pair in greedy decoding, the first draft cell already
exists. When the next cell fits and all experts are resident, one graph writes
the outstanding cell and the next anchor, then runs the experts and output
projection only for the anchor. Poly computes attention for both rows.
Rejection, cache growth, partial placement and the sparse cutoff retain the
separate commit and draft steps. Grouped products can change rounding and
the resulting tokens. This option is off by default.

The CSV uses the first 43-token example in `tools/bench/qwen4_metal.py`, greedy
sampling and three 128-token replies after warmup. Each request read all 43 tokens.
TTFT measures native request to first streamed token. Decode counts the remaining
127 tokens between the first and last. Both columns are medians. Load time, HTTP
and tokenization are excluded. Accepted and offered guesses are totals.
Distinct replies count different token sequences among those three runs.
The IQ2 default rows are a separate check with all three environment variables
unset. All six replies matched the explicit BF16 runs. With the optimized IQ3
settings the MTP replies matched the replies without MTP on this prompt.
This does not measure general answer quality.

Both engines used 2048 context positions, the same AtomicChat AD files and
PLE held in RAM. Strata used its native packs, resident experts and a two-token
window. Its `native` rows have no draft model. For `native+mtp` we used
`--mtp DIR --mtp-hnorm stream --spec 2 --suffix-draft 0 --lookup-max-t 1`.
Each directory came from block 40 of that same GGUF. The expert blocks kept
their original quantization. Strata takes separate embedding and hidden
projections, Q8 projections and BF16 mixer and router weights. The GGUF
norms already include their offset. We used the full vocabulary in both
engines. Differences in arithmetic and acceptance can change the continuation.

Poly used FP16 KV, prompt batches of 64, a 512 MiB
VRAM reserve and automatic expert placement. All IQ2 and IQ3 expert calls ran on
the GPU. Compact needed CPU experts too. We requested `--lock-experts` for the
optimized Compact runs. The OS can limit locking. The baseline allowed mapped
CPU experts. Compact replies varied even within a single configuration.

With paired verification, all three IQ2 and all three IQ3 replies matched
the previous Poly MTP runs. Compact had three distinct replies in each set.
Median time from request to token 128, computed per request, was 772, 656
and 781 ms for paired Poly in IQ2, IQ3 and Compact order. Strata with MTP
took 767, 740 and 830 ms. Strata decoded faster on all three.

With grouped products, median time to token 128 was 735, 618 and 772 ms
respectively. Logs confirmed two-row draft graphs on IQ2 and IQ3. Their
first differences from Strata were at token 93 and 98. Compact used CPU
experts and separate draft steps. Its three replies differed and its decode
range was 139–203 tokens/s. Its median TTFT increased from 107 to 125 ms
relative to paired Poly. The Strata and paired rows are earlier runs on the
same MSI with the same prompt and limits.

For the same 43 input tokens, the engines reported these median prompt
rates in tokens/s. They exclude token generation. Fixed request costs matter
on such short prompts.

| Quantization | Paired Poly | Grouped Poly | Strata with MTP |
| --- | ---: | ---: | ---: |
| IQ2_XS | 456.0 | 455.5 | 227.0 |
| IQ3_S | 634.1 | 652.8 | 239.4 |
| Q4_K_M-Compact | 507.5 | 485.8 | 217.3 |

One grouped IQ3 request with 2036 fresh tokens reached 1195.9 tokens/s
(1702 ms, context 4096). We have no matching long Strata run here.

To compare the original replay with both changes, save the first example's IDs
as space-separated numbers. Use a new output directory each time.

```sh
python tools/bench/qwen4_cuda.py EXE GGUF IDS OUT --compare both --resident --context 2048 --prompt-batch 64 --vram-reserve 512
```

Use `--compare attention` to leave the mixer unchanged. For the sparse transition
and live resize check on IQ3, use context 4096 and append
`--mtp-only --boundary LONG_IDS --reserve 10000`. LONG_IDS contains the 8192-token
example. The check starts generation at 2036 tokens and compares 48 output IDs.
Choose the reserve for the card. It must force some expert calls onto the CPU.

For the single-token check use `--compare decode` instead of `--compare attention --mtp-only`.
This holds the mixer format and attention replay constant. With a boundary file
and a reserve, it also checks 48 generated tokens after restoring the cache.

Use `--compare paired` for MTP with the same boundary and reserve arguments.
The script holds the mixer and attention settings constant. It checks short
outputs with all experts resident and compares the long continuation before
and after resizing. Different adaptive windows can change the output.

Use `--compare grouped` with the same arguments to compare token IDs with
the same grouped arithmetic on both sides. The reference selects the best
token on the host (top-k of one), which keeps commit and draft separate.
The candidate uses greedy device picks. Host logit transfer adds latency,
so this check cannot isolate the speed of joining the steps.

On MSI the grouped IQ3 candidate differed from the earlier ungrouped
reference on both prompts, so that comparison failed its exact ID check.
With grouped products on both sides, the separate host top-1 reference
matched all 128 short and 48 boundary IDs from the candidate. The logs
showed a two-row draft graph only for the candidate. This checks those
continuations, not all prompts or model quality.

Raising the reserve reduced 10496 slots to 6948 and the pressure guard
trimmed them to 6926. The CPU handled 858 of 15720 calls. After restoring
all slots, the engine reused 2035 prompt tokens and reproduced all 48
boundary IDs. All 17520 expert calls then ran on the GPU.

In the paired IQ3 check, the reserve reduced the cache from 10496 to 6949
slots. The CPU handled 1101 of 16032 expert calls during the hybrid request.
Restoring the reserve to 512 MiB restored all slots. The next request reused
2035 prompt tokens and all 48 output IDs matched the original continuation
across position 2052. This checks restoration. The hybrid reply itself differed.

In the IQ3 single-token check, both paths produced the same short reply and
the same 48 IDs across the sparse cutoff. Raising the reserve to 10000 MiB
reduced the cache from 10240 to 7064 slots. The hybrid request used the CPU
for 751 of 15360 expert calls and its output changed. Restoring the reserve
brought back all slots and reproduced all 48 original IDs. Both requests
reused 2035 tokens. On Compact in the short benchmark, the Windows pressure
guard trimmed the cache to 10104 slots. Two of three replies matched the
earlier attention+mix runs. These comparisons are against Poly.

On this separate IQ3 MTP check, attention replay alone raised median decode
from 144.42 to 165.94 tokens/s. TTFT was 79.36 and 78.28 ms. All three short
replies and the 48 tokens across the sparse cutoff matched. With the reserve,
the cache shrank from 10496 to 6899 slots. The hybrid reply changed. After
restoring all slots, Poly reused 2035 tokens and reproduced the first 16 IDs
of the original long-prompt reply. This checks those inputs only.

### Earlier CUDA replay measurements on Compact

Set `STRATA_POLY_QWEN4_CUDA_GRAPHS=1` before starting the engine to record and
replay fixed recurrent layers on Compact. This is off by default for Compact. `--no-graphs`
still disables it. Layer 1 reads token history on the host. It stays outside layer replay.
Attention also stays outside replay unless the optional attention switch is on. Poly still places
experts, grows KV and resizes the cache during use.

On Windows with AD-Q4_K_M-Compact, FP16 KV, mmap PLE and automatic expert placement,
we timed three greedy replies to the 43-token prompt from `qwen4_metal.py`.
Each reply generated 128 tokens. Median streamed decode rates in tokens/s:

* RTX 5090 Laptop, 24 GiB. Replay changed 51.8 to 78.1 without MTP and 60.4 to
  106.2 with MTP. Individual runs varied widely.
* RTX 4070 Laptop, 8 GiB. Replay changed 42.1 to 43.8 without MTP and 55.4 to
  52.3 with MTP.

These are throughput observations. Greedy outputs differed. Even with replay off
and the same 8500 experts fixed on the 5090, repeated replies diverged. Exact
replay parity on Compact remains unverified.

In separate runs with replay on, median time to the first token without and with
MTP was 261 and 298 ms on the 5090 (8500 fixed slots), and 260 and 265 ms on the
4070 (automatic placement, 64-token prompt batch). These settings differ from
the throughput runs above.

With replay and MTP, raising and releasing the reserve exercised CPU fallback.
The cache grew back from 7502 to 9790 slots on the 5090 and from 836 to 1558 on
the 4070. Both reused 257 tokens of a parked 258-token prompt. The 4070 continuation
changed after resizing.

To reproduce, save the first prompt from `cases()` as space-separated token IDs.
Run `python tools/bench/qwen4_cuda.py EXE GGUF IDS NEW_OUTPUT_DIR --reserve MIB`.
We used 5500 MiB on the 5090 and 2400 on the 4070. Omit the reserve to skip resizing.
For a separate repeatability check set `STRATA_GPU_EXPERTS` to a count that fits,
omit the reserve and compare the cache hashes in the logs. Unset it afterwards.

### Short requests on Metal

On the M4 Max with 48 GiB, we timed the same 43-token prompt three times after
warmup, with polling on, mmap PLE, automatic placement and no reused prompt tokens.
Median time from the native request to the first token, followed by median streamed
decode speed, with MTP off and then on:

* AD-IQ2_XS. 228 ms and 54.6 tokens/s, then 237 ms and 72.4 tokens/s.
* AD-IQ3_S. 225 ms and 77.4 tokens/s, then 230 ms and 108.0 tokens/s.
* AD-Q4_K_M-Compact. 235 ms and 85.9 tokens/s, then 304 ms and 60.8 tokens/s.
  One MTP request took 27.4 seconds to return its first token. With a 64-token
  prompt batch we also observed a long pause during decode. A process sample
  caught the main thread refilling the expert cache during a resize.

The files use different formats even outside the routed experts. IQ2 uses Q5_K
for stream mixing and Q6_K for many dense projections. IQ3 uses the fast Q8
path there. Only Compact matches the fused expert path. With one input token
and 12 output tokens, Metal profiling level 2 counted 24041, 15317 and 10517
dispatches respectively. This profiling mode changes scheduling. Use ordinary
runs for throughput. MTP acceptance also depends on the prompt.

### Metal decode and memory

The Qwen4 kernels read the current Poly expert slots. They keep no second copy of the experts.
When all slots are present, supported Compact layers can read the selected weights directly.
The trunk can run the router and shared projections together for one token or a verification pair.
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
while waiting for single-token logits, a draft or a verification window. This can occupy a CPU core.
It defaults to off and applies only with Metal optimization enabled and all experts resident.
Hybrid requests use the regular wait even when the variable is set. The reserve,
eviction policy and conversation cache settings stay the same.

### Compact measurements

On the same M4 Max with 48 GiB, the original Poly port decoded 48.43 tokens/s after
43 input tokens and 29.39 after 8192. With four SIMD groups per Q8 dispatch group and
`STRATA_POLY_QWEN4_SPIN=1`, the medians were **89.57** and **83.40**. These runs used
one-token windows, no lookup and no MTP. The earlier Strata run reached 91.51 and 89.22.
These were separate runs on the same machine. See the [optimized medians](qwen4-metal-optimized.csv)
and the original results below. Set the polling variable explicitly to reproduce the optimized run.

### Two-token verification on Metal

With embedded MTP, the trunk checks the current token and one proposed token together.
The two rows share Q8 weight reads in dense projections and hyper-connections. The recurrent
kernel keeps both steps in one dispatch. It saves the state after the first row in Poly's
existing rollback buffer. A rejected proposal can then be replaced without replaying the prefix.
At attention tile boundaries each row uses the reduction order of its single-token position.

The [paired measurements](qwen4-metal-mtp.csv) use AtomicChat AD-Q4_K_M-Compact on an M4 Max
with 48 GiB. The comparison build was `ab03575dd`. The new MTP medians were 98.47, 93.29,
93.96 and 101.74 confirmed tokens/s after 43, 256, 2048 and 8192 input tokens. All three
runs per input reproduced the greedy IDs of the corresponding no-MTP control. A checkpoint
probe also reproduced the next logits exactly after rejecting a token and restoring state.
These checks cover the measured prompts only. The runs were sequential and throughput
varied, especially on short inputs. The comparison includes extending optional polling to MTP.

For this benchmark only, the expert split was held fixed and all expert calls ran on the GPU.
With MTP the expert cache was 19.9 GiB, versus 19.1 GiB without it. The 8192-token case
allocated KV up front because a frozen cache could not release memory for KV growth.
Keep the freeze variable unset for normal use. Under memory pressure a live resize can
refill the entire expert cache and pause generation. In one separate pressure test,
two resizes coincided with a 56-second decode of 16 tokens.

With MTP, growing KV and a 64-token prompt batch, the live resize test evicted all
10496 experts. Poly automatically refilled 6365 slots. A hybrid request reused 8191
tokens and ran 2726 of 11272 expert calls on the CPU. After releasing the reserve,
the cache grew from 4005 slots to 10496. The original 16-token continuation matched.
The adaptive drafter offered no guesses on that last short replay. The separate
checkpoint probe explicitly exercises rejection. Recovery depends on available RAM.
With a 256-token prompt batch one run recovered only 10359 slots within eight requests.

Run each mode separately with fresh output files. The benchmark checks GPU expert counts.

```sh
for mode in poly mtp; do
  STRATA_FREEZE_EXPERTS=1 STRATA_POLY_QWEN4_SPIN=1 python3 tools/bench/qwen4_metal.py "$mode" \
    --exe "$POLY" --model "$GGUF" --pack "$PACK" --poly-prompt-batch 256 --poly-require-gpu \
    --sizes 43 256 2048 --out "$mode-short.jsonl"
  STRATA_FREEZE_EXPERTS=1 STRATA_POLY_QWEN4_SPIN=1 python3 tools/bench/qwen4_metal.py "$mode" \
    --exe "$POLY" --model "$GGUF" --pack "$PACK" --poly-prompt-batch 256 --poly-require-gpu \
    --poly-kv-whole --sizes 8192 --out "$mode-long.jsonl"
done
```

For the checkpoint probe, append `--kv-whole` to allocate KV at startup and use 256-token
prompt chunks. For the live resize check, append `--mtp` to `qwen4_resize.py`'s arguments.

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
