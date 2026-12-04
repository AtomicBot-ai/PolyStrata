"""Compare Qwen4 CUDA graph replay on the same IDs, then resize the live expert cache."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


def response(p, end, command=None):
    if command:
        print(command, file=p.stdin, flush=True)
    ids, times = [], []
    for line in p.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "T":
            times.append(time.perf_counter())
            ids.append(int(fields[1]))
        elif fields[0] == end:
            return fields, ids, times
        elif fields[0] in ("BAD", "ERR"):
            raise RuntimeError(line)
    raise RuntimeError(f"engine stopped before {end}")


def generate(p, prompt, limit, sampling="temperature=0"):
    start = time.perf_counter()
    fields, ids, times = response(
        p, "DONE", f"GEN {limit} {sampling} " + ",".join(prompt)
    )
    if len(ids) != int(fields[1]) or len(ids) < 2 or fields[5] == "nonfinite":
        raise RuntimeError(fields)
    return dict(
        ids=ids,
        ttft_ms=1000 * (times[0] - start),
        tps=(len(ids) - 1) / (times[-1] - times[0]),
        accepted=int(fields[6]),
        offered=int(fields[7]),
        reused=int(fields[8]),
        gpu=int(fields[9]),
        total=int(fields[10]),
    )


def resize(p, reserve):
    fields, _, _ = response(p, "VRAM", f"VRAM {reserve}".strip())
    print(*fields, flush=True)
    return int(dict(x.split("=", 1) for x in fields[1:] if "=" in x)["expert_slots"])


def run(a, mtp, candidate, prompt):
    # Compare replay itself, or keep replay enabled and isolate Qwen4 changes.
    attention = candidate and a.compare != "graphs"
    mix = {"both": "1", "bf16": "bf16"}.get(a.compare, "0") if candidate else "0"
    decode = a.compare == "decode"
    grouped = a.compare == "grouped"
    paired = a.compare == "paired" or grouped
    # With just one candidate the host sampler still picks argmax, but
    # reads logits and therefore runs keep and draft separately.
    sampling = "temperature=1 top_k=1" if grouped and not candidate else "temperature=0"
    if decode or paired:
        attention, mix = True, "bf16"
    tag = f"mtp{mtp}-{a.compare}{candidate}"
    cmd = [
        a.exe,
        "--serve",
        "--model",
        a.model,
        "--max-context",
        str(a.context),
        "--kv",
        "fp16",
        "--lookup",
        "0",
        "--ple-io",
        "ram" if a.resident else "mmap",
        "--conversation-cache-mib",
        "512",
        "--conversation-cache-min-tokens",
        str(len(prompt) + 129),
        "--window",
        str(1 + mtp),
        "--qwen4-mtp" if mtp else "--no-draft",
    ]
    if a.prompt_batch:
        cmd.extend(["--prompt-batch", str(a.prompt_batch)])
    if a.resident:
        cmd.extend(["--ram-experts-mib", "-1", "--lock-experts"])
    if a.vram_reserve is not None:
        cmd.extend(["--vram-reserve-mib", str(a.vram_reserve)])
    env = dict(
        os.environ,
        STRATA_POLY_QWEN4_CUDA_GRAPHS=str(int(candidate or a.compare != "graphs")),
        STRATA_POLY_QWEN4_CUDA_ATTN=str(int(attention)),
        STRATA_POLY_QWEN4_CUDA_MIX=mix,
        STRATA_POLY_QWEN4_CUDA_MTP=str(int(grouped or (paired and candidate))),
        STRATA_POLY_QWEN4_CUDA_GROUP=str(int(grouped)),
        STRATA_POLY_QWEN4_CUDA_PASS=str(int(decode and candidate)),
        STRATA_POLY_QWEN4_CUDA_QFUSE=str(int(decode and candidate)),
    )
    if grouped:
        env.update(STRATA_EXP_MODE="8", STRATA_Q80_ROWS1="1", STRATA_POLY_QWEN4_TRACE="1")
    with (
        (a.out / (tag + ".log")).open("x") as log,
        subprocess.Popen(
            cmd,
            env=env,
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
        ) as p,
    ):
        try:
            response(p, "READY")
            generate(p, prompt, 12 if a.compare == "graphs" else 16, sampling)
            samples = []
            # The minimum parking length excludes the short timing requests.
            for i in range(a.samples):
                if a.compare == "graphs":
                    generate(p, [str(42 + i), "43"], 4)
                else:
                    generate(p, ["42", "43"], 3, sampling)
                row = generate(p, prompt, 128, sampling)
                if (
                    row["reused"]
                    or len(row["ids"]) != 128
                    or (mtp and not row["offered"])
                ):
                    raise RuntimeError(
                        f"unexpected prompt reuse or inactive MTP: {row}"
                    )
                samples.append(row)
                print(tag, {k: v for k, v in row.items() if k != "ids"}, flush=True)
            (a.out / (tag + ".json")).write_text(json.dumps(samples))
            print(
                tag,
                "median tok/s",
                statistics.median(r["tps"] for r in samples),
                "median TTFT ms",
                statistics.median(r["ttft_ms"] for r in samples),
                flush=True,
            )
            boundary = None
            if a.boundary:
                # Enter sparse selection during decode, after replaying index
                # writes. A prefill beyond the cutoff would miss stale positions.
                boundary = generate(p, a.boundary, 48, sampling)
                if len(boundary["ids"]) != 48 or (mtp and not boundary["offered"]):
                    raise RuntimeError("boundary request ended early or did not draft")
                (a.out / (tag + "-boundary.json")).write_text(json.dumps(boundary))
            if candidate and (mtp or decode) and a.reserve:
                parked = a.boundary or prompt * max(6, 2 + 129 // len(prompt))
                if not boundary:
                    generate(p, parked, 16)
                generate(p, ["42", "43"], 4)
                small = resize(p, a.reserve)
                # Exercise per-layer replay on both sides of a live resize too.
                length = 48 if (decode or paired) and boundary else 16
                hybrid = generate(p, parked, length)
                generate(p, ["45", "46"], 4)
                restored = resize(p, "")
                again = generate(p, parked, length)
                print("resize", small, restored, hybrid, again, flush=True)
                if boundary:
                    print(
                        "restored IDs match",
                        again["ids"] == boundary["ids"][:length],
                        flush=True,
                    )
                if (decode or paired) and boundary and again["ids"] != boundary["ids"][:length]:
                    raise RuntimeError("restored output differs")
                if not (
                    len(hybrid["ids"]) == len(again["ids"]) == length
                    and small < restored
                    and hybrid["gpu"] < hybrid["total"]
                    and min(hybrid["reused"], again["reused"]) >= len(parked) - 1
                ):
                    raise RuntimeError(
                        "cache shrink, CPU fallback, parked reuse or growth missing"
                    )
            return samples, boundary
        finally:
            if p.poll() is None:
                print("QUIT", file=p.stdin, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exe")
    ap.add_argument("model")
    ap.add_argument("ids", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--prompt-batch", type=int)
    ap.add_argument(
        "--compare",
        choices=("graphs", "attention", "both", "bf16", "decode", "paired", "grouped"),
        default="graphs",
        help=(
            "compare graphs against direct execution, or attention, both, or BF16 against graphs. "
            "decode and paired keep attention and mixer settings fixed and compare "
            "single-token and MTP replay respectively. grouped checks joined GPU "
            "drafting against host top-1 with the same grouped experts"
        ),
    )
    ap.add_argument(
        "--resident",
        action="store_true",
        help="lock PLE and request locked CPU experts",
    )
    ap.add_argument(
        "--boundary",
        type=Path,
        help="use the first 2036 IDs from this file to cross the sparse cutoff",
    )
    ap.add_argument("--mtp-only", action="store_true")
    ap.add_argument("--context", type=int, default=9216)
    ap.add_argument("--vram-reserve", type=int, help="initial reserve in MiB")
    ap.add_argument(
        "--reserve",
        type=int,
        help="exercise live resizing with this VRAM reserve in MiB",
    )
    a = ap.parse_args()
    prompt = a.ids.read_text().split()
    if a.boundary:
        a.boundary = a.boundary.read_text().split()[:2036]
        if len(a.boundary) != 2036 or a.context < 2084:
            ap.error(
                "boundary check needs 2036 IDs and at least 2084 context positions"
            )
    fixed = bool(os.getenv("STRATA_GPU_EXPERTS"))
    if not prompt or len(prompt) > 1500:
        ap.error("supply 1 to 1500 prompt token IDs")
    if len(prompt) + 128 > a.context or (
        a.reserve and len(prompt) * max(6, 2 + 129 // len(prompt)) + 16 > a.context
    ):
        ap.error("context too small for the requested measurement")
    if a.samples < 1 or (a.reserve and fixed):
        ap.error("use positive samples and a dynamic cache for resizing")
    if a.compare == "decode" and a.mtp_only:
        ap.error("decode requires drafting off")
    a.out.mkdir()
    failed = False
    modes = (0, 1)
    if a.compare == "decode":
        modes = (0,)
    elif a.mtp_only or a.compare in ("paired", "grouped"):
        modes = (1,)
    for mtp in modes:
        (base, before), (replay, after) = [run(a, mtp, g, prompt) for g in (0, 1)]
        if before:
            same = before["ids"] == after["ids"]
            print("matching sparse boundary IDs", same, flush=True)
            failed |= not same
        matches = [x["ids"] == y["ids"] for x, y in zip(base, replay)]
        print("matching greedy IDs", matches, flush=True)
        stable = [
            len({tuple(r["ids"]) for r in group}) == 1 for group in (base, replay)
        ]
        if a.samples > 1:
            print("repeatable within each mode", stable, flush=True)
        resident = all(r["gpu"] == r["total"] for r in base + replay)
        if a.compare == "grouped":
            logs = [(a.out / f"mtp1-grouped{i}.log").read_text(errors="replace") for i in (0, 1)]
            joined = "Qwen4 draft rows=2 graph=1"
            if not all("Qwen4 grouped experts" in log for log in logs):
                raise RuntimeError("grouped expert path missing")
            if joined in logs[0] or (resident and joined not in logs[1]):
                raise RuntimeError("unexpected joined draft graph coverage")
            print("joined draft graph exercised", joined in logs[1], flush=True)
        strict = fixed or (a.compare in ("decode", "paired", "grouped") and resident)
        failed |= strict and (not all(matches) or not all(stable))
    if failed:
        raise SystemExit(
            "outputs differ; inspect repeatability, placement and boundary results"
        )
