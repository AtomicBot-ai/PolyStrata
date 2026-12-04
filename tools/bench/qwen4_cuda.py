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


def generate(p, prompt, limit):
    start = time.perf_counter()
    fields, ids, times = response(
        p, "DONE", f"GEN {limit} temperature=0 " + ",".join(prompt)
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


def run(a, mtp, graphs, prompt):
    tag = f"mtp{mtp}-graphs{graphs}"
    cmd = [
        a.exe,
        "--serve",
        "--model",
        a.model,
        "--max-context",
        "9216",
        "--kv",
        "fp16",
        "--lookup",
        "0",
        "--ple-io",
        "mmap",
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
    env = dict(os.environ, STRATA_POLY_QWEN4_CUDA_GRAPHS=str(graphs))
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
            generate(p, prompt, 12)
            samples = []
            # The minimum parking length excludes the short timing requests.
            for i in range(a.samples):
                generate(p, [str(42 + i), "43"], 4)
                row = generate(p, prompt, 128)
                if row["reused"] or (mtp and not row["offered"]):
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
            if graphs and mtp and a.reserve:
                parked = prompt * max(6, 2 + 129 // len(prompt))
                generate(p, parked, 16)
                generate(p, ["42", "43"], 4)
                small = resize(p, a.reserve)
                hybrid = generate(p, parked, 16)
                generate(p, ["45", "46"], 4)
                restored = resize(p, "")
                again = generate(p, parked, 16)
                print("resize", small, restored, hybrid, again, flush=True)
                if not (
                    small < restored
                    and hybrid["gpu"] < hybrid["total"]
                    and min(hybrid["reused"], again["reused"]) >= len(parked) - 1
                ):
                    raise RuntimeError(
                        "cache shrink, CPU fallback, parked reuse or growth missing"
                    )
            return samples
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
        "--reserve",
        type=int,
        help="exercise live resizing with this VRAM reserve in MiB",
    )
    a = ap.parse_args()
    prompt = a.ids.read_text().split()
    fixed = bool(os.getenv("STRATA_GPU_EXPERTS"))
    if not prompt or len(prompt) > 1500:
        ap.error("supply 1 to 1500 prompt token IDs")
    if a.samples < 1 or (a.reserve and fixed):
        ap.error("use positive samples and a dynamic cache for resizing")
    a.out.mkdir()
    failed = False
    for mtp in (0, 1):
        base, replay = [run(a, mtp, g, prompt) for g in (0, 1)]
        matches = [x["ids"] == y["ids"] for x, y in zip(base, replay)]
        print("matching greedy IDs", matches, flush=True)
        stable = [
            len({tuple(r["ids"]) for r in group}) == 1 for group in (base, replay)
        ]
        if a.samples > 1:
            print("repeatable within each mode", stable, flush=True)
        failed |= fixed and (not all(matches) or not all(stable))
    if failed:
        raise SystemExit(
            "fixed-cache outputs differ; inspect repeatability and the cache hashes in the logs"
        )
