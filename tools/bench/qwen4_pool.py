"""Check Qwen4 CUDA bounded replay against mapped experts, including a live resize."""

import argparse
import os
from pathlib import Path
import subprocess

from qwen4_cuda import generate, resize, response


def check(args, bounded, live=False):
    # Hold the placement policy constant. Dynamic swaps can change the order
    # of floating point additions even when all weights are identical.
    env = dict(os.environ, STRATA_POLY_QWEN4_PARALLEL_PLE=str(int(bounded)),
               STRATA_POLY_QWEN4_POOL_REPLAY=str(int(bounded)))
    cmd = [args.exe, "--serve", "--model", args.model, "--max-context", "9216",
           "--kv", "fp16", "--window", "2", "--qwen4-mtp", "--lookup", "0",
           "--ple-io", "mmap", "--ram-experts-mib", "1024" if bounded else "-1",
           "--cpu-share", "0", "--expert-swaps", "0", "--conversation-cache-mib", "0",
           "--vram-reserve-mib", "512"]
    if bounded and args.pressure_floor_mib is not None:
        env["STRATA_POLY_QWEN4_TRIM"] = "1"
        cmd.extend(["--conversation-cache-min-free-mib", str(args.pressure_floor_mib)])
    if not live:
        env.update(STRATA_GPU_EXPERTS="2304", STRATA_FREEZE_EXPERTS="1")
    answers = []
    with subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        try:
            info, _, _ = response(p, "INFO")
            initial = int(dict(field.split("=", 1) for field in info[1:])["expert_slots"])
            if not live and initial != 2304:
                raise RuntimeError(f"expected fixed placement, got {initial} slots")
            response(p, "READY")
            sizes = []
            for i, reserve in enumerate(("512", "1536", "512")):
                slots = resize(p, reserve) if live else initial
                sizes.append(slots)
                if live and i == 2 and not (sizes[1] < sizes[0] and sizes[1] < sizes[2]):
                    raise RuntimeError(f"expected a shrink and recovery, got {sizes}")
                ids = [str(42 + i)] + args.ids[-127:]
                r = generate(p, ids, 32)
                if (len(r["ids"]) != 32 or not r["offered"] or r["reused"]
                        or not 0 < r["gpu"] < r["total"]):
                    raise RuntimeError(f"expected uncached hybrid MTP, got {r}")
                answers.append((slots, r["ids"]))
                print("pool" if bounded else "mapped", reserve if live else "fixed", slots, r["accepted"], r["offered"], flush=True)
        finally:
            if p.poll() is None:
                print("QUIT", file=p.stdin, flush=True)
    if p.returncode:
        raise RuntimeError(f"engine exited with {p.returncode}")
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("model")
    parser.add_argument("fixture", type=Path, help="space-separated Qwen4 token IDs")
    parser.add_argument("--only", choices=("parity", "resize"))
    parser.add_argument("--pressure-floor-mib", type=int,
                        help="exercise Windows ranked trimming in the bounded run with this host RAM floor")
    args = parser.parse_args()
    args.ids = args.fixture.read_text().split()
    if len(args.ids) < 127:
        parser.error("need at least 127 token IDs")
    if args.only != "parity":
        check(args, True, live=True)
    if args.only == "resize":
        return
    reference, bounded = check(args, False), check(args, True)
    for i, ((a, x), (b, y)) in enumerate(zip(reference, bounded)):
        if a != b or x != y:
            first = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), None)
            raise RuntimeError(f"request {i}: slots {a}/{b}, first difference {first}")
    print("Matched placement and all 96 generated tokens.")


if __name__ == "__main__":
    main()
