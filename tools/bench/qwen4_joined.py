"""Compare greedy Metal MTP across the sparse cutoff with a reference build."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from qwen4_metal import Tokenizer, cases, native


def run(exe, model, ids, candidate):
    args = [exe, "--model", model, "--serve", "--qwen4-metal-fast", "--qwen4-mtp",
            "--window", "2", "--lookup", "0", "--max-context", "9216", "--prompt-batch", "64",
            "--kv", "fp16", "--ple-io", "mmap", "--conversation-cache-mib", "0"]
    env = dict(os.environ, STRATA_POLY_QWEN4_TRACE="1")
    with tempfile.TemporaryFile(mode="w+") as log, subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env
    ) as p:
        try:
            if not any(line.startswith("READY ") for line in p.stdout):
                raise RuntimeError("engine did not start")
            native(p, [42, 43], 4)
            times, tokens, pp, accepted, offered, reused, _, finish, n = native(p, ids, 256, require_gpu=True)
            assert not reused and n == 256 and finish == "length"
            assert 0 < accepted < offered, "need both acceptance and rollback"
            print(exe, "accepted", accepted, "of", offered, "prefill", round(len(ids)*1000/pp, 1),
                  "decode", round((n-1)/(times[-1]-times[0]), 1), flush=True)
        finally:
            if p.poll() is None:
                print("QUIT", file=p.stdin, flush=True)
            p.wait()
            log.seek(0)
            lines = log.readlines()
            if p.returncode:
                raise RuntimeError("".join(lines[-12:]))
        if candidate:
            positions = [int(line.split()[-1]) for line in lines if "Metal joined draft at" in line]
            assert any(pos >= 2052 for pos in positions), positions
            print("First joined positions", positions)
        return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer")
    a = parser.parse_args()
    ids = next(ids for ids, _ in cases(Tokenizer.from_dir(a.tokenizer)) if len(ids) == 2048)
    ref = run(a.reference, a.model, ids, False)
    actual = run(a.candidate, a.model, ids, True)
    if actual != ref:
        raise RuntimeError(f"first differing output at {next(i for i in range(len(ref)) if actual[i] != ref[i])}")
    print("All 256 output IDs match")


if __name__ == "__main__":
    main()
