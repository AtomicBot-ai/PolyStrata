"""Exercise live Metal expert eviction, parked Qwen4 state and full-cache recovery."""

import os
import re
import tempfile
import subprocess
import sys
from pathlib import Path

exe, model, fixture = sys.argv[1:]
prompt = list(map(int, Path(fixture).read_text().split()))
assert len(prompt) == 8192
log = tempfile.NamedTemporaryFile()
p = subprocess.Popen(
    [
        exe,
        "--model",
        model,
        "--serve",
        "--window",
        "1",
        "--no-draft",
        "--lookup",
        "0",
        "--max-context",
        "9216",
        "--kv",
        "fp16",
        "--ple-io",
        "mmap",
        "--conversation-cache-mib",
        "768",
        "--conversation-cache-min-tokens",
        "1",
        "--conversation-cache-min-free-mib",
        "256",
    ],
    env=dict(os.environ, STRATA_METAL_PROF="1"),
    stderr=log,
    text=True,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
)


def reply(command, end):
    if command:
        print(command, file=p.stdin, flush=True)
    tokens = []
    for line in p.stdout:
        if line.startswith("ERR"):
            raise RuntimeError(line)
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        if line.startswith(end + " "):
            print(line.strip(), flush=True)
            return line.split(), tokens
    raise RuntimeError("engine stopped")


def generate(ids, hybrid=False):
    fields, tokens = reply("GEN 16 temperature=0 " + ",".join(map(str, ids)), "DONE")
    assert len(tokens) == int(fields[1]) == 16 and fields[5] != "nonfinite"
    if hybrid:
        hits, total = map(int, fields[9:11])
        assert 0 < hits < total, (hits, total)
    return tokens, int(fields[8])


def resize(command):
    fields, _ = reply(command, "VRAM")
    return {k: int(v) for k, v in (field.split("=") for field in fields[1:])}


try:
    initial, _ = reply(None, "INFO")
    reply(None, "READY")
    first, _ = generate(prompt)
    generate([42, 43, 44])
    small = resize("VRAM 22000")
    assert f"expert_slots={small['expert_slots_full']}" in initial
    assert 0 < small["expert_slots"] < small["expert_slots_full"]
    _, reused = generate(prompt + first + [198], hybrid=True)
    assert reused >= len(prompt) - 1, reused
    full = resize("VRAM")
    # Balanced Metal samples free host RAM across requests before growing.
    # Reading the native log avoids issuing another VRAM command, which would
    # destroy the cache we are trying to observe.
    for i in range(8):
        generate([45, 46, 47 + i])
        changes = re.findall(
            r"the expert cache \d+ -> (\d+)", Path(log.name).read_text()
        )
        current = int(changes[-1]) if changes else full["expert_slots"]
        if current == full["expert_slots_full"]:
            break
    else:
        raise RuntimeError("full cache did not return within eight requests")
    again, reused = generate(prompt)
    assert reused >= len(prompt) - 1, reused
    assert again == first, (again, first)
    print("Recovered full cache and original greedy continuation")
finally:
    if p.poll() is None:
        print("QUIT", file=p.stdin, flush=True)
        p.wait(timeout=60)
    print(Path(log.name).read_text(), file=sys.stderr)
    log.close()
