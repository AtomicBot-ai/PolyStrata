"""Create a writable Qwen4-35B-A3B expert profile from four public, synthetic requests."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from qwen4_cuda import generate, response


QUESTIONS = (
    "Explain why clouds form and how rain starts.",
    "Write a Python function for merging two sorted arrays.",
    "Plan a train trip across Italy for a family.",
    "Explain fractions with pizza and give three examples.",
)


def prompt(text):
    # Qwen4 chat template and single-byte tokens for printable ASCII. No
    # tokenizer dependency. The generated text accounts for most of the trace.
    if not all(" " <= c <= "~" for c in text):
        raise ValueError("expected printable ASCII")
    body = [220 if c == " " else ord(c) - 33 for c in text]
    return [248045, 846, 198, *body, 248046, 198, 248045, 74455, 198, 248068, 248069]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("model", help="AtomicChat Qwen4-35B-A3B GGUF")
    parser.add_argument("output", type=Path, help="new profile for this model")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file to preserve the existing profile")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        profile = Path(tmp) / "counts.txt"
        cmd = [args.exe, "--serve", "--model", args.model, "--max-context", "33792",
               "--kv", "fp16", "--lookup", "0", "--conversation-cache-mib", "0",
               "--window", "2", "--qwen4-mtp", "--ple-io", "mmap", "--vram-reserve-mib", "512",
               "--expert-profile", str(profile)]
        # A new calibration must not start with the built-in counts.
        env = dict(os.environ, STRATA_Q80_ROWS1="1", STRATA_EXP_MODE="8", STRATA_POLY_QWEN4_AUTO="0")
        with subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
            try:
                response(p, "READY")
                for question in QUESTIONS:
                    result = generate(p, list(map(str, prompt(question))), 160)
                    print(question, len(result["ids"]), "tokens", flush=True)
            finally:
                if p.poll() is None:
                    print("QUIT", file=p.stdin, flush=True)
        if p.returncode or not profile.is_file() or not profile.stat().st_size:
            raise RuntimeError("engine did not finish writing a profile")
        with args.output.open("xb") as out:
            out.write(profile.read_bytes())
    print("Use --expert-profile", args.output)


if __name__ == "__main__":
    main()
