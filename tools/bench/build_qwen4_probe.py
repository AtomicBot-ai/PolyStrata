"""Link the probe against the same objects as strata-poly (CMake Unix Makefiles)."""

import argparse
from pathlib import Path
import sys
import shlex
import subprocess

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("poly_build", type=Path)
ap.add_argument("--t1-only", action="store_true")
ap.add_argument("llama_source", type=Path, nargs="?")
ap.add_argument("llama_build", type=Path, nargs="?")
a = ap.parse_args()
if not a.t1_only and not (a.llama_source and a.llama_build):
    ap.error("supply both llama paths or --t1-only")
name = "t1" if a.t1_only else "probe"
src = Path(__file__).resolve().with_name(f"qwen4_{name}.cpp")
engine = src.parents[2] / "engine/src/poly"
target = a.poly_build / "CMakeFiles/strata-poly.dir"
flags = [
    arg
    for line in (target / "flags.make").read_text().splitlines()
    if line.startswith("CXX_")
    for arg in shlex.split(line.split(" = ", 1)[1])
]
link = shlex.split((target / "link.txt").read_text())
if (
    sum(x.endswith("/main.cpp.o") for x in link) != 1
    or link[link.index("-o") + 1] != "strata-poly"
):
    raise RuntimeError("unexpected CMake link command")
subprocess.run(
    [link[0], *flags, "-I" + str(engine), "-c", src, "-o", name + ".o"],
    cwd=a.poly_build,
    check=True,
)
link[link.index("-o") + 1] = name
subprocess.run(
    [name + ".o" if x.endswith("/main.cpp.o") else x for x in link],
    cwd=a.poly_build,
    check=True,
)
if a.t1_only:
    sys.exit(0)
lib = (a.llama_build / "bin").resolve()
subprocess.run(
    [
        "c++",
        "-std=c++20",
        "-DQ4_LLAMA",
        "-I" + str(a.llama_source / "include"),
        "-I" + str(a.llama_source / "ggml/include"),
        src,
        "-L" + str(lib),
        "-Wl,-rpath," + str(lib),
        "-lllama",
        "-lggml",
        "-o",
        a.poly_build / "llama-probe",
    ],
    check=True,
)
