"""Link the probe against the same objects as strata-poly (CMake Unix Makefiles)."""
import argparse
from pathlib import Path
import shlex
import subprocess

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("poly_build", type=Path)
ap.add_argument("llama_source", type=Path)
ap.add_argument("llama_build", type=Path)
a = ap.parse_args()
src = Path(__file__).resolve().with_name("qwen4_probe.cpp")
engine = src.parents[2] / "engine/src/poly"
target = a.poly_build / "CMakeFiles/strata-poly.dir"
flags = [arg for line in (target / "flags.make").read_text().splitlines()
         if line.startswith("CXX_") for arg in shlex.split(line.split(" = ", 1)[1])]
link = shlex.split((target / "link.txt").read_text())
if sum(x.endswith("/main.cpp.o") for x in link) != 1 or link[link.index("-o")+1] != "strata-poly":
    raise RuntimeError("unexpected CMake link command")
subprocess.run([link[0], *flags, "-I"+str(engine), "-c", src, "-o", "probe.o"], cwd=a.poly_build, check=True)
link[link.index("-o")+1] = "probe"
subprocess.run(["probe.o" if x.endswith("/main.cpp.o") else x for x in link], cwd=a.poly_build, check=True)
lib = (a.llama_build / "bin").resolve()
subprocess.run(["c++", "-std=c++20", "-DQ4_LLAMA", "-I"+str(a.llama_source/"include"),
                "-I"+str(a.llama_source/"ggml/include"), src, "-L"+str(lib), "-Wl,-rpath,"+str(lib),
                "-lllama", "-lggml", "-o", a.poly_build/"llama-probe"], check=True)
