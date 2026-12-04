"""Paired Qwen4 text benchmark. One resident engine per invocation, no shared prompt cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import threading
import time
import urllib.request as http

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal/tools"))
from strata_tokenizer import Tokenizer

clock = time.monotonic


def cases(tok):
    enc = lambda s: tok.encode(s, parse_special=True)
    start = enc("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n")
    end = enc("<|im_end|>\n<|im_start|>assistant\n<think></think>")
    short = start + enc("Explain how a B-tree works in 500 words, including insertion and deletion examples.") + end
    assert len(short) == 43
    yield short, 128
    for size, limit, task in [
        (256, 512, "Write a 1500 word tutorial on B-tree insertion and deletion with worked examples."),
        (2048, 256, "Implement a complete persistent B-tree in Python with tests and explain each function."),
        (8192, 256, "Write a detailed 1000 word analysis of these database notes and propose a recovery design."),
    ]:
        tail = enc("\n\n" + task) + end
        notes = enc("".join(f"Page {i} has sorted keys, a parent pointer and a checksum. "
                            f"Transaction {i+1} splits the page before committing its new root.\n" for i in range(500)))
        ids = start + notes[:size-len(start)-len(tail)] + tail
        assert len(ids) == size
        yield ids, limit


def system():
    return {key: sp.check_output(cmd, text=True).strip() for key, cmd in [
        ("swap", ["sysctl", "-n", "vm.swapusage"]), ("pressure", ["memory_pressure", "-Q"])]}


def native(p, ids, limit, require_gpu=False):
    start = clock()
    print("GEN", limit, "temperature=0", ",".join(map(str, ids)), file=p.stdin, flush=True)
    tokens, times = [], []
    for line in p.stdout:
        f = line.split()
        if not f:
            continue
        if f[0] == "T":
            times.append(clock())
            tokens.append(int(f[1]))
        elif f[0] == "DONE":
            assert int(f[1]) == len(tokens) and int(f[2]) == len(ids), line
            if require_gpu and (int(f[9]) == 0 or int(f[9]) != int(f[10])):
                raise RuntimeError(f"expected all expert calls on GPU, got {f[9]} of {f[10]}")
            return times, tokens, float(f[3]), int(f[6]), int(f[7]), int(f[8]), clock()-start, f[5], len(tokens)
        elif f[0] in ("ERR", "BAD"):
            raise RuntimeError(line)
    raise RuntimeError("engine stopped")


def llama(url, ids, limit):
    body = dict(prompt=ids, n_predict=limit, temperature=0, cache_prompt=False, stream=True,
                return_tokens=True, seed=1)
    start = clock()
    tokens, times = [], []
    with http.urlopen(http.Request(url+"/completion", json.dumps(body).encode(),
                                   {"Content-Type": "application/json"}), timeout=1800) as stream:
        for line in stream:
            if not line.startswith(b"data: {"):
                continue
            obj = json.loads(line[6:])
            new = obj.get("tokens", [])
            times.extend([clock()]*len(new))
            tokens.extend(new)
            if obj.get("stop"):
                t = obj["timings"]
                # The server can coalesce incomplete UTF-8 pieces and omit their IDs
                # from SSE. Its final counter still counts every evaluated token.
                assert t["prompt_n"] == len(ids) and not t.get("cache_n"), t
                return times, tokens, t["prompt_ms"], 0, 0, 0, clock()-start, obj["stop_type"], t["predicted_n"]
    raise RuntimeError("incomplete llama stream")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", choices=["strata", "poly", "mtp", "llama"])
    for name in ("exe", "model", "pack", "out"):
        ap.add_argument("--"+name, required=True, type=Path)
    ap.add_argument("--profile", type=Path)
    ap.add_argument("--sizes", nargs="+", type=int, default=[43,256,2048,8192])
    ap.add_argument("--port", type=int, default=18974)
    ap.add_argument("--poly-prompt-batch", type=int)
    ap.add_argument("--poly-kv-whole", action="store_true")
    ap.add_argument("--poly-require-gpu", action="store_true")
    a = ap.parse_args()
    if (a.poly_prompt_batch or a.poly_kv_whole or a.poly_require_gpu) and a.engine not in ("poly", "mtp"):
        ap.error("Poly memory settings require poly or mtp")
    tok = Tokenizer.from_dir(str(a.pack/"tokenizer"))
    inputs = list(cases(tok))
    url = f"http://127.0.0.1:{a.port}"
    args = [str(a.exe)]
    if a.engine == "llama":
        args += ["-m", str(a.model), "-c", "9216", "-np", "1", "-ngl", "999", "--host", "127.0.0.1",
                 "--port", str(a.port), "--cache-ram", "0", "-ctk", "f16", "-ctv", "f16"]
    else:
        args += ["--serve", "--max-context", "9216", "--conversation-cache-mib", "0", "--kv", "fp16"]
        if a.engine == "strata":
            args += ["--pack", str(a.pack), "--native", str(a.model), "--ple-gguf", str(a.model),
                     "--expert-profile", str(a.profile), "--expert-cache", "64", "--prefill", "auto",
                     "--spec", "2", "--suffix-draft", "0", "--lookup-max-t", "1", "--mmap-experts"]
        else:
            args += ["--model", str(a.model), "--lookup", "0", "--ple-io", "mmap"]
            if a.poly_prompt_batch:
                args += ["--prompt-batch", str(a.poly_prompt_batch)]
            if a.poly_kv_whole:
                args += ["--kv-whole"]
            args += ["--window", "2", "--qwen4-mtp"] if a.engine=="mtp" else ["--window", "1", "--no-draft"]
    before = system()
    start = clock()
    with a.out.with_suffix(".log").open("a") as log, a.out.open("a") as out:
        p = sp.Popen(args, stdin=sp.PIPE, stdout=log if a.engine=="llama" else sp.PIPE, stderr=log,
                     text=True, bufsize=1, env=dict(os.environ, STRATA_METAL_STREAM="0"))
        peak = [0]
        stop = threading.Event()
        def monitor():
            while not stop.wait(.5):
                rss = sp.run(["ps","-o","rss=","-p",str(p.pid)], capture_output=True, text=True).stdout.strip()
                if rss.isdigit():
                    peak[0] = max(peak[0],int(rss))
        threading.Thread(target=monitor,daemon=True).start()
        try:
            if a.engine=="llama":
                while p.poll() is None and clock()-start<900:
                    try:
                        with http.urlopen(url+"/health",timeout=2):
                            break
                    except OSError:
                        time.sleep(.2)
                else:
                    raise RuntimeError("llama startup failed")
                run = lambda ids,n: llama(url,ids,n)
            else:
                if not any(line.startswith("READY ") for line in p.stdout):
                    raise RuntimeError("native startup failed")
                run = lambda ids,n: native(p,ids,n,a.poly_require_gpu)
            load = clock()-start
            run(inputs[0][0],16)
            for ids,limit in inputs:
                if len(ids) not in a.sizes:
                    continue
                for rep in range(3):
                    if a.engine!="llama":
                        run([42,43],1)
                    ts,tokens,pp,accepted,offered,reused,total,finish,generated = run(ids,limit)
                    if reused or len(ts)<2 or (a.engine!="mtp" and offered):
                        raise RuntimeError((reused,len(ts),offered))
                    record = dict(engine=a.engine,model=a.model.name,rep=rep,context=9216,prompt=len(ids),
                                  poly_prompt_batch=a.poly_prompt_batch, poly_kv_whole=a.poly_kv_whole,
                                  poly_require_gpu=a.poly_require_gpu,
                                  input_sha=hashlib.sha256(bytes(json.dumps(ids),"utf8")).hexdigest(),
                                  limit=limit,generated=generated,stream_ids=len(tokens),finish=finish,load_s=load,total_s=total,
                                  ttft_s=total-(clock()-ts[0]),prefill_tps=1000*len(ids)/pp,
                                  decode_tps=(generated-1)/(ts[-1]-ts[0]),accepted=accepted,offered=offered,
                                  peak_rss_kib=peak[0],before=before,after=system(),tokens=tokens)
                    print(json.dumps(record),file=out,flush=True)
                    print(a.engine,len(ids),rep,generated,round(record["decode_tps"],2),flush=True)
        finally:
            stop.set()
            if p.poll() is None:
                if a.engine=="llama":
                    p.terminate()
                else:
                    print("QUIT",file=p.stdin,flush=True)
                try:
                    p.wait(timeout=30)
                except sp.TimeoutExpired:
                    p.kill()
                    p.wait()


if __name__=="__main__":
    main()
