"""Run targeted loopback checks against a native Qwen4 Poly binary and local GGUF."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "model", "tokenizer", "terminal", "out"):
        ap.add_argument("--"+name, required=True, type=Path)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--port", type=int, default=18975)
    ap.add_argument("--keep", action="store_true", help="serve until OUT/stop exists")
    ap.add_argument("--ple-io", choices=["auto","ram","mmap"], default="auto")
    a = ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root = a.out.resolve()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",a.port))
    args = ["--model",str(a.model.resolve(strict=True)),"--max-context","9216","--kv","fp16",
            "--lookup","0","--ple-io",a.ple_io,"--conversation-cache-mib","512",
            "--window","2" if a.mtp else "1","--qwen4-mtp" if a.mtp else "--no-draft"]
    cfg = dict(exe=str(a.exe.resolve(strict=True)),args=args,cwd=str(root),
               tokenizer=str(a.tokenizer.resolve(strict=True)),model_name="qwen4-poly",parallel=1,
               log=str(root/"engine.log"),lib_dirs=[],port=a.port,host="127.0.0.1",mtp=a.mtp,
               backend="cuda" if os.name=="nt" else "metal")
    path = root/"config.json"
    path.write_text(json.dumps(cfg,indent=2))
    url = f"http://127.0.0.1:{a.port}"
    def request(endpoint, prompt):
        data = dict(model=cfg["model_name"],messages=[dict(role="user",content=prompt)],
                    temperature=0,max_tokens=48,chat_template_kwargs={"enable_thinking":False})
        req = urllib.request.Request(url+endpoint,json.dumps(data).encode(),
                                     {"Content-Type":"application/json","anthropic-version":"2023-06-01"})
        with urllib.request.urlopen(req,timeout=900) as response:
            return json.load(response)
    with (root/"server.log").open("w") as log:
        p = subprocess.Popen([sys.executable,"-u",str(a.terminal.resolve()/"serve/server.py"),
                              "--engine","strata","--config",str(path),"--host","127.0.0.1",
                              "--port",str(a.port),"--offline"],cwd=a.terminal,stdout=log,stderr=subprocess.STDOUT,
                             start_new_session=os.name!="nt")
        try:
            deadline=time.monotonic()+900
            while p.poll() is None and time.monotonic()<deadline:
                if "ready: http" in (root/"server.log").read_text(errors="replace"):
                    break
                time.sleep(1)
            else:
                raise RuntimeError((root/"server.log").read_text(errors="replace")[-1500:])
            prompt="Explain how a B-tree works in 500 words, including insertion and deletion examples."
            first=request("/v1/chat/completions",prompt)
            other=request("/v1/messages","Name the capital of France in a single sentence.")
            again=request("/v1/chat/completions",prompt)
            (root/"responses.json").write_text(json.dumps([first,other,again],indent=2))
            text=first["choices"][0]["message"]["content"]
            if not text or "Paris" not in str(other["content"]) or again["choices"][0]["message"]["content"]!=text:
                raise RuntimeError("inspect responses.json for content or dialog mismatch")
            print(a.model.name,a.mtp,first["usage"],text[:90],flush=True)
            while a.keep and p.poll() is None and not (root/"stop").exists():
                time.sleep(2)
        finally:
            if p.poll() is None:
                if os.name=="nt":
                    subprocess.run(["taskkill","/PID",str(p.pid),"/T","/F"],check=True)
                else:
                    os.killpg(p.pid,signal.SIGTERM)
                p.wait(timeout=60)


if __name__=="__main__":
    main()
