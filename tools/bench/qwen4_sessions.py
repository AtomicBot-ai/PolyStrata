"""Exercise Qwen4's native cache restore and the final two positions of a context."""
import subprocess
import sys
from pathlib import Path


def request(ids, limit):
    print("GEN", limit, "temperature=0", ",".join(map(str,ids)), file=p.stdin,flush=True)
    output=[]
    for line in p.stdout:
        if line.startswith("T "):
            output.append(int(line.split()[1]))
        elif line.startswith("DONE "):
            print(line.strip(),flush=True)
            fields=line.split()
            assert len(output)==int(fields[1]) and fields[5]!="nonfinite"
            return output,int(fields[8])
        elif line.startswith("ERR"):
            raise RuntimeError(line)
    raise RuntimeError("engine stopped")


exe,model,fixture=sys.argv[1:]
ids=list(map(int,Path(fixture).read_text().split()))
assert len(ids)==8192
p=subprocess.Popen([exe,"--model",model,"--serve","--qwen4-mtp","--window","2","--lookup","0",
                    "--max-context","8224","--kv","fp16","--ple-io","mmap",
                    "--conversation-cache-mib","768","--conversation-cache-min-tokens","1",
                    "--conversation-cache-min-free-mib","256"],
                   text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
try:
    assert any(line.startswith("READY ") for line in p.stdout)
    first,_=request(ids,16)
    assert len(first)==16
    request([42,43,44],4)
    # Continue the parked dialog with a new token after the last emitted one.
    second,reused=request(ids+first+[198],15)
    # Poly can replay the final prompt token to recover its logits.
    assert reused>=len(ids)-1 and len(second)==15, (reused,second)
    print("restored",reused,"tokens; continuation",second)
finally:
    if p.poll() is None:
        print("QUIT",file=p.stdin,flush=True)
        p.wait(timeout=60)
