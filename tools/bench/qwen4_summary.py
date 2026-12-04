"""Summarize complete triples only. Keep per-run measurements outside the source tree."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import median
import sys


def used_mb(sample):
    value, unit = re.search(r"used =\s*([\d.]+)([KMG])", sample["swap"]).groups()
    return float(value)*{"K":1/1024, "M":1, "G":1024}[unit]


groups = defaultdict(list)
prompts = {}
for file in map(Path, sys.argv[1:]):
    for line in file.read_text().splitlines():
        r = json.loads(line)
        size = r["prompt"]
        if prompts.setdefault(size,r["input_sha"]) != r["input_sha"]:
            raise ValueError("different token histories")
        groups[r["model"],r["engine"],size,r["limit"]].append(r)
writer = csv.writer(sys.stdout,lineterminator="\n")
writer.writerow("model engine input output load_s ttft_s prefill_tps decode_tps total_s peak_rss_gib free_pct_min swap_start_mib swap_end_mib accepted offered tokens_per_step".split())
for key, rows in sorted(groups.items()):
    if sorted(r["rep"] for r in rows)!=[0,1,2] or any(r["generated"]!=key[-1] for r in rows):
        raise ValueError(f"incomplete comparison {key}")
    accepted=sum(r["accepted"] for r in rows)
    offered=sum(r["offered"] for r in rows)
    generated=sum(r["generated"] for r in rows)
    # A one-candidate window emits one extra verified token on acceptance.
    steps=generated-accepted
    free=min(int(re.search(r"(\d+)%",r["after"]["pressure"]).group(1)) for r in rows)
    writer.writerow([*key,*(round(median(r[k] for r in rows),3)
                           for k in ("load_s","ttft_s","prefill_tps","decode_tps","total_s")),
                     round(max(r["peak_rss_kib"] for r in rows)/2**20,2),free,
                     used_mb(rows[0]["before"]),used_mb(rows[-1]["after"]),accepted,offered,
                     round(generated/steps,3) if key[1]=="mtp" else ""])
