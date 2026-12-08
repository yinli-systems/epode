#!/usr/bin/env python3
"""decon_check.py SAMPLE_DIR OUT_JSON (experiment pod CPU; 2026-12-04 22:40 Dubai). Benchmark contamination of each candidate sample:
13-word-gram overlap with the 23 eval sets in /opt/exp/fmt/decon_raw (MMLU, MMLU-Pro, MMLU-Redux, ARC, GSM8K, MATH, HellaSwag, BBH,
AGIEval, RACE, OpenBookQA, SciQ, CSQA, PIQA, SIQA, WinoGrande, BoolQ, TruthfulQA, LogiQA, MathQA, MGSM ...; the same index as the format
data). Reports per source: share of docs with >= 1 hit, >= 3 hits, and which eval sets are hit; 3 examples."""
import collections, glob, json, os, re, sys
import pyarrow.parquet as pq
D = "/opt/exp/fmt/decon_raw"; src, out = sys.argv[1], sys.argv[2]
def words(t): return re.findall(r"[a-z0-9]+", t.lower())
def grams(t, n=13):
    w = words(t); return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
def strings(v):
    if isinstance(v, str): yield v
    elif isinstance(v, dict):
        for x in v.values(): yield from strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v: yield from strings(x)
G = {}
for p in sorted(glob.glob(f"{D}/**/*.parquet", recursive=True)):
    ev = os.path.relpath(p, D).split("/")[0]
    for row in pq.read_table(p).to_pylist():
        for s in strings(row):
            if len(s) > 40:
                for g in grams(s): G.setdefault(g, ev)
print("EVAL13", len(G), flush=True)
R = {}
for f in sorted(glob.glob(f"{src}/*.jsonl")):
    name = os.path.basename(f)[:-6]; n = h1 = h3 = 0; by = collections.Counter(); ex = []
    for l in open(f):
        r = json.loads(l); t = r.get("text") or ""; n += 1
        hits = [G[g] for g in grams(t) if g in G]
        if hits:
            h1 += 1; by.update(set(hits))
            if len(hits) >= 3:
                h3 += 1
                if len(ex) < 3: ex.append(dict(evals=sorted(set(hits)), text=t[:400]))
    R[name] = dict(n=n, hit1=round(h1 / max(1, n), 4), hit3=round(h3 / max(1, n), 4), by_eval=dict(by.most_common(6)), examples=ex)
    print("DECON", name, json.dumps({k: v for k, v in R[name].items() if k != "examples"}), flush=True)
json.dump(R, open(out, "w"), indent=1, ensure_ascii=False)
