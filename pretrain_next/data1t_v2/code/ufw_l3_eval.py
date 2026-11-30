#!/usr/bin/env python3
"""ufw_l3_eval.py - decide a quality cut for Ultra-FineWeb-L3 multi_style ( 2026-11-30).
Downloads 2 random multi_style shards per language, scores up to MAXN docs each with the Ultra-FineWeb classifier (ufw_score.py,
P(pos); our own clf_r1 is on /workspace, which is hung), applies the cheap reject rules, prints score quantiles + rule hit rates and
writes 12 docs from each score band (top 10% / 40-60% / bottom 20%) to /opt/fd1t/audit_synth/ufwl3_<lang>_bands.jsonl."""
import json, os, random, re, sys
import numpy as np, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
sys.path.insert(0, "/opt/fd1t/code")
from ufw_score import score as ufw_score
from ufw_rules import reject_reason
R = "/opt/fd1t"; OUT = f"{R}/audit_synth"; TMP = f"{R}/raw/_ufwl3_eval"
SHARDS = json.loads(sys.argv[1])          # {"en": [path, path], "zh": [path, path]}
MAXN = 60000


for lang, paths in SHARDS.items():
    docs = []
    for p in paths:
        f = hf_hub_download("openbmb/Ultra-FineWeb-L3", p, repo_type="dataset", local_dir=TMP)
        for b in pq.ParquetFile(f).iter_batches(batch_size=5000, columns=["content"] if "content" in pq.ParquetFile(f).schema.names else None):
            for r in b.to_pylist():
                t = r.get("content") or r.get("text") or ""
                if t: docs.append(t)
            if len(docs) >= MAXN: break
        os.remove(f)
    docs = docs[:MAXN]
    s = np.array([ufw_score(t, lang) for t in docs]); rr = [reject_reason(t, lang) for t in docs]
    q = {f"p{k}": round(float(np.quantile(s, k / 100)), 3) for k in (5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95)}
    hits = {}
    for x in rr:
        if x: hits[x] = hits.get(x, 0) + 1
    print(lang, "n", len(docs), "score quantiles", q, flush=True)
    print(lang, "rule hits", {k: f"{v / len(docs):.2%}" for k, v in sorted(hits.items(), key=lambda z: -z[1])}, flush=True)
    ok = np.array([x is None for x in rr])
    for cut in (0.3, 0.4, 0.5, 0.6):
        th = np.quantile(s, 1 - cut); print(lang, f"keep top{int(cut * 100)}% (score>={th:.3f}) & rules: {((s >= th) & ok).mean():.2%} of docs", flush=True)
    o = np.argsort(-s); n = len(o); rnd = random.Random(0)
    bands = {"top10": o[: n // 10], "mid40_60": o[int(n * .4): int(n * .6)], "bottom20": o[int(n * .8):]}
    with open(f"{OUT}/ufwl3_{lang}_bands.jsonl", "w") as fo:
        for name, idx in bands.items():
            for i in rnd.sample(list(idx), 12):
                fo.write(json.dumps(dict(band=name, score=round(float(s[i]), 4), rule=rr[i], text=docs[i][:2500]), ensure_ascii=False) + "\n")
