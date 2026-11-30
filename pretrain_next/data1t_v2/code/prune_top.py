#!/usr/bin/env python3
"""prune_top.py --keep 0.4 [--sources a,b] : score-first pruning. For each norm shard with an e5 score (qs_norm/*.eqs.npy), keep docs whose
score >= the source's (1-keep) quantile (frozen from the first >=20 scored shards of that source; stored in qs_norm/THRESHOLDS.json) and write
norm_top/<g>/<s>/<shard> (record gets "e5"). Only these docs then go through filter_docs/decon/sig (docs below can never make the final cut,
whose per-source cuts are tighter: top 15-30%). Resumable; .pdone marker per shard."""
import argparse, glob, io, json, os, numpy as np, zstandard as zstd
R = "/opt/fd1t"
ap = argparse.ArgumentParser(); ap.add_argument("--keep", type=float, default=0.4); ap.add_argument("--sources", default=""); a = ap.parse_args()
want = set(a.sources.split(",")) if a.sources else None
TF = f"{R}/qs_norm/THRESHOLDS.json"; T = json.load(open(TF)) if os.path.exists(TF) else {}
by = {}
for f in sorted(glob.glob(f"{R}/qs_norm/*.eqs.npy")):
    g, s, sh = os.path.basename(f)[:-8].split("__", 2)
    if want and s not in want: continue
    by.setdefault((g, s), []).append((f, sh))
for (g, s), fl in by.items():
    if s not in T:
        if len(fl) < 20: continue
        q = np.concatenate([np.load(f).astype(np.float32) for f, _ in fl[:40]]); T[s] = float(np.quantile(q, 1 - a.keep))
        json.dump(T, open(TF, "w"), indent=1)
    th = T[s]
    for f, sh in fl:
        src = f"{R}/norm/{g}/{s}/{sh}"; dst = f"{R}/norm_top/{g}/{s}/{sh}"
        if os.path.exists(dst + ".pdone") or not os.path.exists(src): continue
        q = np.load(f).astype(np.float32); os.makedirs(os.path.dirname(dst), exist_ok=True); n = k = 0
        with open(dst + ".tmp", "wb") as fh:
            zw = zstd.ZstdCompressor(level=3, threads=2).stream_writer(fh)
            for i, l in enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(src, "rb")), encoding="utf-8")):
                n += 1
                if i < len(q) and q[i] >= th:
                    r = json.loads(l); r["e5"] = round(float(q[i]), 3); zw.write((json.dumps(r, ensure_ascii=False) + "\n").encode()); k += 1
            zw.close()
        os.replace(dst + ".tmp", dst); open(dst + ".pdone", "w").write(f"{k}/{n}\n")
        print(s, sh, k, n, flush=True)
