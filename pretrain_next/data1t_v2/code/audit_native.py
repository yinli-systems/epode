#!/usr/bin/env python3
"""audit_native.py SRC GROUP N OUT [--where 'meta.fasttext_score>=0.8'] - audit-first on NATIVE buckets (no e5): random docs from the
source's norm shards that satisfy the native predicate, then the same chain the pipeline applies - filter_docs v1.2-fast (filter_one),
13-gram decon (master_index13, strict benchmarks / >=20 grams for held-out LM docs), fix_text + rules_v2 - and N survivors for reading.
Prints the survival rates of each step (pass rate of the bucket through the pipeline)."""
import sys, os, glob, json, io, random, collections
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, f"{H}/pipeline"); sys.path.insert(0, f"{H}/pipeline/lib")
import numpy as np, zstandard as zstd
import filter_docs as F, decontam as D
from rules_v2 import rule_reason, fix_text
R = "/opt/fd1t"; s, g, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
where = sys.argv[sys.argv.index("--where") + 1] if "--where" in sys.argv else ""
e5top = float(sys.argv[sys.argv.index("--e5top") + 1]) if "--e5top" in sys.argv else 0.0   # keep only docs in the top X of the source's e5 (qs_norm)


def pred(r):
    if not where: return True
    k, op_v = where.split(">=") if ">=" in where else (where, None)
    v = r
    for part in k.strip().split("."): v = (v or {}).get(part) if isinstance(v, dict) else None
    try: return float(v) >= float(op_v)
    except Exception: return False


z = np.load(f"{R}/decon/master_index13.npz"); D.S.grams, D.S.bench, D.S.names = z["grams"], z["bench"], z["names"]
F.LID.load(); rng = random.Random(int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 11); fs = sorted(glob.glob(f"{R}/norm/{g}/{s}/part-*.jsonl.zst")); rng.shuffle(fs)
E5 = {}
if e5top:
    qf = {os.path.basename(f)[:-8].split("__", 2)[2]: f for f in glob.glob(f"{R}/qs_norm/{g}__{s}__*.eqs.npy")}
    fs = [f for f in fs if os.path.basename(f) in qf]
    allq = np.concatenate([np.load(qf[os.path.basename(f)]).astype(np.float32) for f in fs[:200]]); E5TH = float(np.quantile(allq, 1 - e5top))
    E5 = {os.path.basename(f): np.load(qf[os.path.basename(f)]).astype(np.float32) for f in fs[:60]}
st = collections.Counter(); keep = []; seen = set(); cache = {}
for f in fs[:60]:
    lines = list(enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8").readlines())); rng.shuffle(lines)
    qv = E5.get(os.path.basename(f))
    for li, l in lines[:400 if not e5top else 4000]:
        r = json.loads(l); st["read"] += 1
        if not pred(r): continue
        if e5top and (qv is None or li >= len(qv) or qv[li] < E5TH): continue
        st["bucket"] += 1; r["group"] = g
        reason, detail, text, qf = F.filter_one(dict(r), F.pick_mode(r, "auto", s), seen)
        if reason: st["filter_" + reason] += 1; continue
        st["after_filter"] += 1
        gr, w = D.grams(text, cache)
        if len(gr):
            pos = np.searchsorted(D.S.grams, gr); pos[pos >= len(D.S.grams)] = 0; m = D.S.grams[pos] == gr
            if m.any():
                bn = D.S.names[D.S.bench[pos[m]]]; strict = sum(1 for x in bn if not str(x).startswith(("vs_lm_", "vs_probes_eot_doc")))
                if strict >= 1 or (int(m.sum()) - strict) >= D.LM_MIN_HITS: st["decon"] += 1; continue
        t = fix_text(text, s)
        if rule_reason(t, g, s, dict(lang=r.get("lang"), path=(r.get("meta") if isinstance(r.get("meta"), dict) else {}).get("path"))): st["rules"] += 1; continue
        st["survive"] += 1; keep.append((r["id"], t))
    if len(keep) >= 3 * n: break
pick = rng.sample(keep, min(n, len(keep)))
with open(out, "w") as fo:
    for i, t in pick: fo.write(json.dumps(dict(id=i, src=s, n_chars=len(t), head=t if len(t) <= 1900 else t[:1500], tail=t[-400:] if len(t) > 1900 else ""), ensure_ascii=False) + "\n")
print(json.dumps(dict(src=s, where=where, e5top=e5top, **st, survive_rate_of_bucket=round(st["survive"] / max(1, st["bucket"]), 3), bucket_rate=round(st["bucket"] / max(1, st["read"]), 3))))
