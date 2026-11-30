"""sample_cut.py ROOT SRC GROUP TOP_FRAC N OUT : docs of SRC that pass rules_v2 AND are in the top TOP_FRAC of the e5 score (qs_emb/*.eqs.npy,
quantile over all scored shards of the source, computed on rule-passing docs) -> N random docs for a reading audit + yield stats (docs, bytes, est tok17)."""
import sys, glob, json, io, os, random, numpy as np, zstandard as zstd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from rules_v2 import rule_reason, fix_text
BPT = dict(en_web=4.6, en_ref=4.14, math=3.6, code=3.63, zh=3.95)
R, s, g, top, n, out = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
fs = sorted(glob.glob(f"{R}/qs_emb/{g}__{s}__*.eqs.npy")); rows = []; allq = []; tot_b = 0; tot_d = 0; rule_drop = 0
for f in fs:
    q = np.load(f).astype(np.float32); shard = os.path.basename(f).split("__", 2)[2][:-8]
    for i, l in enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f"{R}/decon/text/{g}/{s}/{shard}", "rb")), encoding="utf-8")):
        r = json.loads(l); t = fix_text(r["text"], s); tot_d += 1; b = len(t.encode()); tot_b += b
        if rule_reason(t, g, s, dict(lang=r.get("lang"), path=(r.get("meta") if isinstance(r.get("meta"), dict) else {}).get("path"))): rule_drop += 1; continue
        allq.append((q[i], b)); rows.append((q[i], r["id"], t))
qs = np.array([x[0] for x in allq]); bs = np.array([x[1] for x in allq]); th = float(np.quantile(qs, 1 - top))
sel = [r for r in rows if r[0] >= th]; rng = random.Random(3); pick = rng.sample(sel, min(n, len(sel)))
with open(out, "w") as fo:
    for qq, i, t in pick:
        fo.write(json.dumps(dict(id=i, src=s, e5=round(float(qq), 3), n_chars=len(t), head=t if len(t) <= 1900 else t[:1500], tail=t[-400:] if len(t) > 1900 else ""), ensure_ascii=False) + "\n")
kb = bs[qs >= th].sum()
print(json.dumps(dict(src=s, shards=len(fs), docs=tot_d, rule_dropped=rule_drop, threshold=round(th, 3), top=top, kept_docs=int((qs >= th).sum()),
                      kept_bytes=int(kb), kept_share_bytes=round(kb / max(1, tot_b), 3), est_tok17_B_in_scored=round(kb / BPT.get(g, 4.2) / 1e9, 3))))
