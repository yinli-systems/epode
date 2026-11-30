"""sample_cut2.py SRC GROUP TOP N OUT [--stage decon|clean] : audit sample for score-first sources. The cut "top X" is defined on the source's
ORIGINAL e5 distribution (qs_norm/*.eqs.npy over norm shards); docs come from decon/text (or clean) records that carry "e5", pass rules_v2,
and have e5 >= that threshold. Prints yield (kept bytes per processed shard, extrapolated to all norm shards of the source)."""
import sys, glob, json, io, os, random, numpy as np, zstandard as zstd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from rules_v2 import rule_reason, fix_text
R = "/opt/fd1t"; BPT = dict(en_web=4.6, en_ref=4.14, math=3.6, code=3.63, zh=3.95)
s, g, top, n, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
stage = "clean" if "--stage" in sys.argv and sys.argv[sys.argv.index("--stage") + 1] == "clean" else "decon"
qf = sorted(glob.glob(f"{R}/qs_norm/{g}__{s}__*.eqs.npy")); q_all = np.concatenate([np.load(f).astype(np.float32) for f in qf[:200]])
th = float(np.quantile(q_all, 1 - top))
fs = sorted(glob.glob(f"{R}/decon/text/{g}/{s}/part-*.jsonl.zst" if stage == "decon" else f"{R}/clean/{g}/{s}/part-*.jsonl.zst"))
fs = [f for f in fs if os.path.exists(f + (".cdone" if stage == "decon" else ".fdone"))]
rows = []; kb = 0; rd = 0; nd = 0
for f in fs:
    for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
        r = json.loads(l); nd += 1; e = r.get("e5")
        if e is None or e < th: continue
        t = fix_text(r["text"], s)
        if rule_reason(t, g, s, dict(lang=r.get("lang"), path=(r.get("meta") if isinstance(r.get("meta"), dict) else {}).get("path"))): rd += 1; continue
        kb += len(t.encode()); rows.append((e, r["id"], t))
pick = random.Random(7).sample(rows, min(n, len(rows)))
with open(out, "w") as fo:
    for e, i, t in pick:
        fo.write(json.dumps(dict(id=i, src=s, e5=round(e, 3), n_chars=len(t), head=t if len(t) <= 1900 else t[:1500], tail=t[-400:] if len(t) > 1900 else ""), ensure_ascii=False) + "\n")
nn = len(glob.glob(f"{R}/norm/{g}/{s}/part-*.jsonl.zst")) + len(glob.glob(f"{R}/qs_norm/{g}__{s}__*.eqs.npy"))
nsh = max(len(qf), len(fs))
print(json.dumps(dict(src=s, stage=stage, top=top, threshold=round(th, 3), shards_read=len(fs), shards_total_est=nsh, docs_read=nd, kept_docs=len(rows), rule_dropped=rd,
                      kept_GB_read=round(kb / 1e9, 2), est_unique_tok17_B_full=round(kb / max(1, len(fs)) * nsh / BPT.get(g, 4.2) / 1e9, 2))))
