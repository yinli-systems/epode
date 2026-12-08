#!/usr/bin/env python3
"""ledger.py ROOT [--max-shards 8] - running ledger of ACCEPTED unique tok17 per group (before global dedup; marked as such).
Accepted cuts come from code/accepted_cuts.json {source: {"group":..,"top":0.3,"audit":"<file>","ab":..,"d":..}} - only cuts that passed the
>=90% A+B / <=2% D reading gate. For each source: e5 threshold from scored shards (rule-passing docs), kept bytes measured on up to N scored
shards, extrapolated to all norm+clean+decon shards of the source (shard counts), tokens via measured tok17 bytes/token.
Writes manifests/LEDGER.json and prints a table (group target vs accepted)."""
import sys, os, glob, json, io, random, argparse, collections
import numpy as np, zstandard as zstd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from rules_v2 import rule_reason, fix_text
BPT = dict(en_web=4.6, en_ref=4.14, math=3.6, code=3.63, zh=3.95, chat=4.2)
TARGET_UNIQUE_B = dict(en_web=260, zh=170, code=120, math=80, en_ref=90, synth=15, chat=1.5)   # draft unique budgets (consumed 1T after epochs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--max-shards", type=int, default=8); a = ap.parse_args(); R = a.root
    cuts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "accepted_cuts.json")))
    out = dict(note="accepted = passed reading audit; tokens are BEFORE global cross-source dedup (expect 10-30% loss on web sources)", sources={}, groups={})
    for s, c in cuts.items():
        g = c["group"]; fs = sorted(glob.glob(f"{R}/qs_emb/{g}__{s}__*.eqs.npy")); random.Random(1).shuffle(fs); fs = fs[:a.max_shards]
        if not fs: continue
        qs, bs = [], []
        for f in fs:
            q = np.load(f).astype(np.float32); sh = os.path.basename(f).split("__", 2)[2][:-8]; p = f"{R}/decon/text/{g}/{s}/{sh}"
            if not os.path.exists(p): continue
            for i, l in enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8")):
                r = json.loads(l); t = fix_text(r["text"], s)
                if rule_reason(t, g, s, dict(lang=r.get("lang"), path=(r.get("meta") if isinstance(r.get("meta"), dict) else {}).get("path"))): continue
                qs.append(q[i]); bs.append(len(t.encode()))
        qs, bs = np.array(qs), np.array(bs); th = float(np.quantile(qs, 1 - c["top"])) if len(qs) else 0
        kept_per_shard = bs[qs >= th].sum() / max(1, len(fs))
        nshards = len({os.path.basename(x).replace(".fdone", "").replace(".cdone", "") for x in glob.glob(f"{R}/norm/{g}/{s}/part-*.jsonl.zst") + glob.glob(f"{R}/clean/{g}/{s}/part-*.fdone") + glob.glob(f"{R}/decon/text/{g}/{s}/part-*.cdone")})
        tokB = kept_per_shard * nshards / BPT.get(g, 4.2) / 1e9
        out["sources"][s] = dict(group=g, top=c["top"], e5_threshold=round(th, 3), sampled_shards=len(fs), total_shards=nshards, est_unique_tok17_B=round(tokB, 2), audit=c.get("audit"), ab=c.get("ab"), d=c.get("d"))
        out["groups"][g] = round(out["groups"].get(g, 0) + tokB, 2)
    os.makedirs(f"{R}/manifests", exist_ok=True); json.dump(out, open(f"{R}/manifests/LEDGER.json", "w"), indent=1)
    print("group\taccepted_B\ttarget_unique_B")
    for g, t in TARGET_UNIQUE_B.items(): print(f"{g}\t{out['groups'].get(g, 0)}\t{t}")
    for s, v in out["sources"].items(): print(s, v)


if __name__ == "__main__":
    main()
