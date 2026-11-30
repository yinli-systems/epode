"""curve_qs.py QS_DIR [BPT_JSON]: per source: docs, bytes, est tok17 tokens kept at qs >= t (t = 5.0 .. 8.5), from <g>__<s>__<shard>.qs.npy + .bytes.npy"""
import sys, glob, os, collections, numpy as np
BPT = dict(en_web=4.6, en_ref=4.14, math=3.6, code=3.63, zh=3.95, chat=4.2)
d = sys.argv[1]; agg = collections.defaultdict(lambda: [[], []])
for f in glob.glob(f"{d}/*.qs.npy"):
    g, s, _ = os.path.basename(f).split("__", 2); b = f[:-7] + ".bytes.npy"
    if not os.path.exists(b): continue
    agg[(g, s)][0].append(np.load(f).astype(np.float32)); agg[(g, s)][1].append(np.load(b))
ths = [5.0, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5]
print("group\tsource\tshards\tdocs\tGB\t" + "\t".join(f"B_tok@{t}" for t in ths) + "\t" + "\t".join(f"keep%@{t}" for t in ths))
for (g, s), (q, b) in sorted(agg.items()):
    q = np.concatenate(q); b = np.concatenate(b); tot = b.sum()
    row = [f"{(b[q >= t].sum() / BPT.get(g, 4.2) / 1e9):.3f}" for t in ths] + [f"{100 * b[q >= t].sum() / max(1, tot):.1f}" for t in ths]
    print(f"{g}\t{s}\t{len(agg[(g, s)][0])}\t{len(q)}\t{tot / 1e9:.2f}\t" + "\t".join(row))
