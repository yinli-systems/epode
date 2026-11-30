"""sample_qs.py ROOT(/opt/fd1t_e) SRC GROUP OUT N LO HI : N random docs with LO <= qs < HI from decon/text shards + qs sidecars (for threshold audits)."""
import sys, glob, json, io, os, random, numpy as np, zstandard as zstd
R, s, g, out, n, lo, hi = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
rng = random.Random(11); fs = sorted(glob.glob(f"{R}/qs/{g}__{s}__*.qs.npy")); rng.shuffle(fs); res = []; seen = 0
for f in fs[:10]:
    q = np.load(f).astype(np.float32); shard = os.path.basename(f).split("__", 2)[2][:-7]
    for i, l in enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f"{R}/decon/text/{g}/{s}/{shard}", "rb")), encoding="utf-8")):
        if not (lo <= q[i] < hi): continue
        seen += 1
        if len(res) < n: res.append((l, float(q[i])))
        elif rng.random() < n / seen: res[rng.randrange(n)] = (l, float(q[i]))
with open(out, "w") as fo:
    for l, qq in res:
        r = json.loads(l); t = r["text"]
        fo.write(json.dumps(dict(id=r["id"], src=s, qs=round(qq, 2), n_chars=len(t), head=t if len(t) <= 1900 else t[:1500], tail=t[-400:] if len(t) > 1900 else ""), ensure_ascii=False) + "\n")
print(out, len(res))
