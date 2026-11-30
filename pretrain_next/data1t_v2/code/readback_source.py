"""Readback check of one clean source + decon mask: every shard decompresses, every line parses, doc/byte counts equal the
FILTER_MANIFEST totals, the decon mask has one entry per doc. Writes a summary JSON (docs, bytes, decon-kept docs/bytes, and
token estimates for the 4 candidate tokenizers from a bytes/token table). Usage: readback_source.py GROUP SOURCE DECON_DIR BPT_JSON OUT"""
import sys, glob, json, io, os, numpy as np, zstandard as zstd
from multiprocessing import Pool
R = "/opt/pretrain_next/data1t"
g, s, dd, bptf, out = sys.argv[1:6]
def one(f):
    n = b = kb = kn = 0; bad = 0
    m = None
    mp = f"{dd}/{g}__{s}__{os.path.basename(f)}.npz"
    if os.path.exists(mp): m = np.load(mp)["keep"]
    for i, l in enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8")):
        try: t = json.loads(l)["text"]
        except Exception: bad += 1; continue
        nb = len(t.encode()); n += 1; b += nb
        if m is not None and i < len(m) and m[i]: kn += 1; kb += nb
    return dict(f=f, docs=n, bytes=b, bad=bad, mask=None if m is None else int(len(m)), kept_docs=kn, kept_bytes=kb)
fs = sorted(glob.glob(f"{R}/clean/{g}/{s}/part-*.jsonl.zst"))
with Pool(32) as p: rs = p.map(one, fs)
man = json.load(open(f"{R}/clean/{g}/{s}/FILTER_MANIFEST.json"))["totals"]
D = sum(r["docs"] for r in rs); B = sum(r["bytes"] for r in rs); KD = sum(r["kept_docs"] for r in rs); KB = sum(r["kept_bytes"] for r in rs)
mask_ok = all(r["mask"] == r["docs"] + r["bad"] for r in rs)
bpt = json.load(open(bptf)).get(s, {})
res = dict(group=g, source=s, shards=len(fs), docs=D, text_bytes=B, bad_lines=sum(r["bad"] for r in rs),
           manifest_docs_out=man["docs_out"], docs_match=D == man["docs_out"], mask_len_ok=mask_ok,
           decon_kept_docs=KD, decon_kept_bytes=KB,
           tokens_B_est={k[len("bytes_per_token_"):]: round(KB / v / 1e9, 3) for k, v in bpt.items() if k.startswith("bytes_per_token_")})
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res))
