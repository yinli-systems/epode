# equivalence + speed of v1.3-fast switches vs baseline on sample shards. eq_fast.py SHARD:SOURCE ...
import sys, time, json, io
sys.path.insert(0, "/opt/fd1t/code/pipeline"); sys.path.insert(0, "/opt/fd1t/code/pipeline/lib")
import filter_docs as F, quality_next as Q
import zstandard as zstd
def run(recs, source, rep, lid):
    Q._FAST = rep; F.FAST_LID = lid; seen = set(); out = []; t = time.time()
    for r in recs:
        reason, detail, text, qf = F.filter_one(dict(r), F.pick_mode(r, "auto", source), seen); out.append(reason)
    return out, time.time() - t
for arg in sys.argv[1:]:
    path, source = arg.split(":")
    recs = [json.loads(l) for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(path, "rb")), encoding="utf-8")][:3000]
    run(recs[:5], source, False, False)
    b, tb = run(recs, source, False, False); r1, t1 = run(recs, source, True, False); r2, t2 = run(recs, source, True, True)
    d1 = sum(1 for x, y in zip(b, r1) if x != y); d2 = sum(1 for x, y in zip(b, r2) if x != y)
    kb = sum(1 for x in b if not x); k2 = sum(1 for x in r2 if not x)
    ex = [(x, y) for x, y in zip(b, r2) if x != y][:6]
    print(f"{source:24s} n={len(recs)} base {tb:.1f}s | fastrep {t1:.1f}s diff={d1} | +fastlid {t2:.1f}s diff={d2} kept {kb}->{k2} {ex}", flush=True)
