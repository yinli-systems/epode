"""sample_read.py ROOT OUT N [src ...]: N random docs per source from ROOT/<group>/<src>/part-*.jsonl.zst (finished shards only)
-> OUT/<src>.jsonl rows {id, src, n_chars, head (1500 chars), tail (400 chars)} for human-style reading audits."""
import sys, glob, json, io, os, random
import zstandard as zstd
root, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); want = set(sys.argv[4:]); os.makedirs(out, exist_ok=True); rng = random.Random(1130)
for d in sorted(glob.glob(f"{root}/*/*")):
    s = os.path.basename(d)
    if want and s not in want: continue
    fs = [f for f in glob.glob(f"{d}/part-*.jsonl.zst") if os.path.exists(f + ".fdone") or os.path.exists(f + ".cdone") or os.path.exists(f + ".sdone") or os.path.exists(f + ".fin")]
    rng.shuffle(fs); res = []; seen = 0
    for f in fs[:8]:
        for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
            seen += 1
            if len(res) < n: res.append(l)
            elif rng.random() < n / seen: res[rng.randrange(n)] = l
            if seen > 20 * n: break
    with open(f"{out}/{s}.jsonl", "w") as fo:
        for l in res:
            r = json.loads(l); t = r["text"]
            qf = r.get("qf") or {}; md = r.get("meta") or {}
            fo.write(json.dumps(dict(id=r["id"], src=s, lang=r.get("lang"), qs=qf.get("qs"), int_score=md.get("int_score"), n_chars=len(t), head=t if len(t) <= 1900 else t[:1500], tail=t[-400:] if len(t) > 1900 else ""), ensure_ascii=False) + "\n")
    print(s, len(res), flush=True)
