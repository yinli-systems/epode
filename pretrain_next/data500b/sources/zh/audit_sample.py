"""audit_sample.py DIR N SEED [band_lo band_hi] -> reservoir sample of N docs from norm shards (optionally meta.score in [lo,hi)); prints head+tail for reading.
Env H,T = chars of head/tail shown (default 1500/400). Writes sample to DIR/../../audit/zh/<name>_sample_<seed>.jsonl"""
import sys, os, glob, random, json
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, "/opt/pretrain_next/data500b/sources/zh")
from normlib import read_shard
d, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
lo, hi = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (-1e9, 1e9)
H, T = int(os.environ.get("H", 1500)), int(os.environ.get("T", 400))
rng = random.Random(seed); files = sorted(glob.glob(d + "/*.jsonl.zst")); rng.shuffle(files)
res, k = [], 0
for fp in files[:int(os.environ.get("NFILES", 4))]:
    for r in read_shard(fp):
        sc = r.get("meta", {}).get("score", 0)
        if not (lo <= sc < hi) or r.get("meta", {}).get("zq", 1) < float(os.environ.get("ZQMIN", 0)): continue
        if os.environ.get("STRICT"):
            import zhq
            m_ = r.get("meta", {})
            if m_.get("qwen", 9) < float(os.environ.get("QWEN", 0)) or m_.get("deepseek", 9) < float(os.environ.get("DS", 0)) or zhq.reject_reason(zhq.feats(r["text"])): continue
        k += 1
        if len(res) < n: res.append(r)
        else:
            j = rng.randrange(k)
            if j < n: res[j] = r
os.makedirs("/opt/pretrain_next/data500b/audit/zh/" + os.path.basename(d.rstrip("/")), exist_ok=True)
with open(f"/opt/pretrain_next/data500b/audit/zh/{os.path.basename(d.rstrip('/'))}/sample_{seed}_{lo}_{hi}.jsonl", "w") as f:
    for r in res: f.write(json.dumps(r, ensure_ascii=False) + "\n")
for i, r in enumerate(res):
    t = r["text"]; m = r.get("meta", {})
    print(f"\n#### #{i} id={r['id'][:28]} score={m.get('score')} part={m.get('part', m.get('orig_source',''))} len={len(t)}")
    print(t if len(t) <= H + T else t[:H] + "\n[...]\n" + t[-T:])
