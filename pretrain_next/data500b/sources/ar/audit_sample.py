"""audit_sample.py <norm dir> <n> <seed> <start> [head_chars] [min_q] [max_q] [per-shard prob]
Draws (and caches in /opt/pretrain_next/data500b/audit/ar/) a random sample of kept documents of a q band, then prints docs start..start+10 (head + tail) for reading-based grading."""
import sys, glob, random, os, json
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
from normlib import read_shard
d, n, seed, start = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
H = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
qmin = float(sys.argv[6]) if len(sys.argv) > 6 else -1
qmax = float(sys.argv[7]) if len(sys.argv) > 7 else 9
PR = float(sys.argv[8]) if len(sys.argv) > 8 else 0.002
os.makedirs("/opt/pretrain_next/data500b/audit/ar", exist_ok=True)
cache = f"/opt/pretrain_next/data500b/audit/ar/{os.path.basename(d)}_s{seed}_q{qmin}-{qmax}.jsonl"
if not os.path.exists(cache):
    files = sorted(glob.glob(d + "/part-*.jsonl.zst")); random.seed(seed); picks = []
    for fn in random.sample(files, min(len(files), 2)):
        for r in read_shard(fn):
            if random.random() < PR and qmin <= r.get("meta", {}).get("q", 1) < qmax: picks.append(r)
    random.shuffle(picks)
    with open(cache, "w") as f:
        for r in picks[:max(n, 60)]: f.write(json.dumps(r, ensure_ascii=False) + "\n")
picks = [json.loads(l) for l in open(cache)]
for k, r in enumerate(picks[start:start + 10]):
    x = r["text"]; m = r.get("meta", {})
    print(f"### {start+k} q={m.get('q')} len={len(x)} {str(r.get('url'))[:70]} {m.get('title','')}")
    print(x[:H] + ("\n   [...]\n" + x[-300:] if len(x) > H + 300 else x[H:])); print()
