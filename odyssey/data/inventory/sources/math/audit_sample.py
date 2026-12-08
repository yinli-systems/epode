"""Print random kept docs from a norm source for reading audits. usage: audit_sample.py <norm_dir> <n> <seed> <skip> [head] [tail] [maxdocs_scan]
Reservoir over the first shard files; <skip> = number of sampled docs to skip (to continue a batch series)."""
import sys, glob, random, os, json
from normlib import read_shard
d, n, seed, skip = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
head = int(sys.argv[5]) if len(sys.argv) > 5 else 1500; tail = int(sys.argv[6]) if len(sys.argv) > 6 else 400
files = sorted(glob.glob(d + "/part-*.jsonl.zst")); random.seed(seed)
# pick (file, index) uniformly by file then reservoir inside; simple: sample per-file proportionally using first K docs of each file
K = int(sys.argv[7]) if len(sys.argv) > 7 else 4000
pool = []
for f in files:
    docs = list(read_shard(f, limit=K)); pool += [(os.path.basename(f), x) for x in random.sample(docs, min(len(docs), max(1, 300)))]
random.shuffle(pool)
for fn, r in pool[skip:skip + n]:
    t = r["text"]; m = r.get("meta", {})
    short = {k: (v if not isinstance(v, (str, list)) or len(str(v)) < 60 else str(v)[:60] + "..") for k, v in m.items() if k not in ("problem", "solution", "solutions_r1")}
    print("\n#####", r["id"], len(t), r.get("url", ""), short)
    print(t[:head]); 
    if len(t) > head + tail: print("\n.....[END].....\n" + t[-tail:])
