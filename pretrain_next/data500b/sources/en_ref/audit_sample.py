"""audit_sample.py DIR N [SEED] [HEAD] [TAIL] -- print N random docs from norm shards in DIR (reservoir over first ~20k docs per shard) for reading."""
import os, sys, glob, random
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
from normlib import read_shard
d, n = sys.argv[1], int(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
head = int(sys.argv[4]) if len(sys.argv) > 4 else 1500; tail = int(sys.argv[5]) if len(sys.argv) > 5 else 400
random.seed(seed); files = sorted(glob.glob(d + "/part-*.jsonl.zst")); pool = []
per = max(1, 4000 // max(1, len(files)))
for f in files:
    docs = []
    EX = os.environ.get("EXCLUDE"); INC = os.environ.get("INCLUDE")
    for i, r in enumerate(read_shard(f, limit=30000)):
        if (EX and EX in r["id"]) or (INC and INC not in r["id"]): continue
        docs.append(r)
    pool += random.sample(docs, min(per, len(docs)))
tot = 0
for i, r in enumerate(random.sample(pool, min(n, len(pool)))):
    t = r["text"]
    print(f"\n=====[{i}] {r['id']} len={len(t)} meta={str(r.get('meta'))[:200]}\n{t[:head]}" + (f"\n ...[END]...\n{t[-tail:]}" if len(t) > head else ""))
