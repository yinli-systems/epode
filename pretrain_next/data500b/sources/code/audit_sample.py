"""Print N random docs from a norm source dir (first 1500 + last 400 chars) for human grading. usage: audit_sample.py DIR N SEED [START] [COUNT] [--dump out.json]
Samples are drawn by reservoir over all shards; a dump file is written so the same sample can be re-read in batches."""
import sys, os, glob, json, random
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
from normlib import read_shard
d, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); start = int(sys.argv[4]) if len(sys.argv) > 4 else 0; cnt = int(sys.argv[5]) if len(sys.argv) > 5 else n
dump = f"/opt/pretrain_next/data500b/audit/code/{os.path.basename(d.rstrip('/'))}_s{seed}.json"
if os.path.exists(dump): S = json.load(open(dump))
else:
    rnd = random.Random(seed); S = []; i = 0
    for f in sorted(glob.glob(d + "/*.jsonl.zst")):
        for r in read_shard(f):
            i += 1
            if len(S) < n: S.append(r)
            else:
                j = rnd.randrange(i)
                if j < n: S[j] = r
    os.makedirs(os.path.dirname(dump), exist_ok=True); json.dump(S, open(dump, "w"), ensure_ascii=False)
for k, r in enumerate(S[start:start + cnt], start):
    t = r["text"]; m = r.get("meta", {})
    print(f"##### [{k}] {r['id']} lang={r['lang']} len={len(t)} repo={m.get('repo')} path={m.get('path')} stars={m.get('stars')} edu={m.get('edu_score')}")
    print(t[:1500]); 
    if len(t) > 1500: print("  ...[tail]...\n" + t[-400:])
