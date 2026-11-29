import sys, glob, random
from normlib import read_shard
random.seed(int(sys.argv[1])); n = int(sys.argv[2]); out = []
for f in sorted(glob.glob("/opt/pretrain_next/data500b/norm/math/qa_deepmath103k/part-*.zst")):
    for r in read_shard(f, limit=2000):
        if random.random() < 0.01: out.append(r)
for r in random.sample(out, n):
    m = r["meta"]
    print("\n=====", r["id"], "diff", m["difficulty"], m["topic"], "answer:", repr(m["answer"]))
    print("Q:", m["problem"][:600])
    for k in (0, 1, 2):
        s = m["solutions_r1"][k]; print(f"  sol{k+1} ({len(s)} chars) END:", s[-170:].replace("\n", " "))
