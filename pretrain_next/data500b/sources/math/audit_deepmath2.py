import sys, glob, random
from normlib import read_shard
random.seed(int(sys.argv[1])); n = int(sys.argv[2]); out = []
for f in sorted(glob.glob("/opt/pretrain_next/data500b/norm/math/qa_deepmath103k/part-*.zst")):
    for r in read_shard(f, limit=3000):
        if random.random() < 0.01: out.append(r)
for r in random.sample(out, n):
    m = r["meta"]; print("-", m["difficulty"], "| Q:", m["problem"][:420].replace("\n", " "), "| ANS:", m["answer"][:60])
