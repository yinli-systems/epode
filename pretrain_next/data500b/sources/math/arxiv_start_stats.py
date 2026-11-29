import glob, collections, random, re
from normlib import read_shard
random.seed(1); c = collections.Counter(); n = 0; ex = []
fs = sorted(glob.glob("/opt/pretrain_next/data500b/norm/math/amt_arxiv/part-*.zst")); random.shuffle(fs)
for f in fs[:6]:
    for i, r in enumerate(read_shard(f, limit=3000)):
        t = r["text"].lstrip(); m = re.match(r"\\(\w+)", t); c[m.group(1) if m else "TEXT:" + t[:12]] += 1; n += 1
        if m and m.group(1) not in ("section", "begin", "subsection", "chapter", "maketitle") and len(ex) < 6: ex.append(t[:120].replace("\n", " "))
print(n, c.most_common(12)); print(ex)
