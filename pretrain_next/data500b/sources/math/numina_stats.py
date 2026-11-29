import glob, collections
from normlib import read_shard
c = collections.Counter(); ch = collections.Counter(); ans = collections.Counter()
for f in glob.glob("/opt/pretrain_next/data500b/norm/math/qa_numinamath15/part-*.zst"):
    for r in read_shard(f):
        m = r["meta"]; c[m["origin"]] += 1; ch[m["origin"]] += len(r["text"])
        ans[(m["origin"], "proof" if m["answer"] == "proof" else "nf" if m["answer"] == "notfound" else "ans")] += 1
for k, v in c.most_common(): print(k, v, "avg chars", ch[k] // v, {a[1]: n for a, n in ans.items() if a[0] == k})
print(sum(c.values()), sum(ch.values()))
