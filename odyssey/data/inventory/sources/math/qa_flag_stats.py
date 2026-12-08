import glob, collections, sys
from normlib import read_shard
from qa_filters import qa_defect
c = collections.Counter(); tot = collections.Counter()
for f in glob.glob("/opt/pretrain_next/data500b/norm/math/qa_numinamath15/part-*.zst"):
    for i, r in enumerate(read_shard(f, limit=40000)):
        m = r["meta"]; o = m["origin"]; tot[o] += 1
        d = qa_defect(m["problem"], m["solution"], m["answer"], m["question_type"])
        if d: c[(o, d)] += 1
for o in tot: print(o, tot[o], {k[1]: v for k, v in c.items() if k[0] == o}, "flag%% %.1f" % (100 * sum(v for k, v in c.items() if k[0] == o) / tot[o]))
