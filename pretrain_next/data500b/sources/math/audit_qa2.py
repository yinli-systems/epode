"""Fast per-origin sampler over shard prefix; usage: audit_qa2.py <norm_dir> <seed> <spec origin:n,..> <psize> <ssize> <limit>"""
import sys, glob, random, collections
from normlib import read_shard
d, seed, spec, ps, ss, lim = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
want = {k: int(v) for k, v in (x.split(":") for x in spec.split(","))}
random.seed(seed); got = collections.defaultdict(list)
for f in sorted(glob.glob(d + "/part-*.zst")):
    for i, r in enumerate(read_shard(f, limit=lim)):
        o = r["meta"].get("origin")
        if o in want and random.random() < 0.01: got[o].append(r)
for o, n in want.items():
    for r in random.sample(got[o], min(n, len(got[o]))):
        m = r["meta"]; s = m.get("solution") or ""
        print("\n=====", r["id"], o, "ans:", repr(m.get("answer"))[:70], "|", m.get("question_type"))
        print("P:", m["problem"][:ps].replace("\n", " ")); print("S:", (s if len(s) <= ss else s[:ss // 2] + " [...] " + s[-ss // 2:]).replace("\n", " "))
