"""Stratified QA sample for correctness audit. usage: audit_qa.py <norm_dir> <seed> <spec e.g. orca_math:6,cn_k12:6> <psize> <ssize>"""
import sys, glob, random, collections
from normlib import read_shard
d, seed, spec, ps, ss = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
want = {k: int(v) for k, v in (x.split(":") for x in spec.split(","))}
random.seed(seed); got = collections.defaultdict(list)
files = sorted(glob.glob(d + "/part-*.zst")); random.shuffle(files)
for f in files:
    for i, r in enumerate(read_shard(f, limit=int(__import__('os').environ.get('LIM','3000')))):
        o = r["meta"].get("origin")
        if o in want and random.random() < float(__import__('os').environ.get('PR','0.05')): got[o].append(r)
for o, n in want.items():
    for r in random.sample(got[o], min(n, len(got[o]))):
        m = r["meta"]
        print("\n=====", r["id"], o, "answer:", repr(m.get("answer"))[:80], "| type", m.get("question_type"), "sol_chars", m.get("solution_chars"))
        print("PROBLEM:", m["problem"][:ps]); s = m.get("solution") or ""
        print("SOLUTION:", s if len(s) <= ss else s[:ss // 2] + " [...] " + s[-ss // 2:])
