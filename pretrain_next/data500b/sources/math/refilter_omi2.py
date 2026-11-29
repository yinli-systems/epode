"""Audit-driven refilter of my own norm/math/qa_openmathinstruct2: drop problem_source == augmented_math (3 of 7 sampled solutions wrong/nonsensical). usage: <tag>"""
import sys, glob
from normlib import ShardWriter, read_shard
tag = sys.argv[1]; SRC = "/opt/pretrain_next/data500b/norm/math/qa_openmathinstruct2"; OUT = SRC + "_v2"
if ShardWriter.is_done(OUT, tag): sys.exit(0)
SEL = ("<=4 shortest solutions per problem; solution <= 2500 chars; last \\boxed{} equals expected_answer; synthetic (Mixtral-generated). problem_source math/gsm8k = train-set seeds, augmented_gsm8k = synthetic; "
       "augmented_math DROPPED after audit (3 of 7 sampled wrong or ill-posed)")
w = ShardWriter(OUT, "openmathinstruct2", "math", "cc-by-4.0", "nvidia/OpenMathInstruct-2", "default", "469216e3f46f4dacf476b382e192485ea51a143e", SEL, tag)
n = 0
for f in sorted(glob.glob(f"{SRC}/part-{tag}-*.jsonl.zst")):
    for r in read_shard(f):
        n += 1
        if r["meta"]["origin"] == "augmented_math": w.reject(); continue
        w.add(r["text"], r["lang"], orig_id=r["id"].split(":", 1)[1], url=r.get("url"), meta=r["meta"])
print(tag, "in", n, w.close(), flush=True)
