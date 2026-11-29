"""nvidia/OpenMathInstruct-2 -> norm/math/qa_openmathinstruct2 using the row selection from omi2_select.py. usage: <file-index 0..31>"""
import os, sys, json
import pyarrow.parquet as pq
from normlib import ShardWriter
i = int(sys.argv[1]); tag = f"train{i:02d}"
OUT = "/opt/pretrain_next/data500b/norm/math/qa_openmathinstruct2"; p = f"/opt/pretrain_next/data500b/raw/math/omi2/data/train-{i:05d}-of-00032.parquet"
SEL = ("<=4 shortest solutions per problem; solution <= 2500 chars; last \\boxed{} equals expected_answer (normalised string/float compare); synthetic (Mixtral-generated). "
       "problem_source math/gsm8k = train-set seeds, augmented_* = synthetic problems")
if ShardWriter.is_done(OUT, tag): sys.exit(0)
keep = set(json.load(open(f"/opt/pretrain_next/data500b/work/math/omi2_sel_{i}.json")))
w = ShardWriter(OUT, "openmathinstruct2", "math", "cc-by-4.0", "nvidia/OpenMathInstruct-2", "default", "469216e3f46f4dacf476b382e192485ea51a143e", SEL, tag)
rows = pq.read_table(p).to_pylist()
for r, x in enumerate(rows):
    if r not in keep: continue
    prob, sol = x["problem"].strip(), x["generated_solution"].strip()
    meta = dict(origin=x["problem_source"], domain="math", problem=prob, solution=sol, answer=x["expected_answer"], synthetic=True, solution_chars=len(sol), kind="qa")
    w.add(f"Problem:\n{prob}\n\nSolution:\n{sol}", "en", orig_id=f"{i}-{r}", meta=meta)
print(tag, w.close(), flush=True); os.remove(p)
