import pyarrow.parquet as pq, collections, random, json
t = pq.read_table("raw/math/pilot/AI-MO__NuminaMath-1.5/data/train-00002-of-00003.parquet").to_pylist()
print(len(t), list(t[0].keys()))
for k in ("source","problem_type","question_type","problem_is_valid","solution_is_valid","synthetic"):
    print(k, collections.Counter(str(r.get(k)) for r in t).most_common(14))
print("answer", collections.Counter(r["answer"] if len(str(r["answer"]))<12 else "long" for r in t).most_common(8))
import statistics
print("sol chars median", statistics.median(len(r["solution"] or "") for r in t), "empty sol", sum(1 for r in t if not (r["solution"] or "").strip()))
random.seed(1)
for r in random.sample(t, 6):
    print("-----", {k:(v if k not in("problem","solution") else v[:600]) for k,v in r.items()})
