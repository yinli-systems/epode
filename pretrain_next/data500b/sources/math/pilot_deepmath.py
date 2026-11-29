import pyarrow.parquet as pq, collections, statistics
t = pq.read_table("raw/math/pilot/zwhe99__DeepMath-103K/data/train-00009-of-00010.parquet").to_pylist()
print(len(t), list(t[0].keys()))
for k in ("r1_solution_1","r1_solution_2","r1_solution_3","question"):
    L=[len(r[k] or "") for r in t]; print(k, "median", statistics.median(L), "p10", sorted(L)[len(L)//10], "p90", sorted(L)[9*len(L)//10])
print(collections.Counter(round(r["difficulty"]) for r in t))
print(collections.Counter(r["topic"].split("->")[0].strip() for r in t).most_common(8))
r=t[5]; print({k:(v[:1500] if isinstance(v,str) else v) for k,v in r.items()}); print("...END:", r["r1_solution_1"][-600:])
