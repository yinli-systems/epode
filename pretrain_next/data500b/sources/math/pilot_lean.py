import json, collections, pyarrow.parquet as pq
P="/opt/pretrain_next/data500b/raw/math/pilot/"
d=json.load(open(P+"internlm__Lean-Workbook/lean_workbook.json"))
print(collections.Counter((x["split"], x["proof"] not in ("[]","",None)) for x in d))
ok=[x for x in d if x["proof"] not in ("[]","",None)]; print(len(ok)); x=ok[3]; print(x["natural_language_statement"][:300]); print(x["formal_statement"][:300]); print(str(x["proof"])[:600])
t=pq.read_table(P+"AI-MO__NuminaMath-LEAN/data/train-00000-of-00001.parquet").to_pylist()
print(collections.Counter(r["ground_truth_type"] for r in t)); print(collections.Counter(r["source"] for r in t).most_common(8)); print(collections.Counter(r["exam"] for r in t).most_common(8)); print(collections.Counter(r["author"] for r in t))
print("nonempty formal_proof",sum(1 for r in t if r["formal_proof"]), "nonempty gt", sum(1 for r in t if r["formal_ground_truth"]))
r=[r for r in t if r["formal_proof"]][2]; print(r["problem"][:200]); print(r["formal_proof"][:700])
