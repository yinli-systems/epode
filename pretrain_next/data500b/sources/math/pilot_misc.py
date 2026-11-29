import json, collections, random, pyarrow.parquet as pq
P="/opt/pretrain_next/data500b/raw/math/pilot/"
d=json.load(open(P+"TIGER-Lab__MathInstruct/MathInstruct.json")); print("MathInstruct",len(d),d[0].keys()); print(collections.Counter(x["source"] for x in d).most_common(20))
d=json.load(open(P+"meta-math__MetaMathQA/MetaMathQA-395K.json")); print("MetaMath",len(d),d[0].keys()); print(collections.Counter(x["type"] for x in d).most_common())
d=json.load(open(P+"internlm__Lean-Workbook/lean_workbook.json")); print("LeanWB",len(d),d[0].keys()); print(collections.Counter(x.get("status") for x in d).most_common()); print({k:str(v)[:300] for k,v in d[5].items()})
t=pq.read_table(P+"AI-MO__NuminaMath-LEAN/data/train-00000-of-00001.parquet"); print("NuminaLEAN",t.num_rows,t.column_names); r=t.slice(3,1).to_pylist()[0]; print({k:str(v)[:400] for k,v in r.items()})
t=pq.read_table(P+"nvidia__OpenMathInstruct-2/data/train-00000-of-00032.parquet"); print("OMI2",t.num_rows,t.column_names); rr=t.to_pylist(); print(collections.Counter(x["problem_source"] for x in rr)); print({k:str(v)[:500] for k,v in rr[7].items()})
