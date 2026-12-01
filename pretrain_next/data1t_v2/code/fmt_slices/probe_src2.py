import json, pyarrow.parquet as pq, glob
for f in ["/opt/saga_math/hf_src/ape210k/original-splits/train-00000-of-00001-94f3143b81911768.parquet", "/opt/saga_math/hf_src/ape210k/data/train-00000-of-00001-b9f022a8492442e4.parquet",
          "/opt/saga_math/hf_src/numina15/data/train-00000-of-00003.parquet", "/opt/saga_math/hf_src/gsm8k/main/train-00000-of-00001.parquet", "/opt/saga_math/hf_src/hendrycks_math/algebra/train-00000-of-00001.parquet"]:
    t = pq.read_table(f); print("==", f.split("hf_src/")[1], t.num_rows, t.column_names)
    print(json.dumps(t.slice(3, 1).to_pylist()[0], ensure_ascii=False, default=str)[:900])
d = json.load(open("/opt/saga_math/hf_src/math23k/math23k-reborn.json"))
print(type(d), len(d)); x = d[0] if isinstance(d, list) else d; print(json.dumps(x, ensure_ascii=False)[:600] if isinstance(d, list) else list(d.keys())[:10])
import collections
t = pq.read_table("/opt/saga_math/hf_src/numina15/data/train-00000-of-00003.parquet", columns=["source", "question_type", "problem_is_valid", "solution_is_valid", "synthetic"]).to_pandas()
print(t.source.value_counts().head(20)); print(t.question_type.value_counts()); print(t.problem_is_valid.value_counts(), t.solution_is_valid.value_counts())
