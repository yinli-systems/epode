"""AI-MO/NuminaMath-LEAN -> norm/math/lean_numina. Rows with a human `formal_ground_truth` of type `complete` (no sorry) or a model `formal_proof` (non-empty = Lean-verified
during RL by the authors); statement-only rows are not taken. meta.origin = NuminaMath source + exam so decontam can drop competition problems."""
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from normlib import ShardWriter
OUT = "/opt/pretrain_next/data500b/norm/math/lean_numina"
p = hf_hub_download("AI-MO/NuminaMath-LEAN", "data/train-00000-of-00001.parquet", repo_type="dataset", local_dir="/opt/pretrain_next/data500b/raw/math/lean_numina")
w = ShardWriter(OUT, "lean_numina", "math", "apache-2.0", "AI-MO/NuminaMath-LEAN", "default", "51fa67f1f647ae1ecd81eef9f19306aa8a7b3a94", "human complete ground truth (no sorry) (model-written formal_proof rows NOT taken: autoformalized statements may not match the problem; audit showed dubious statements)", "all")
for k, r in enumerate(pq.read_table(p).to_pylist()):
    code = None; kind = None
    if r["ground_truth_type"] == "complete" and r["formal_ground_truth"] and "sorry" not in r["formal_ground_truth"]: code, kind = r["formal_ground_truth"], "human"
    if not code or len(code) < 80: w.reject(); continue
    meta = dict(origin=f"{r['source']}|{r['exam']}", domain="math", kind="formal", proof_kind=kind, problem=r["problem"], answer=r["answer"], author=r["author"], problem_type=r["problem_type"],
                formal_statement=r["formal_statement"])
    w.add(code, "code:lean4", orig_id=r["uuid"], meta=meta)
print(w.close(), flush=True)
