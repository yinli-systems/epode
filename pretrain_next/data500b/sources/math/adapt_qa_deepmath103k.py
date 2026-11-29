"""zwhe99/DeepMath-103K -> norm/math/qa_deepmath103k. text = problem + final answer only (R1 traces ~9k chars each stay in meta). Run: <file-index 0..9>"""
import os, sys
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, HfApi
from normlib import ShardWriter
REPO = "zwhe99/DeepMath-103K"; OUT = "/opt/pretrain_next/data500b/norm/math/qa_deepmath103k"
RAW = "/opt/pretrain_next/data500b/raw/math/qa_deepmath103k"
SEL = "all rows with non-empty question and final_answer (dataset is pre-decontaminated by its authors); text = question + final answer; 3 R1 solutions in meta"
rev = HfApi().dataset_info(REPO).sha
files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))
i = int(sys.argv[1]); f = files[i]; tag = f"train{i:02d}"
if ShardWriter.is_done(OUT, tag): sys.exit(0)
p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW)
w = ShardWriter(OUT, "deepmath103k", "math", "mit", REPO, "default", rev, SEL, tag)
n_in = 0
for b in pq.ParquetFile(p).iter_batches(batch_size=1000):
    for r in b.to_pylist():
        n_in += 1
        q, a = (r["question"] or "").strip(), (r["final_answer"] or "").strip()
        if not q or not a: w.reject(); continue
        sols = [r.get(k) or "" for k in ("r1_solution_1", "r1_solution_2", "r1_solution_3")]
        meta = dict(origin="deepmath103k", domain="math", problem=q, answer=a, difficulty=r["difficulty"], topic=r["topic"],
                    solutions_r1=sols, solution_chars=min(len(s) for s in sols if s) if any(sols) else 0, synthetic=True, kind="qa")
        w.add(f"Problem:\n{q}\n\nFinal answer: {a}", "en", orig_id=f"{i}-{n_in}", meta=meta)
st = w.close(); os.remove(p); print(tag, "in", n_in, st, flush=True)
