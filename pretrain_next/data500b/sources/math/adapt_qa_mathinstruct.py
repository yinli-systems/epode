"""TIGER-Lab/MathInstruct -> norm/math/qa_mathinstruct. Only CoT sources whose provenance is a TRAIN split of GSM8K / MATH (college_math dropped: GPT-4 generated, 1 of 4 sampled answers wrong).
Dropped: PoT (programs), aqua_rat (noisy MCQ rationales), math50k_camel (unverified GPT-4 problems), TheoremQA (benchmark), numglue, number_comparison, mathqa."""
import json
from huggingface_hub import hf_hub_download
from normlib import ShardWriter
OUT = "/opt/pretrain_next/data500b/norm/math/qa_mathinstruct"
KEEP = {"data/CoT/MATH_train.json", "data/CoT/gsm_train.json", "data/CoT/gsm_rft.json"}
p = hf_hub_download("TIGER-Lab/MathInstruct", "MathInstruct.json", repo_type="dataset", local_dir="/opt/pretrain_next/data500b/raw/math/mathinstruct")
d = json.load(open(p))
w = ShardWriter(OUT, "mathinstruct", "math", "mit", "TIGER-Lab/MathInstruct", "default", "b4fdc323a7be1379c9c7c0b67b1de72dfee2111a", "sources in " + ",".join(sorted(KEEP)), "all")
for k, x in enumerate(d):
    if x["source"] not in KEEP: continue
    q, r = x["instruction"].strip(), x["output"].strip()
    if len(r) < 40 or not q: w.reject(); continue
    meta = dict(origin=x["source"], domain="math", problem=q, solution=r, synthetic=x["source"] != "data/CoT/gsm_train.json" and x["source"] != "data/CoT/MATH_train.json", solution_chars=len(r), kind="qa")
    w.add(f"Problem:\n{q}\n\nSolution:\n{r}", "en", orig_id=k, meta=meta)
print(w.close(), flush=True)
