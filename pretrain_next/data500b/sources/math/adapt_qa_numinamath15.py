"""AI-MO/NuminaMath-1.5 -> norm/math/qa_numinamath15 (structured problems; fields kept in meta). Run: adapt_qa_numinamath15.py <file-index 0..2>"""
import os, re, sys, json
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, HfApi
from normlib import ShardWriter
from qa_filters import qa_defect
REPO = "AI-MO/NuminaMath-1.5"; OUT = "/opt/pretrain_next/data500b/norm/math/qa_numinamath15"
RAW = "/opt/pretrain_next/data500b/raw/math/qa_numinamath15"
SEL = ("sources olympiads, aops_forum, cn_contest dropped entirely (audit); qa_filters.qa_defect (stripped-formula blank runs, incomplete statement, <60-char solution, image links, grading rubrics, physics problems, trailing next-problem heading) rejected; problem_is_valid=='Yes' and solution_is_valid=='Yes' and solution non-empty (>=20 chars) and problem non-empty; "
       "amc_aime rows mentioning 2024-2029 dropped (eval years); meta.origin=source; no other filter (answer/proof flags kept)")
rev = HfApi().dataset_info(REPO).sha
files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))
i = int(sys.argv[1]); f = files[i]; tag = f"train{i:02d}"
if ShardWriter.is_done(OUT, tag): sys.exit(0)
p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW)
w = ShardWriter(OUT, "numinamath15", "math", "apache-2.0", REPO, "default", rev, SEL, tag)
pf = pq.ParquetFile(p); n_in = 0
for b in pf.iter_batches(batch_size=5000):
    for r in b.to_pylist():
        n_in += 1
        prob, sol = (r["problem"] or "").strip(), (r["solution"] or "").strip()
        if r["problem_is_valid"] != "Yes" or r["solution_is_valid"] != "Yes" or len(sol) < 20 or not prob:
            w.reject(); continue
        if r["source"] in ("aops_forum", "cn_contest"): w.reject(); continue   # audit: aops_forum = LLM-rewritten solutions (1 of 3 checkable samples had a wrong answer list); cn_contest = answer-extraction merges problem number into answer, truncated solutions
        if r["source"] == "olympiads": w.reject(); continue   # audit: ~50% defective (stripped formulas, physics, rubric/criteria junk); olympiads_ref (hand re-parsed) is kept
        if qa_defect(prob, sol): w.reject(); continue
        if r["source"] == "amc_aime" and re.search(r"20(2[4-9])", prob):
            w.reject(); continue
        text = f"Problem:\n{prob}\n\nSolution:\n{sol}"
        meta = dict(origin=r["source"], domain="math", problem=prob, solution=sol, answer=r["answer"], problem_type=r["problem_type"],
                    question_type=r["question_type"], synthetic=bool(r["synthetic"]), solution_chars=len(sol), problem_chars=len(prob),
                    kind="qa")
        w.add(text, "en", orig_id=f"{i}-{n_in}", meta=meta)
st = w.close(); os.remove(p); print(tag, "in", n_in, st, flush=True)
