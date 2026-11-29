#!/bin/bash
# driver: processes all AutoMathText arxiv files with score band >= 0.50, 6 in parallel; resumable (done markers). Logs to logs/math/amt_arxiv_<tag>.log
export HF_HOME=/opt/hf_home HF_HUB_DOWNLOAD_TIMEOUT=60 PYTHONPATH=/opt/pretrain_next/data500b/worker_lib:/opt/pretrain_next/data500b/sources/math
cd /opt/pretrain_next/data500b
venv/bin/python - > work/math/amt_arxiv_files.txt <<PY
from huggingface_hub import HfApi
for f in sorted(HfApi().list_repo_files("math-ai/AutoMathText", repo_type="dataset")):
    p = f.split("/")
    if len(p) == 4 and p[1] == "arxiv" and float(p[2].split("-")[0]) >= 0.5: print(f)
PY
cat work/math/amt_arxiv_files.txt | xargs -P 6 -I{} bash -c 'taskset -c 64-255 venv/bin/python sources/math/adapt_amt_arxiv.py {} >> logs/math/amt_arxiv_$(echo {} | tr / _).log 2>&1'
echo ALL_DONE >> logs/math/amt_arxiv_driver.log
