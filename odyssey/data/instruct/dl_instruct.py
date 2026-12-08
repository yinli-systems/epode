#!/usr/bin/env python3
"""dl_instruct.py - download the selected instruction datasets into /opt/fd1t/raw_instruct.
Selection (licence-clean, no long chains of thought kept, no Llama-licensed outputs, no OpenAI-generated sets):
  nvidia/Nemotron-Post-Training-Dataset-v1 (CC BY 4.0; Qwen3-235B / DeepSeek-R1-0528): chat all 8 files; math 40, code 40, stem 50 files
  nvidia/OpenCodeInstruct (CC BY 4.0; Qwen2.5-Coder; unit-tested): 20 of 50 files
  bigcode/self-oss-instruct-sc2-exec-filter-50k (ODC-BY; StarCoder2 self-instruct, execution-filtered)
  OpenCoder-LLM/opc-sft-stage2 (MIT): educational_instruct, package_instruct, mceval_instruct (not evol_instruct: GPT-generated)
  OpenAssistant/oasst2 (Apache-2.0, human), CohereLabs/aya_dataset default (Apache-2.0, human), databricks/databricks-dolly-15k (CC BY-SA 3.0, human)"""
import os, re, random
os.environ["HF_HOME"] = "/opt/hf_home"; os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
from huggingface_hub import HfApi, hf_hub_download
from concurrent.futures import ThreadPoolExecutor
a = HfApi(); D = "/opt/fd1t/raw_instruct"; random.seed(20261202)
PLAN = [("nvidia/Nemotron-Post-Training-Dataset-v1", r"^data/chat-", 99), ("nvidia/Nemotron-Post-Training-Dataset-v1", r"^data/math-", 40),
        ("nvidia/Nemotron-Post-Training-Dataset-v1", r"^data/code-", 40), ("nvidia/Nemotron-Post-Training-Dataset-v1", r"^data/stem-", 50),
        ("nvidia/OpenCodeInstruct", r"^data/train-", 20), ("bigcode/self-oss-instruct-sc2-exec-filter-50k", r"\.parquet$", 99),
        ("OpenCoder-LLM/opc-sft-stage2", r"^(educational|package|mceval)_instruct/.*\.parquet$", 99), ("OpenAssistant/oasst2", r"^data/.*\.parquet$", 99),
        ("CohereLabs/aya_dataset", r"^data/.*\.parquet$", 99), ("databricks/databricks-dolly-15k", r"\.jsonl$", 99)]
jobs = []
for repo, pat, k in PLAN:
    fs = sorted(s.rfilename for s in a.dataset_info(repo).siblings if re.search(pat, s.rfilename))
    if len(fs) > k: fs = sorted(random.sample(fs, k))
    jobs += [(repo, f) for f in fs]; print(repo, pat, len(fs), "files", flush=True)
def get(j):
    repo, f = j
    for t in range(4):
        try: return hf_hub_download(repo, f, repo_type="dataset", local_dir=f"{D}/{repo.replace('/', '__')}")
        except Exception as e: err = e
    print("FAILED", repo, f, err, flush=True)
with ThreadPoolExecutor(4) as ex:
    for i, p in enumerate(ex.map(get, jobs)):
        if i % 20 == 0: print(i, "/", len(jobs), flush=True)
print("DL_DONE", len(jobs), flush=True)
