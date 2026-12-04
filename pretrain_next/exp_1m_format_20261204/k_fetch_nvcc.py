#!/usr/bin/env python3
"""k_fetch_nvcc.py OUT_DIR. K2 sample of Nemotron-CC v2.1 (gated;
this account has access; the pod's HF token is read by huggingface_hub from HF_HOME and never printed):
  Diverse-QA (High-Quality-DQA): one random row group of 2 files, keep 45,000 docs (~40M tokens)
  extract_knowledge (High-Quality-Synthetic, files are grouped by rephrase prompt): find a file whose rows are extract_knowledge, one row
  group, keep 45,000 docs (~20M tokens)
-> OUT_DIR/nvcc_dqa.jsonl, OUT_DIR/nvcc_extract.jsonl ({text})."""
import ast, json, os, random, sys
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
O = sys.argv[1]; os.makedirs(O, exist_ok=True); api = HfApi(); fs = HfFileSystem(); rnd = random.Random(20261204); R = "nvidia/Nemotron-CC-v2.1"
files = api.list_repo_files(R, repo_type="dataset")


def prompt_of(md):
    if isinstance(md, str):
        try: md = ast.literal_eval(md)
        except Exception: return None
    return (md or {}).get("rephrase_prompt")


def take(fn, keep, want=None):
    with fs.open(f"datasets/{R}/{fn}", "rb", block_size=8 << 20) as fh:
        pf = pq.ParquetFile(fh); g = rnd.randrange(pf.metadata.num_row_groups)
        if want:                                                         # the small metadata column first: is this file the wanted prompt?
            m = pf.read_row_group(g, columns=["metadata"]).column(0)[0].as_py()
            if prompt_of(m) != want: return None
        t = pf.read_row_group(g, columns=["text"]).to_pylist()
    rnd.shuffle(t); return [dict(text=r["text"]) for r in t[:keep]]


dqa = sorted(x for x in files if x.startswith("High-Quality-DQA/") and x.endswith(".parquet"))
rows = []
for fn in (dqa[len(dqa) // 4], dqa[3 * len(dqa) // 4]): rows += take(fn, 22500)
with open(f"{O}/nvcc_dqa.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("DQA", len(rows), flush=True)
syn = sorted(x for x in files if x.startswith("High-Quality-Synthetic/") and x.endswith(".parquet")); rows = None
for fn in [syn[i] for i in (43, 44, 42, 45, 14, 71, 10, 20, 30, 50, 60)]:        # part_000043 held extract_knowledge in the 22:20 sample
    rows = take(fn, 45000, want="extract_knowledge")
    if rows: print("EXTRACT from", fn, flush=True); break
with open(f"{O}/nvcc_extract.jsonl", "w") as f:
    for r in rows or []: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("EXTRACT", len(rows or []), flush=True)
