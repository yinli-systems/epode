#!/usr/bin/env python3
"""sample_nvcc21.py OUT_DIR (FLAGSHIP pod, nice 19, network only; 2026-12-04 22:20 Dubai). Nemotron-CC v2.1 (gated; this account has
access, checked with the pod's HF token, which is never printed). One row group from each of 3 parquet files spread over each config,
400 random rows per file -> nvcc21_<config>.jsonl (text + small metadata fields)."""
import json, os, random, sys
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
O = sys.argv[1]; os.makedirs(O, exist_ok=True); api = HfApi(); fs = HfFileSystem(); rnd = random.Random(1204)
files = api.list_repo_files("nvidia/Nemotron-CC-v2.1", repo_type="dataset")
for cfg, short in (("High-Quality-Synthetic", "hqsynth"), ("High-Quality-DQA", "hqdqa"), ("High-Quality", "hq"), ("Medium-High-Quality-Synthetic", "mhqsynth")):
    fl = sorted(x for x in files if x.startswith(cfg + "/") and x.endswith(".parquet"))
    pick = [fl[i] for i in sorted({len(fl) // 6, len(fl) // 2, 5 * len(fl) // 6})]; rows = []
    for fn in pick:
        with fs.open(f"datasets/nvidia/Nemotron-CC-v2.1/{fn}", "rb", block_size=8 << 20) as fh:
            pf = pq.ParquetFile(fh); md = pf.metadata; g = rnd.randrange(md.num_row_groups)
            print("FILE", fn, "cols", pf.schema_arrow.names, "rg_bytes", md.row_group(g).total_byte_size, flush=True)
            t = pf.read_row_group(g).to_pylist()
        for r in rnd.sample(t, min(400, len(t))):
            small = {k: v for k, v in r.items() if k != "text" and (not isinstance(v, str) or len(v) < 200)}
            rows.append(dict(name=f"nvcc21_{short}", sub=cfg, text=r.get("text") or "", src=None, meta=small))
    with open(f"{O}/nvcc21_{short}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print("SAMPLED", short, len(rows), flush=True)
