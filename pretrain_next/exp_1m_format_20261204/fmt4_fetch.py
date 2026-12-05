#!/usr/bin/env python3
"""fmt4_fetch.py. Sources for the
format data v4 that are not on disk yet (public, anonymous, row groups over HTTP range reads; nothing gated):
  Nemotron-Pretraining-Specialized-v1.2 Fact-Seeking (Wikipedia-derived questions, CC-BY-4.0): one random row group from each of 48 of the
    72 files (spread evenly) -> /opt/exp/fmt/raw/factseek_v4.jsonl ({text})
  SimpleQA test questions (decontamination only, never trained on) -> /opt/exp/fmt/decon_extra/simpleqa.parquet"""
import json, os, random
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
api = HfApi(); fs = HfFileSystem(); rnd = random.Random(20261205); R = "/opt/exp/fmt/raw"; X = "/opt/exp/fmt/decon_extra"; os.makedirs(X, exist_ok=True)
for repo, fn in (("basicv8vc/SimpleQA", None),):
    try:
        files = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith((".csv", ".parquet"))]
        p = hf_hub_download(repo, files[0], repo_type="dataset", local_dir=f"{X}/simpleqa_src")
        if p.endswith(".csv"):
            import pyarrow.csv as pc; pq.write_table(pc.read_csv(p), f"{X}/simpleqa.parquet")
        else:
            import shutil; shutil.copy(p, f"{X}/simpleqa.parquet")
        print("SIMPLEQA", files[0], pq.read_metadata(f"{X}/simpleqa.parquet").num_rows, flush=True)
    except Exception as e:
        print("SIMPLEQA_FAIL", repr(e)[:200], flush=True)
fl = sorted(x for x in api.list_repo_files("nvidia/Nemotron-Pretraining-Specialized-v1.2", repo_type="dataset")
            if x.startswith("Nemotron-Pretraining-Fact-Seeking/") and x.endswith(".parquet"))
pick = [fl[int(i * len(fl) / 48)] for i in range(48)]; n = 0; nbytes = 0
with open(f"{R}/factseek_v4.jsonl", "w") as f:
    for fn in pick:
        with fs.open(f"datasets/nvidia/Nemotron-Pretraining-Specialized-v1.2/{fn}", "rb", block_size=8 << 20) as fh:
            pf = pq.ParquetFile(fh); g = rnd.randrange(pf.metadata.num_row_groups); nbytes += pf.metadata.row_group(g).total_byte_size
            for r in pf.read_row_group(g, columns=["text"]).to_pylist(): f.write(json.dumps(dict(text=r["text"], file=fn.split("/")[-1]), ensure_ascii=False) + "\n"); n += 1
        print("FS", fn.split("/")[-1], n, "rows so far,", round(nbytes / 1e9, 2), "GB read", flush=True)
print("FMT4_FETCH_DONE", n, flush=True)
