#!/usr/bin/env python3
"""k_fetch_public.py OUT_DIR.
Small samples of the PUBLIC candidates (anonymous, nothing gated), read as whole parquet row groups over HTTP range requests:
  K1 FinePhrase table / faq / tutorial: 10 files spread over each config x 3 random row groups (~1,000 rows, ~7 MB each) -> ~13M tokens per
     config; text = rollout_results[0].text, kept with the source FineWeb-Edu score and finish reason
  K3 Nemotron-Pretraining-Specialized-v1.2 Fact-Seeking: random row groups from 4 files spread over the 72, until 700k records (~43M tokens)
Writes OUT_DIR/raw/<name>.jsonl and prints the bytes read."""
import ast, json, os, random, sys
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
O = sys.argv[1]; os.makedirs(f"{O}/raw", exist_ok=True); api = HfApi(); fs = HfFileSystem(); rnd = random.Random(20261204); READ = [0]


def rgs(repo, fn, k, cols):
    with fs.open(f"datasets/{repo}/{fn}", "rb", block_size=8 << 20) as fh:
        pf = pq.ParquetFile(fh); md = pf.metadata
        for g in rnd.sample(range(md.num_row_groups), min(k, md.num_row_groups)):
            READ[0] += md.row_group(g).total_byte_size
            yield pf.read_row_group(g, columns=cols).to_pylist()


files = api.list_repo_files("HuggingFaceFW/finephrase", repo_type="dataset")
for cfg in ("table", "faq", "tutorial"):
    fl = sorted(x for x in files if x.startswith(cfg + "/") and x.endswith(".parquet")); pick = [fl[int(i * len(fl) / 10)] for i in range(10)]
    n = 0
    with open(f"{O}/raw/fp_{cfg}.jsonl", "w") as f:
        for fn in pick:
            for t in rgs("HuggingFaceFW/finephrase", fn, 3, ["score", "rollout_results"]):
                for r in t:
                    rr = r["rollout_results"]; rr = ast.literal_eval(rr) if isinstance(rr, str) else rr; g = rr[0] if rr else {}
                    f.write(json.dumps(dict(text=g.get("text") or "", finish=g.get("finish_reason"), score=r.get("score")), ensure_ascii=False) + "\n"); n += 1
    print("FP", cfg, len(fl), "files;", n, "rows; read so far", round(READ[0] / 1e9, 2), "GB (uncompressed)", flush=True)
fl = sorted(x for x in api.list_repo_files("nvidia/Nemotron-Pretraining-Specialized-v1.2", repo_type="dataset")
            if x.startswith("Nemotron-Pretraining-Fact-Seeking/") and x.endswith(".parquet"))
n = 0
with open(f"{O}/raw/factseek.jsonl", "w") as f:
    for fn in [fl[i] for i in (3, 25, 47, 69)]:
        m = 0
        for t in rgs("nvidia/Nemotron-Pretraining-Specialized-v1.2", fn, 50, ["text"]):     # random row groups, one at a time
            for r in t: f.write(json.dumps(dict(text=r["text"]), ensure_ascii=False) + "\n")
            m += len(t)
            if m >= 175_000: break
        n += m; print("FS file", fn, m, "rows; read so far", round(READ[0] / 1e9, 2), "GB", flush=True)
print("FACTSEEK", len(fl), "files;", n, "rows; read", round(READ[0] / 1e9, 2), "GB (uncompressed)", flush=True)
