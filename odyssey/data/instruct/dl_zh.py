#!/usr/bin/env python3
"""dl_zh.py - Chinese instruction sets: Congliu/Chinese-DeepSeek-R1-Distill-data-110k (Apache-2.0),
OpenCSG/smoltalk-chinese (Apache-2.0), Mxode/Chinese-Reasoning-Distil-Data (CC BY-SA 4.0). Final answers only are used later."""
import os, json, collections
os.environ["HF_HOME"] = "/opt/hf_home"; os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
from huggingface_hub import snapshot_download
D = "/opt/fd1t/raw_instruct"
for r in ["Congliu/Chinese-DeepSeek-R1-Distill-data-110k", "OpenCSG/smoltalk-chinese", "Mxode/Chinese-Reasoning-Distil-Data"]:
    p = snapshot_download(r, repo_type="dataset", local_dir=f"{D}/{r.replace('/', '__')}", allow_patterns=["*.parquet", "*.jsonl", "*.json", "*.md"], max_workers=4)
    fs = [os.path.join(dp, f) for dp, _, fn in os.walk(p) for f in fn if f.endswith((".parquet", ".jsonl", ".json")) and not f.startswith(".")]
    print("==", r, len(fs), "files", sum(os.path.getsize(f) for f in fs) / 1e9, "GB")
    f = sorted(fs, key=os.path.getsize)[-1]
    if f.endswith(".parquet"):
        import pyarrow.parquet as pq
        t = pq.ParquetFile(f); row = next(t.iter_batches(batch_size=50)).to_pylist()
        print("   cols", t.schema_arrow.names, "rows", t.metadata.num_rows)
    else:
        with open(f) as fh:
            first = fh.readline()
            try: row = [json.loads(first)]
            except Exception: row = json.load(open(f))[:50]
        print("   keys", list(row[0].keys()))
    print("   sample", json.dumps({k: str(v)[:300] for k, v in row[0].items()}, ensure_ascii=False)[:1200])
    for col in ("repo_name", "source", "category", "type", "task", "domain"):
        if col in row[0]: print("  ", col, collections.Counter(str(x.get(col))[:30] for x in row).most_common(6))
