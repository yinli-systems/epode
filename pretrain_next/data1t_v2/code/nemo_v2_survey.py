#!/usr/bin/env python3
"""nemo_v2_survey.py - read-only survey of nvidia/Nemotron-CC-v2 (gated; uses the pod's existing HF login, never prints it): top-level
subsets, file counts, total bytes, and a 1 KB read of one data file to prove data access."""
from collections import defaultdict
from huggingface_hub import HfApi, HfFileSystem
a = HfApi(); agg = defaultdict(lambda: [0, 0]); first = {}
for x in a.list_repo_tree("nvidia/Nemotron-CC-v2", repo_type="dataset", recursive=True):
    if not hasattr(x, "size") or x.size is None: continue
    top = x.path.split("/")[0] if "/" in x.path else "(root)"
    agg[top][0] += 1; agg[top][1] += x.size; first.setdefault(top, x.path)
for k, (n, b) in sorted(agg.items(), key=lambda t: -t[1][1]): print(f"{k:45s} files {n:6d}  {b / 1e9:9.1f} GB   e.g. {first[k]}")
print("TOTAL GB", round(sum(b for _, b in agg.values()) / 1e9, 1))
p = next(v for k, v in first.items() if v.endswith(".parquet"))
with HfFileSystem().open(f"datasets/nvidia/Nemotron-CC-v2/{p}", "rb") as f: head = f.read(1024)
print("DATA READ OK", p, len(head), "bytes, magic", head[:4])
