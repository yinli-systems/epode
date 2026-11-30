"""hf_sizes2.py REPO [depth]: bytes and file count per top-level directory (uses the pod's HF login; token never printed)."""
import sys, collections
from huggingface_hub import HfApi
agg = collections.defaultdict(lambda: [0, 0]); d = int(sys.argv[2]) if len(sys.argv) > 2 else 1
for f in HfApi().list_repo_tree(sys.argv[1], repo_type="dataset", recursive=True):
    if not hasattr(f, "size"): continue
    k = "/".join(f.path.split("/")[:d]) if "/" in f.path else "."
    agg[k][0] += f.size; agg[k][1] += 1
for k, (b, n) in sorted(agg.items(), key=lambda x: -x[1][0]): print(f"{b/1e9:9.1f} GB {n:6d} {k}")
