"""list_repo_dirs.py REPO [PREFIX] : size per top-level (or PREFIX-level) directory of an HF dataset repo; downloads nothing."""
import sys, collections
from huggingface_hub import HfApi
repo = sys.argv[1]; pre = sys.argv[2] if len(sys.argv) > 2 else None; d = collections.Counter(); n = collections.Counter()
for x in HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True, path_in_repo=pre):
    if hasattr(x, "size") and x.size:
        k = "/".join(x.path.split("/")[: (pre.count("/") + 2 if pre else 1)]); d[k] += x.size; n[k] += 1
for k, v in sorted(d.items(), key=lambda t: -t[1])[:60]: print(f"{k}\t{v / 2**30:.1f} GB\t{n[k]} files")
