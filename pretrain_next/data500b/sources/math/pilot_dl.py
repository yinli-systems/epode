import sys, os
from huggingface_hub import hf_hub_download
repo = sys.argv[1]
for f in sys.argv[2:]:
    p = hf_hub_download(repo, f, repo_type="dataset", local_dir="/opt/pretrain_next/data500b/raw/math/pilot/" + repo.replace("/", "__"))
    print(p, os.path.getsize(p))
