"""check_access.py: HF login usable? and access to gated repos (downloads one small file each). Never prints the token."""
from huggingface_hub import HfApi, hf_hub_download
a = HfApi(); print("whoami ok:", bool(a.whoami().get("name")), flush=True)
for repo in ["nvidia/Nemotron-CC-v2", "nvidia/Nemotron-CC-Math-v1", "BAAI/CCI4.0-M2-Base-v1", "BAAI/CCI3-HQ"]:
    try:
        fs = [x.path for x in a.list_repo_tree(repo, repo_type="dataset", recursive=False) if hasattr(x, "size")]
        small = [x for x in fs if x.endswith((".md", ".json"))][:1] or fs[:1]
        hf_hub_download(repo, small[0], repo_type="dataset", local_dir="/opt/fd1t/raw/_access"); print(repo, "ACCESS OK", small[0], flush=True)
    except Exception as e:
        print(repo, "FAIL", type(e).__name__, str(e)[:200], flush=True)
