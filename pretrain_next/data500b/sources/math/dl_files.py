"""download a list of repo files (retry) into raw/math/<dest>/ ; usage: dl_files.py repo dest file1 file2 ..."""
import sys, os, time
from huggingface_hub import hf_hub_download
repo, dest = sys.argv[1], sys.argv[2]
for f in sys.argv[3:]:
    for a in range(4):
        try:
            p = hf_hub_download(repo, f, repo_type="dataset", local_dir=f"/opt/pretrain_next/data500b/raw/math/{dest}")
            print("ok", p, os.path.getsize(p), flush=True); break
        except Exception as e:
            print("retry", f, a, type(e).__name__, str(e)[:100], flush=True); time.sleep(10)
