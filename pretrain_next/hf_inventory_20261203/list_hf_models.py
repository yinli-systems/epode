#!/usr/bin/env python3
"""list_hf_models.py. Read-only: every model
repo of the two accounts (Epode user, epode-ai org) with private flag, last modified and total LFS size. Token read from the HF token
file on this pod (never printed)."""
import os
from huggingface_hub import HfApi
tok = None
for p in ("/opt/hf_home/token", "/opt/fd1t/hf_home/token", os.path.expanduser("~/.cache/huggingface/token")):
    if os.path.exists(p): tok = open(p).read().strip(); break
api = HfApi(token=tok)
print("WHOAMI", api.whoami().get("name"), "orgs", [o.get("name") for o in api.whoami().get("orgs", [])])
for author in ("Epode", "epode-ai"):
    for m in api.list_models(author=author, full=True):
        try:
            info = api.model_info(m.id, files_metadata=True); size = sum((s.size or 0) for s in info.siblings or [])
        except Exception as e:
            info, size = m, -1
        print(f"MODEL\t{m.id}\tprivate={getattr(info, 'private', '?')}\t{str(getattr(info, 'last_modified', ''))[:10]}\t{size/1e9:.2f} GB")
