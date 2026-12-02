#!/usr/bin/env python3
"""upload_prelude_card.py: one commit to epode-ai/Prelude-1B-Base with the
updated README (new "Update (December 2026)" section) and assets/epode-1b-dense-efficiency.png. Token read from file, never printed.
The live README must still equal the version the update was built from (md5 4f4b425d...), otherwise abort."""
import hashlib, os, sys
os.environ["HF_HOME"] = "/opt/hf_home"
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
U = "/opt/tmp/prelude_card/upload"; R = "epode-ai/Prelude-1B-Base"
a = HfApi(token=open("/opt/hf_home/token_epode_ai").read().strip())
live = open(hf_hub_download(R, "README.md", token=a.token, force_download=True, local_dir="/opt/tmp/prelude_card/live"), "rb").read()
if hashlib.md5(live).hexdigest() != "4f4b425d733416a95f16988c02d11239": sys.exit("live README changed since the update was built - abort")
new = open(f"{U}/README.md").read()
assert "## Update (December 2026)" in new and new.count("## Quick start") == 1
ops = [CommitOperationAdd("README.md", f"{U}/README.md"), CommitOperationAdd("assets/epode-1b-dense-efficiency.png", f"{U}/epode-1b-dense-efficiency.png")]
c = a.create_commit(R, ops, commit_message="Add December 2026 update: Epode 1B dense successor run vs Prelude-1B",
                    commit_description="Same-harness comparison (lm-eval 0.4.13) of Prelude-1B, the Epode 1B dense successor and Qwen2.5-0.5B across English, Chinese, maths, code and bits-per-byte; efficiency chart added under assets/.")
print("COMMIT", c.oid, c.commit_url)
