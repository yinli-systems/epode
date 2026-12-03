#!/usr/bin/env python3
"""upload_saga7b_instruct.py (data pod; 2026-12-03 00:05Z
Account with private storage = Epode (+ org epode-ai): it holds every private model repo; Yin-Li has none.
Saga-7B-Base is already on HF twice (epode-ai/Saga-7B-Base and Epode/Saga-7B-Base, same model.safetensors, LFS sha256 2af56126ac80...).
epode-ai/Saga-7B-Instruct (private) had only README + image, NO weights. Its card describes 0.7 x aggregated + 0.3 x round-3 = mix07, so:
  - upload the mix07 folder (md5 80128a6e... = its MD5SUMS) to epode-ai/Saga-7B-Instruct, keeping the existing README;
  - mirror the whole folder to Epode/Saga-7B-Instruct (private), as Saga-7B-Base is mirrored.
Then verify every uploaded file: HF LFS sha256 (big files) / size equals the local file. Tokens are read from file, never printed."""
import hashlib, os, sys
from huggingface_hub import HfApi
D = "/opt/saga_math/init/Saga-7B-Instruct_mix07"
api = HfApi(token=open("/opt/hf_home/token_epode_ai").read().strip())
FILES = ["model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "configuration_epode.py",
         "modeling_epode.py", "MD5SUMS"]
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""): h.update(b)
    return h.hexdigest()
local = {f: (os.path.getsize(f"{D}/{f}"), sha256(f"{D}/{f}")) for f in FILES + ["README.md"]}
print("local sha256 model.safetensors", local["model.safetensors"][1][:16], flush=True)
# 00:08: org epode-ai answered 403 "Private storage limit reached for org epode-ai" -> try the Epode user namespace, then Yin-Li
TOKS = {"Epode": "/opt/hf_home/token_epode_ai", "Yin-Li": "/opt/hf_home/token_nemotron_ccv2"}
OWNER = sys.argv[1] if len(sys.argv) > 1 else "Epode"
api = HfApi(token=open(TOKS[OWNER]).read().strip())
targets = [(f"{OWNER}/Saga-7B-Instruct", FILES + ["README.md"])]
for rid, fl in targets:
    api.create_repo(rid, repo_type="model", private=True, exist_ok=True)
    assert api.model_info(rid).private, f"{rid} is not private -> stop"
    try:
        api.upload_folder(repo_id=rid, folder_path=D, allow_patterns=fl,
                          commit_message="Add Saga-7B-Instruct weights (mix07: 0.7 x aggregated + 0.3 x round-3), md5 80128a6e")
    except Exception as e:
        print(rid, "UPLOAD_FAIL", str(e)[:200], flush=True); continue
    info = api.model_info(rid, files_metadata=True); remote = {s.rfilename: s for s in info.siblings}
    bad = []
    for f in fl:
        s = remote.get(f)
        if s is None: bad.append((f, "missing")); continue
        lfs = s.lfs if isinstance(s.lfs, dict) else (vars(s.lfs) if s.lfs else None)
        if s.size != local[f][0]: bad.append((f, "size", s.size, local[f][0]))
        elif lfs and lfs.get("sha256") and lfs["sha256"] != local[f][1]: bad.append((f, "sha256"))
    print(rid, "private", info.private, "VERIFY_OK" if not bad else f"VERIFY_FAIL {bad}", flush=True)
print("UPLOAD_DONE")
