#!/usr/bin/env python3
"""upload_quant.py (FLAGSHIP pod; 2026-12-03 13:20Z, -> upload the 4 quantised
releases, not Saga-7B-Math). Private repos in the Epode account (the epode-ai org's private storage is full, as for the 12-03 uploads):
  Epode/Saga-7B-Instruct-INT8, Epode/Saga-7B-Instruct-Q3mix, Epode/Canto-3.3B-Instruct-INT8, Epode/Canto-3.3B-Instruct-Q4mix
  <- /workspace/epode_quant_release_20261129/<name>/ (model card README.md, SHA256SUMS, weights, loader code, tokenizer).
Per model: copy to /opt/tmp staging (one reader on /workspace), check the folder's own SHA256SUMS, create the repo private (checked),
upload, then verify every remote file (size + LFS sha256) against the local copy; staging removed afterwards. Token read from file."""
import hashlib, os, shutil, subprocess, sys
from huggingface_hub import HfApi
api = HfApi(token=open("/opt/hf_home/token").read().strip())
SRC = "/workspace/epode_quant_release_20261129"; ST = "/opt/tmp/quant_up"
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""): h.update(b)
    return h.hexdigest()
for name in ("Saga-7B-Instruct-INT8", "Saga-7B-Instruct-Q3mix", "Canto-3.3B-Instruct-INT8", "Canto-3.3B-Instruct-Q4mix"):
    d = f"{ST}/{name}"; rid = f"Epode/{name}"; os.makedirs(ST, exist_ok=True)
    r = subprocess.run(["nice", "-n", "10", "ionice", "-c3", "rsync", "-r", "--no-perms", "--no-owner", "--no-group", f"{SRC}/{name}/", f"{d}/"])
    if r.returncode: print(name, "COPY_FAIL", r.returncode, flush=True); continue
    ok = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=d).returncode == 0
    print(name, "local SHA256SUMS", "OK" if ok else "FAIL", flush=True)
    if not ok: continue
    local = {f: (os.path.getsize(f"{d}/{f}"), sha256(f"{d}/{f}")) for f in os.listdir(d)}
    try:
        api.create_repo(rid, repo_type="model", private=True, exist_ok=True)
        assert api.model_info(rid).private, f"{rid} not private"
        api.upload_folder(repo_id=rid, folder_path=d, commit_message="Private upload (2026-12-03) of the quantised release, verified sha256")
    except Exception as e:
        print(rid, "UPLOAD_FAIL", str(e)[:220], flush=True); continue
    info = api.model_info(rid, files_metadata=True); remote = {s.rfilename: s for s in info.siblings}; bad = []
    for f, (sz, h) in local.items():
        s = remote.get(f)
        if s is None: bad.append((f, "missing")); continue
        lfs = s.lfs if isinstance(s.lfs, dict) else (vars(s.lfs) if s.lfs else None)
        if s.size != sz: bad.append((f, "size"))
        elif lfs and lfs.get("sha256") and lfs["sha256"] != h: bad.append((f, "sha256"))
    print(rid, "private", info.private, "VERIFY_OK" if not bad else f"VERIFY_FAIL {bad}", f"({len(local)} files, {sum(v[0] for v in local.values())/1e9:.2f} GB)", flush=True)
    shutil.rmtree(d)   # this run's staging copy only
print("UPLOAD_QUANT_DONE", flush=True)
