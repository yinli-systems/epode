#!/usr/bin/env python3
"""upload_coder_1b.py (data pod; 2026-12-03 00:15Z, to also putting Saga-Coder and the 1B dense model on HF, private, in the
Epode account like Saga-7B-Base / Saga-7B-Instruct; the epode-ai org's private storage is full). Before the data pod is shut down.
  Epode/Saga-7B-Coder        <- /opt/saga_coder/runs/coderl1_saga/hf (bf16 HF layout) + events.jsonl. The fp32 native final.pt (28 GB) stays on
                                /workspace/saga_backup_20261201 only (sizes checked 2026-12-03).
  Epode/Epode-1B-Dense-Base  <- the 1B dense final checkpoint (main1b_cont step 5050, same file as /workspace/newpod_backup_20261201/dense1b_final/
                                cont_step_0005050.pt), its config cfg_dense1b.json, tokenizer bpe65536_r1.json and the loader full_eval.py.
Each repo is created private (checked), and every uploaded file is verified against the local file (size + LFS sha256). Token read from file."""
import hashlib, os, shutil, tempfile
from huggingface_hub import HfApi
api = HfApi(token=open("/opt/hf_home/token_epode_ai").read().strip())
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""): h.update(b)
    return h.hexdigest()
CODER = "/opt/saga_coder/runs/coderl1_saga"; D1 = "/opt/pretrain_next/dense1b_20261202"
st = tempfile.mkdtemp(dir="/opt/tmp")
c = f"{st}/coder"; os.makedirs(c)
for f in os.listdir(f"{CODER}/hf"):
    if f != "__pycache__": os.link(f"{CODER}/hf/{f}", f"{c}/{f}")
shutil.copy(f"{CODER}/events.jsonl", f"{c}/events.jsonl")
open(f"{c}/README.md", "w").write("""# Saga-7B-Coder (coderl1) - private backup

Saga-7B-Instruct (mix07) followed by one round of code reinforcement learning (`coderl1_saga`, Saga-Coder track, Nov 2026).
Same architecture and tokenizer as Saga-7B-Instruct (6.93B total / 1.39B active MoE; `modeling_epode.py`, `trust_remote_code`).

- `model.safetensors`: bf16 weights in the Saga release layout.
- `events.jsonl`: the RL run's event log.
- The fp32 native training checkpoint `final.pt` (28 GB) is kept on the network volume (`saga_backup_20261201/opt/saga_coder/runs/coderl1_saga/`).
""")
o = f"{st}/d1b"; os.makedirs(o)
os.link(f"{D1}/runs/main1b_cont/step_0005050.pt", f"{o}/checkpoint_step5050.pt")
for src, dst in ((f"{D1}/cfg_dense1b.json", "cfg_dense1b.json"), ("/opt/fd1t/tok/bpe65536_r1.json", "tokenizer_bpe65536_r1.json"), (f"{D1}/full_eval.py", "full_eval.py")):
    if os.path.exists(src): shutil.copy(src, f"{o}/{dst}")
    else: print("missing (not uploaded):", src, flush=True)
open(f"{o}/README.md", "w").write("""# Epode 1B dense - private backup of the final checkpoint

The 1.12B-parameter dense successor of Prelude-1B (d_model 2048, 20 layers, GQA 16/4, gated attention, 65,536-token tokenizer shared with the
Epode MoE family), trained in December 2026 on the Epode pretraining pipeline (~14.3B tokens, warmup-stable-decay). Its benchmark comparison
with Prelude-1B is in the "Update (December 2026)" section of epode-ai/Prelude-1B-Base.

- `checkpoint_step5050.pt`: native training checkpoint, final step of the continuation run (`main1b_cont`, step 5050).
- `cfg_dense1b.json`: model/training config. `tokenizer_bpe65536_r1.json`: tokenizer.
- `full_eval.py`: the evaluation script that loads this checkpoint (`build_direct`).
""")
jobs = [("Epode/Saga-7B-Coder", c), ("Epode/Epode-1B-Dense-Base", o)]
for rid, d in jobs:
    local = {f: (os.path.getsize(f"{d}/{f}"), sha256(f"{d}/{f}")) for f in os.listdir(d)}
    try:
        api.create_repo(rid, repo_type="model", private=True, exist_ok=True)
        assert api.model_info(rid).private, f"{rid} not private"
        api.upload_folder(repo_id=rid, folder_path=d, commit_message="Private backup upload (2026-12-03), verified sha256")
    except Exception as e:
        print(rid, "UPLOAD_FAIL", str(e)[:220], flush=True); continue
    info = api.model_info(rid, files_metadata=True); remote = {s.rfilename: s for s in info.siblings}; bad = []
    for f, (sz, h) in local.items():
        s = remote.get(f)
        if s is None: bad.append((f, "missing")); continue
        lfs = s.lfs if isinstance(s.lfs, dict) else (vars(s.lfs) if s.lfs else None)
        if s.size != sz: bad.append((f, "size"))
        elif lfs and lfs.get("sha256") and lfs["sha256"] != h: bad.append((f, "sha256"))
    print(rid, "private", info.private, "VERIFY_OK" if not bad else f"VERIFY_FAIL {bad}", f"({len(local)} files, {round(sum(v[0] for v in local.values())/1e9, 2)} GB)", flush=True)
shutil.rmtree(st)   # hard links / copies of this run only
print("UPLOAD2_DONE")
