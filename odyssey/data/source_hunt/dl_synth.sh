#!/bin/bash
# dl_synth.sh (FLAGSHIP pod, network only, nice 19 + ionice idle; 2026-12-06 04:50 Dubai, after
# prepare SYNTH for a possible mix change at step 14000). Downloads every 4th parquet of
# PleIAs/SYNTH (CC-BY-4.0, ~125 files, ~60 GB) to /opt/fd1t/raw/synth_pleias/ (raw only; filtering waits for the scores). Caches forced to /opt.
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/datasets \
  PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv TRITON_CACHE_DIR=/opt/cache/triton \
  HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_TELEMETRY=1
O=/opt/fd1t/raw/synth_pleias; mkdir -p $O
nice -n 19 ionice -c3 /opt/fd1t/venv/bin/python - <<'PY'
from huggingface_hub import list_repo_files, hf_hub_download
import os, time
fs = sorted(f for f in list_repo_files("PleIAs/SYNTH", repo_type="dataset") if f.endswith(".parquet"))[::4]
t0 = time.time()
for i, f in enumerate(fs):
    p = hf_hub_download("PleIAs/SYNTH", f, repo_type="dataset", local_dir="/opt/fd1t/raw/synth_pleias")
    if i % 10 == 0: print(i, len(fs), f, os.path.getsize(p), round(time.time() - t0), "s", flush=True)
print("SYNTH_DL_DONE", len(fs), round(time.time() - t0), "s", flush=True)
PY
