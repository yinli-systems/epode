"""fmt_env.py - import first in every fmt_slices script.
The new pod's shell exports HF_HOME=/workspace/... (geesefs network mount; reading it hung two processes on 2026-12-01).
Every cache / temp path is forced to /opt unconditionally."""
import os

SCRATCH = "/opt/fd1t/synth/_work/tmp"
for k, v in {"HF_HOME": "/opt/hf_home", "HF_DATASETS_CACHE": "/opt/fd1t/synth/_work/hf_datasets", "TRANSFORMERS_CACHE": "/opt/hf_home/transformers",
             "XDG_CACHE_HOME": "/opt/fd1t/synth/_work/xdg", "TMPDIR": SCRATCH, "HF_HUB_CACHE": "/opt/hf_home/hub"}.items():
    os.environ[k] = v
for k in ("HUGGINGFACE_HUB_CACHE",):
    os.environ.pop(k, None)
if os.path.isdir("/opt/fd1t"):
    os.makedirs(SCRATCH, exist_ok=True)
