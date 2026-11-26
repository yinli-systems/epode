#!/bin/bash
# Download of the distillation teacher (2026-11-26, approved "Download and prepare"):
# Qwen/Qwen3.8-Flash-Next-FP8 from Hugging Face (public, not gated, license qwen-community-1.0), 185.6 GB, into
# /opt/saga_loop/dl/qwen38_flash_next_fp8. CPU / network only (no GPU), low IO priority, resumable (re-running continues).
# Writes $L/logs/dl_qwen38.log and the DL_QWEN38_DONE marker in LOG.md.
source /opt/saga_loop/code/env.sh
D=$L/dl/qwen38_flash_next_fp8; mkdir -p $D
for t in 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=0 HF_HUB_ENABLE_HF_TRANSFER=1 nice -n 10 ionice -c3 $PY_TRAIN - "$D" <<'PY' && break
import sys
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen3.8-Flash-Next-FP8', local_dir=sys.argv[1], max_workers=16)
print('SNAPSHOT_OK', p, flush=True)
PY
  echo "attempt $t failed, retrying in 60 s"; sleep 60
done
N=$(ls $D/*.safetensors 2>/dev/null | wc -l); S=$(du -sb $D | cut -f1)
logmd "DL_QWEN38_DONE $D safetensors=$N bytes=$S"
