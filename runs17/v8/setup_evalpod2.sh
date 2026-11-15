#!/bin/bash
# New eval pod (2026-11-15, RTX PRO 6000 96 GB, empty disk): rebuild the eval environment of the previous pod.
#  1. setup_evalpod.sh from /workspace/kf_eval28: venv /opt/omni-tide-20261102/.venv (same pinned versions), code.tar
#     (tokenizer, task configs, model code of 11-14), HF dataset cache, soup6 copy
#  2. code_1115.tar on top: the repo at its current head, hf17/modeling_epode.py = the fused Triton port (repo hf/)
#  3. /opt/t18 restored from the archive of the old pod (scripts, results history, avg8q/summary.jsonl), no weights
#  4. an import check of the model code on the GPU
# log: /opt/setup2.log (also mirrored to /workspace/kf_eval28/setup2.log)
W=/workspace/kf_eval28; L=/opt/setup2.log; exec > >(tee -a $L) 2>&1
say() { echo "$(date -u +%T) SETUP2 $*"; }
command -v uv > /dev/null || { pip install -q uv 2>/dev/null || python3 -m pip install -q --break-system-packages uv; }
say "uv $(uv --version 2>&1)"
bash $W/setup_evalpod.sh || { say "setup_evalpod.sh FAILED"; exit 1; }
for i in $(seq 60); do [ "$(md5sum < $W/code_1115.tar | cut -c1-32)" = ec94d0cb40c62ce2d9d53cf861c7827d ] && break; sleep 5; done
tar -xf $W/code_1115.tar -C / && say "code_1115 extracted"
mkdir -p /opt/t18 && tar -xzf $W/evalpod_results/evalpod_results_20261115_b.tar.gz -C /opt/t18 && say "old /opt/t18 restored ($(ls /opt/t18 | wc -l) entries)"
cd /opt/keyframe-v12-20261106 && /opt/omni-tide-20261102/.venv/bin/python -c "
import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'hf17')
import torch, modeling_epode, fmt18, eval_frontier18
print('IMPORT_OK', torch.__version__, torch.cuda.get_device_name(0))" && say SETUP2_DONE
cp $L $W/setup2.log 2>/dev/null
