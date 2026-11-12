#!/bin/bash
# usage: xw_inv.sh tag@ckpt@spec [...]   score checkpoints one after another beside the trainer (results in /opt/t18/xw_inv/<tag>)
# Starts only when the trainer holds its full GPU memory (so the eval can never take memory the trainer still needs).
cd /opt/keyframe-v12-20261106; O=/opt/t18/xw_inv; mkdir -p $O
export PYTHONPATH=/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
PY=/opt/omni-tide-20261102/.venv/bin/python
for run in "$@"; do
  IFS='@' read tag ck spec <<< "$run"
  until [ -s $ck ]; do sleep 20; done
  while :; do
    read TOT USED <<< "$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -1 | tr ',' ' ')"
    ps -eo args | grep "train_text13.py" | grep -v grep | grep -q . && [ "$USED" -gt 200000 ] && ! ps -eo args | grep "fulleval7b.py" | grep -v grep | grep -q . && break; sleep 30
  done
  FRAC=$(python3 -c "print(round(max(0.0, min(0.10, ($TOT - $USED - 3072) / $TOT)), 4))")
  nice -n 10 $PY runs17/fulleval7b.py --ckpt $ck --out $O/$tag --mem-frac $FRAC --specs $spec > $O/$tag.log 2>&1
  echo "$(date -u +%T) $tag $(grep -a FULLEVAL_DONE $O/$tag.log | cut -c1-600)"
done; echo XW_INV_DONE
