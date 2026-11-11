#!/bin/bash
# Clean BPB of the local checkpoints on both clean sets (val_clean18 = worker 1 shard only, val_clean18b = both shards),
# one at a time beside the trainer, only while no other eval runs and >= 18 GiB of GPU memory are free.
printf %s 剪辑小模型 > /proc/$$/comm 2>/dev/null
R=/opt/keyframe-v12-20261106; cd $R; O=runs17/eval18; PY=/opt/omni-tide-20261102/.venv/bin/剪辑小模型
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
for s in "$@"; do
  ck=runs7b/main/step_$(printf %07d $s).pt; [ -f $ck ] || { echo "missing $ck"; continue; }
  while pgrep -f "[e]val18.py --ckpt|[e]val_frontier18.py --ckpt" > /dev/null; do sleep 60; done
  read TOT USED <<< "$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -1 | tr "," " ")"
  [ $((TOT - USED)) -lt 18432 ] && { echo "step $s: only $((TOT - USED)) MiB free, skipped"; continue; }
  FRAC=$(python3 -c "print(round(max(0.0, min(0.12, ($TOT - $USED - 3072) / $TOT)), 4))")
  nice -n 10 $PY /opt/剪辑小模型/eval18.py --ckpt $ck --out $O/bpb2_step_$s.json --mem-frac $FRAC --bpb-only 2>&1 | grep -a "^EVAL18_BPB" | sed "s/^EVAL18_BPB //" >> $O/bpb_backfill.jsonl
  tail -n 1 $O/bpb_backfill.jsonl
done
echo BPB_BACKFILL_DONE
