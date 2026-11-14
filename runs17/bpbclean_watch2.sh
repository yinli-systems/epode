#!/bin/bash
# Clean validation BPB (eval18.py --bpb-only: val_clean18 + val_clean18b, documents verified absent from the training
# reels) of every EVERY-step checkpoint of this worker, beside the trainer on the same GPU. Read-only for the trainer.
# Starts only when this pod's trainer runs, no other eval (fulleval7b.py / eval18.py) runs and enough GPU memory is free (3 GiB stay free for the
# trainer); otherwise waits. One JSON per checkpoint in runs17/bpbclean/, one line per checkpoint in summary.jsonl.
# usage: bpbclean_watch2.sh [every=1000] [min_step=23000]
R=/opt/keyframe-v12-20261106; cd $R; EVERY=${1:-1000}; MIN=${2:-23000}; O=runs17/bpbclean; mkdir -p $O
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
N=/opt/剪辑小模型; [ -d $N ] || N=$R; PY=/opt/omni-tide-20261102/.venv/bin/剪辑小模型
[ -x $PY ] || PY=/opt/omni-tide-20261102/.venv/bin/python
printf %s 剪辑小模型 > /proc/$$/comm 2>/dev/null
while true; do
  for ck in $(ls runs7b/main/step_*.pt 2>/dev/null | sort -r); do
    s=$((10#$(basename $ck .pt | sed 's/step_//'))); [ $((s % EVERY)) -eq 0 ] && [ $s -ge $MIN ] || continue
    out=$O/step_$s.json
    [ -s $out ] && continue
    [ "$(cat $O/step_$s.failed 2>/dev/null)" = 2 ] && continue
    if ps -eo args | grep -q "[f]ulleval7b.py\|[e]val18.py"; then echo "$(date -u +%T) BPBCLEAN step $s waits: another eval runs"; sleep 300; continue 2; fi
    # never on a GPU whose trainer is down: a stop or restart would see the eval and exit with gpu_busy (2026-11-14)
    if ! ps -eo args | grep -q "[t]rain_text13.py --"; then echo "$(date -u +%T) BPBCLEAN step $s waits: the trainer is not up"; sleep 300; continue 2; fi
    read TOT USED <<< "$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -1 | tr ',' ' ')"
    FRAC=$(python3 -c "print(round(max(0.0, min(0.12, ($TOT - $USED - 3072) / $TOT)), 4))")
    if ! python3 -c "import sys; sys.exit(0 if $FRAC * $TOT / 1024 >= 15.5 else 1)"; then
      echo "$(date -u +%T) BPBCLEAN step $s waits: only $((TOT - USED)) MiB GPU memory free"; sleep 300; continue 2
    fi
    timeout 1800 nice -n 10 $PY $N/eval18.py --ckpt $ck --out $out --bpb-only --mem-frac $FRAC > $O/step_$s.log 2>&1
    if [ -s $out ] && grep -q '^EVAL18_BPB' $O/step_$s.log; then
      grep '^EVAL18_BPB' $O/step_$s.log | tail -1 | sed 's/^EVAL18_BPB //' >> $O/summary.jsonl; echo "$(date -u +%T) BPBCLEAN step $s done"
    else
      f=$(( $(cat $O/step_$s.failed 2>/dev/null || echo 0) + 1 )); echo $f > $O/step_$s.failed; rm -f $out
      echo "$(date -u +%T) BPBCLEAN step $s failed ($f)"
    fi
  done
  sleep 300
done
