#!/bin/bash
# Subset eval (eval18.py) of every EVERY-step checkpoint of the 7B run, beside the trainer on the same GPU (bf16 weights,
# 12% memory cap, ~1% of throughput). One JSON per checkpoint in runs17/eval18/ and one summary line per checkpoint in
# runs17/eval18/summary.jsonl. A checkpoint that fails twice is skipped (step_N.failed).
# usage: eval18_watch.sh [every=1000] [milestone=5000]
R=/opt/keyframe-v12-20261106; cd $R; EVERY=${1:-1000}; MILESTONE=${2:-5000}; O=runs17/eval18; mkdir -p $O
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
# Process names: helpers run as "剪辑小模型": interpreter links /usr/local/bin/剪辑小模型 and
# <venv>/bin/剪辑小模型, scripts through /opt/剪辑小模型 (a link to this directory); falls back to the plain names.
N=/opt/剪辑小模型; [ -d $N ] || N=$R; PY=/opt/omni-tide-20261102/.venv/bin/剪辑小模型
[ -x $PY ] || PY=/opt/omni-tide-20261102/.venv/bin/python
printf %s 剪辑小模型 > /proc/$$/comm 2>/dev/null
while true; do
  for ck in $(ls runs7b/main/step_*.pt 2>/dev/null | sort -r); do
    s=$((10#$(basename $ck .pt | sed 's/step_//'))); [ $((s % EVERY)) -eq 0 ] || continue
    out=$O/step_$s.json; need=1; { [ -s $out ] || [ "$(cat $O/step_$s.failed 2>/dev/null)" = 2 ]; } && need=0
    fneed=0; [ $((s % MILESTONE)) -eq 0 ] && [ ! -s runs17/frontier18/step_$s.json ] && [ "$(cat runs17/frontier18/step_$s.failed 2>/dev/null)" != 2 ] && fneed=1
    [ $need = 0 ] && [ $fneed = 0 ] && continue
    # GPU memory the eval may take = what is free now minus 3 GiB that stay free for the trainer (its reserved memory grew
    # from 226 to 249 GiB over the first validation and sync rounds; a trainer that cannot grow crashes). Batch follows the cap.
    read TOT USED <<< "$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -1 | tr ',' ' ')"
    FRAC=$(python3 -c "print(round(max(0.0, min(0.12, ($TOT - $USED - 3072) / $TOT)), 4))"); B=$(python3 -c "f=$FRAC*$TOT/1024; print(32 if f >= 28 else 16 if f >= 22 else 8)")
    if [ $need = 0 ]; then :
    elif python3 -c "import sys; sys.exit(0 if $FRAC * $TOT / 1024 >= 15.5 else 1)"; then
      nice -n 10 $PY $N/eval18.py --ckpt $ck --out $out --mem-frac $FRAC --batch $B > $O/step_$s.log 2>&1
    else
      echo "$(date -u +%T) EVAL18 step $s postponed: only $((TOT - USED)) MiB of GPU memory free"; sleep 600; continue
    fi
    if [ $need = 0 ]; then :
    elif [ -s $out ] && grep -q '^EVAL18' $O/step_$s.log; then grep '^EVAL18' $O/step_$s.log | tail -1 | sed 's/^EVAL18 //' >> $O/summary.jsonl; echo "$(date -u +%T) EVAL18 step $s done"
    else echo $(( $(cat $O/step_$s.failed 2>/dev/null || echo 0) + 1 )) > $O/step_$s.failed; echo "$(date -u +%T) EVAL18 step $s FAILED: $(grep -E 'Error|error' $O/step_$s.log | tail -1 | cut -c1-200)"; fi
    # milestone (every MILESTONE steps): the frontier benchmarks (eval_frontier18.py, ~1.5-2 h beside the trainer)
    if [ $fneed = 1 ]; then
      mkdir -p runs17/frontier18
      read TOT USED <<< "$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -1 | tr ',' ' ')"
      FRAC=$(python3 -c "print(round(max(0.0, min(0.12, ($TOT - $USED - 3072) / $TOT)), 4))")
      if python3 -c "import sys; sys.exit(0 if $FRAC * $TOT / 1024 >= 15.5 else 1)"; then
        nice -n 10 $PY $N/eval_frontier18.py --ckpt $ck --size small --mem-frac $FRAC --batch 8 --out runs17/frontier18/step_$s.json > runs17/frontier18/step_$s.log 2>&1
        if grep -q '^FRONTIER18_DONE' runs17/frontier18/step_$s.log; then echo "$(date -u +%T) FRONTIER18 step $s done"
        else echo $(( $(cat runs17/frontier18/step_$s.failed 2>/dev/null || echo 0) + 1 )) > runs17/frontier18/step_$s.failed; echo "$(date -u +%T) FRONTIER18 step $s FAILED: $(grep -E 'Error|error' runs17/frontier18/step_$s.log | tail -1 | cut -c1-200)"; fi
      fi
    fi
    break                               # newest unevaluated checkpoint first, then look again
  done
  sleep 240
done
