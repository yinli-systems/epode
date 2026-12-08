#!/bin/bash
# Full avg8 (every item of the 8 tasks) of every EVERY-step checkpoint newer than MIN, beside the trainer on the same GPU.
# The 8 tasks are split between the two pods (part a on worker 0, part b on worker 1) so that both trainers slow down
# for about the same time: with sync v6 the pair runs at the pace of the slower worker, so an eval on one pod only costs
# twice. Nothing else is evaluated between milestones (2026-11-12: full suite only every 5000 steps).
# One folder per checkpoint and part in runs17/avg8/ (results + per-item samples), one line per run in runs17/avg8/summary.jsonl.
# usage: avg8_watch3.sh <w0|w1> [every=1000] [min_step=15500] [milestone=5000]   (PART = the worker tag)
R=/opt/keyframe-v12-20261106; cd $R; PART=$1; EVERY=${2:-1000}; MIN=${3:-14500}; O=runs17/avg8; mkdir -p $O
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
PY=/opt/omni-tide-20261102/.venv/bin/python
# Each worker scores ITS OWN checkpoint on all eight tasks (2026-11-12): at the same step the two workers' checkpoints differ
# by up to 3.5 points on ARC-Challenge (N 45.14 vs M 41.64 at step 15000), so a split by task mixed worker noise into avg8.
# The reported avg8 of a step is the mean of the two workers. Between the 5000-step milestones every second item is scored
# (--shard 0/2, the same items every time); the milestones score every item.
SPEC="hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16"
MILESTONE=${4:-5000}
while true; do
  for ck in $(ls runs7b/main/step_*.pt 2>/dev/null | sort -r); do
    s=$((10#$(basename $ck .pt | sed 's/step_//'))); [ $((s % EVERY)) -eq 0 ] && [ $s -gt $MIN ] || continue
    out=$O/step_${s}_$PART; { [ -s $out/summary.json ] || [ "$(cat $out.failed 2>/dev/null)" = 2 ]; } && continue
    # memory: what is free now minus 3 GiB that stay free for the trainer (as eval18_watch.sh)
    read TOT USED <<< "$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -1 | tr ',' ' ')"
    FRAC=$(python3 -c "print(round(max(0.0, min(0.10, ($TOT - $USED - 3072) / $TOT)), 4))")
    if ! python3 -c "import sys; sys.exit(0 if $FRAC * $TOT / 1024 >= 15.5 else 1)"; then
      echo "$(date -u +%T) AVG8 step $s part $PART postponed: only $((TOT - USED)) MiB of GPU memory free"; sleep 600; continue 2
    fi
    SH="--shard 0/2"; [ $((s % MILESTONE)) -eq 0 ] && SH=""
    nice -n 10 $PY runs17/fulleval7b.py --ckpt $ck --out $out --mem-frac $FRAC $SH --specs $SPEC > $out.log 2>&1
    if grep -q '^FULLEVAL_ALL_DONE' $out.log && [ -s $out/summary.json ]; then
      python3 - $out/summary.json $s $PART >> $O/summary.jsonl <<'PY'
import json, sys
r = {}; [r.update(v) for v in json.load(open(sys.argv[1])).values()]
pick = lambda t: r[t].get('acc_norm,none', r[t]['acc,none']) if t not in ('winogrande', 'boolq') else r[t]['acc,none']
print(json.dumps(dict(step=int(sys.argv[2]), part=sys.argv[3], items='all' if int(sys.argv[2]) % 5000 == 0 else 'every 2nd', **{t: round(100 * pick(t), 2) for t in r})))
PY
      echo "$(date -u +%T) AVG8 step $s part $PART done"
    else echo $(( $(cat $out.failed 2>/dev/null || echo 0) + 1 )) > $out.failed; echo "$(date -u +%T) AVG8 step $s part $PART FAILED: $(grep -E 'Error|error' $out.log | tail -1 | cut -c1-200)"; fi
    break
  done
  sleep 240
done
