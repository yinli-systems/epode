#!/bin/bash
# avg8 of the TWO-WORKER MEAN of every EVERY-step checkpoint newer than MIN, beside the trainer on the same GPU (2026-11-12).
#
# Why the mean: between syncs each worker trains on its own, so at the same step the two workers' checkpoints differ
# (step 15000: ARC-Challenge 45.14 on worker 0, 41.64 on worker 1). Scoring one worker, or different tasks on different
# workers, puts that difference into avg8. The mean of the two (xw20.py) is one model, bit-identical on both pods, so the
# eight tasks can again be split between the pods (part a here on N, part b on M) and both trainers slow down equally.
#
# Per checkpoint: export own weights (xw20.py export, 14 GB) -> the copier on the operator's machine sends them to the
# peer (xw_send.sh, marker sent_<ME>_<step>) -> when the peer's file is here: mean -> score this pod's part.
# If the peer's file has not arrived WAIT seconds after the export, this pod scores its OWN checkpoint on all eight tasks
# (every 2nd item) into step_<s>_w<ME>, so a step is never left without a number.
# Between the 5000-step milestones every second item is scored (--shard 0/2, the same items every time).
# Never starts unless the trainer is running and holds its GPU memory (an eval that starts first would take memory the
# trainer needs at start-up).
# KF_AVG8_DIR / KF_XW_DIR: result and exchange directories (a restarted branch uses new ones, so steps that an abandoned
# branch already scored are scored again).
# usage: [KF_AVG8_DIR=..] [KF_XW_DIR=..] avg8_watch5.sh <N|M> [every=1000] [min_step=15500] [milestone=5000] [wait_s=10800]
R=/opt/keyframe-v12-20261106; cd $R; ME=$1; EVERY=${2:-1000}; MIN=${3:-15500}; MILESTONE=${4:-5000}; WAIT=${5:-10800}
O=${KF_AVG8_DIR:-runs17/avg8}; X=${KF_XW_DIR:-/opt/t18/xw}; mkdir -p $O $X
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
PY=/opt/omni-tide-20261102/.venv/bin/python
ALL="hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16"
case $ME in N) PEER=M; PART=a; SPEC="hellaswag,boolq:0:16" ;; M) PEER=N; PART=b; SPEC="arc_challenge,arc_easy,piqa,winogrande,openbookqa,sciq:0:16" ;; *) echo "worker N or M"; exit 2 ;; esac
while true; do
  for ck in $(ls runs7b/main/step_*.pt 2>/dev/null | sort -r); do
    s=$((10#$(basename $ck .pt | sed 's/step_//'))); [ $((s % EVERY)) -eq 0 ] && [ $s -gt $MIN ] || continue
    out=$O/step_${s}_x$PART; alt=$O/step_${s}_w$ME; own=$X/${ME}_$s.f16.pt; peer=$X/${PEER}_$s.f16.pt; avg=$X/avg_$s.f16.pt
    if [ -s $out/summary.json ] || [ -s $alt/summary.json ]; then                 # scored: drop the inputs that are no longer needed
      [ -e $X/sent_${ME}_$s ] && rm -f $own; rm -f $peer; [ $((s % MILESTONE)) -eq 0 ] || rm -f $avg; continue
    fi
    [ "$(cat $out.failed 2>/dev/null)" = 2 ] && continue
    model=$avg; what="mean of both workers"; spec=$SPEC; dst=$out; SH="--shard 0/2"; [ $((s % MILESTONE)) -eq 0 ] && SH=""
    if [ ! -s $avg ]; then
      [ -s $own ] || { nice -n 10 $PY xw20.py export $ck $own.part >> $O/xw.log 2>&1 && mv $own.part $own; } || { echo "$(date -u +%T) AVG8 step $s: export failed"; continue; }
      if [ -s $peer ]; then
        nice -n 10 $PY xw20.py mean $avg.part $own $peer >> $O/xw.log 2>&1 && mv $avg.part $avg || { echo "$(date -u +%T) AVG8 step $s: mean failed"; continue; }
      elif [ $(( $(date +%s) - $(stat -c %Y $own) )) -gt $WAIT ]; then
        model=$own; what="worker $ME only (the peer's weights did not arrive)"; spec=$ALL; dst=$alt; SH="--shard 0/2"
      else continue
      fi
    fi
    read TOT USED <<< "$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -1 | tr ',' ' ')"
    if ! ps -eo args | grep "train_text13.py" | grep -v grep | grep -q . || [ "$USED" -lt 200000 ]; then
      echo "$(date -u +%T) AVG8 step $s postponed: the trainer is not up ($USED MiB in use)"; sleep 300; continue 2
    fi
    FRAC=$(python3 -c "print(round(max(0.0, min(0.10, ($TOT - $USED - 3072) / $TOT)), 4))")
    if ! python3 -c "import sys; sys.exit(0 if $FRAC * $TOT / 1024 >= 15.5 else 1)"; then
      echo "$(date -u +%T) AVG8 step $s postponed: only $((TOT - USED)) MiB of GPU memory free"; sleep 600; continue 2
    fi
    nice -n 10 $PY runs17/fulleval7b.py --ckpt $model --out $dst --mem-frac $FRAC $SH --specs $spec > $dst.log 2>&1
    if grep -q '^FULLEVAL_ALL_DONE' $dst.log && [ -s $dst/summary.json ]; then
      python3 - $dst/summary.json $s "$(basename $dst | sed 's/.*_//')" "$what" "${SH:-all}" "$(grep -a "XW_MEAN $avg" $O/xw.log | tail -1 | sed 's/.*sha //')" >> $O/summary.jsonl <<'PY'
import json, sys
r = {}; [r.update(v) for v in json.load(open(sys.argv[1])).values()]
pick = lambda t: r[t].get('acc_norm,none', r[t]['acc,none']) if t not in ('winogrande', 'boolq') else r[t]['acc,none']
print(json.dumps(dict(step=int(sys.argv[2]), part=sys.argv[3], model=sys.argv[4], items='all' if sys.argv[5] == 'all' else 'every 2nd', sha=sys.argv[6],
                      **{t: round(100 * pick(t), 2) for t in r})))
PY
      echo "$(date -u +%T) AVG8 step $s $(basename $dst) done ($what)"
    else echo $(( $(cat $out.failed 2>/dev/null || echo 0) + 1 )) > $out.failed; echo "$(date -u +%T) AVG8 step $s $(basename $dst) FAILED: $(grep -E 'Error|error' $dst.log | tail -1 | cut -c1-200)"; fi
    break
  done
  sleep 120
done
