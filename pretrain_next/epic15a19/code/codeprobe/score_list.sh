#!/bin/bash
# epic15a19: valsuite scoring for an explicit list "OUTNAME RUN CFG SUITE BLOCKS" (one GPU lock, 4 at a time, 2 per GPU).
# CFG may differ from the training cfg only in top_k (inference-time top-k check). Same env/scorer as code/score_valsuite.sh.
# usage: score_list.sh LISTFILE
W=/opt/pretrain_next/epic15a19_20261129; V=/opt/pretrain_next/evalsci/valsuite; OUT=$W/results/valsuite; mkdir -p $OUT
flock /opt/pretrain_next/.gpu_lock bash -c '
  W='$W'; V='$V'; OUT='$OUT'; PY=/opt/omni-tide-20261102/.venv/bin/python; R=/opt/keyframe-v12-20261106
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "foreign GPU process"; exit 3; }
  echo "$(date -u +%FT%TZ) got-lock [epic15a19 valsuite-list] $1"
  export PYTHONPATH=$R:$R/hf17:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace OMP_NUM_THREADS=4
  i=0; PIDS=""
  while read -r name run cfg suite blocks; do
    [ -z "$name" ] && continue; case "$name" in \#*) continue;; esac
    [ -s $OUT/$name.json ] && { echo "have $name"; continue; }
    ck=$(ls $W/runs/$run/step_*.pt | sort | tail -1); g=$((i%2)); c=$((i*8))
    ( CUDA_VISIBLE_DEVICES=$g timeout 1500 taskset -c $c-$((c+7)) $PY $V/score_valsuite.py --suite $suite --out $OUT/$name.json --epode-ckpt $ck --epode-cfg $cfg \
        --max-len 4096 --chat-kind saga7b --blocks $blocks > $W/logs/valsuite_$name.log 2>&1; echo "$(date -u +%FT%TZ) $name rc=$? ck=$ck cfg=$cfg" ) &
    PIDS="$PIDS $!"; i=$((i+1))
    if [ $((i%4)) -eq 0 ]; then wait $PIDS; PIDS=""; fi
  done < $1
  wait $PIDS
  echo "$(date -u +%FT%TZ) release [epic15a19 valsuite-list]"' _ "$1"
