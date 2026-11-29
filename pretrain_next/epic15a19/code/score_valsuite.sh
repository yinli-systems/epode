#!/bin/bash
# epic15a19: score proxy endpoints with evalsci valsuite suite_v1 (13-gram decontaminated, programmatic probes); copy of
# /opt/pretrain_next/arch/score_proxies_valsuite.sh with our paths. One GPU lock; 2 jobs per GPU.
# usage: score_valsuite.sh RUN1 RUN2 ...   (latest runs/RUN/step_*.pt)
W=/opt/pretrain_next/epic15a19_20261129; V=/opt/pretrain_next/evalsci/valsuite; OUT=$W/results/valsuite; mkdir -p $OUT $W/logs
PY=/opt/omni-tide-20261102/.venv/bin/python; R=/opt/keyframe-v12-20261106
TODO=(); for r in "$@"; do [ -s $OUT/$r.json ] || TODO+=("$r"); done
[ ${#TODO[@]} -eq 0 ] && { echo "nothing to do"; exit 0; }
flock /opt/pretrain_next/.gpu_lock bash -c '
  W='$W'; V='$V'; OUT='$OUT'; PY='$PY'; R='$R'
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "foreign GPU process"; exit 3; }
  echo "$(date -u +%FT%TZ) got-lock [epic15a19 valsuite] $*"
  export PYTHONPATH=$R:$R/hf17:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace OMP_NUM_THREADS=4
  i=0; PIDS=""
  for r in "$@"; do
    ck=$(ls $W/runs/$r/step_*.pt | sort | tail -1)
    cfg=$(head -c 200000 $W/runs/$r/log.jsonl | grep -m1 "\"event\": \"start\"" | $PY -c "import json,sys;print(json.loads(sys.stdin.read())[\"args\"][\"cfg\"])")
    g=$((i%2)); c=$((i*8))
    ( CUDA_VISIBLE_DEVICES=$g timeout 1500 taskset -c $c-$((c+7)) $PY $V/score_valsuite.py --suite $V/suite_v1 --out $OUT/$r.json --epode-ckpt $ck --epode-cfg $cfg \
        --max-len 4096 --chat-kind saga7b > $W/logs/valsuite_$r.log 2>&1; echo "$(date -u +%FT%TZ) $r rc=$? ck=$ck" ) &
    PIDS="$PIDS $!"; i=$((i+1))
    if [ $((i%4)) -eq 0 ]; then wait $PIDS; PIDS=""; fi
  done
  wait $PIDS
  echo "$(date -u +%FT%TZ) release [epic15a19 valsuite]"' _ "${TODO[@]}"
