#!/bin/bash
# throughput probe for the K stage: run each config until step 20 is logged, record tok_s + peak, kill (no checkpoint written). Prints BEST micro accum ckpt
source /opt/saga_loop/code/env.sh; cd $CHAT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INIT=$1; DATA=$2; OUT=$L/logs/tp_probe.txt; : > $OUT
for cfg in ${TP_CFGS:-"1 16 4" "1 16 0" "2 8 4" "2 8 0" "4 4 2" "2 8 2"}; do
  set -- $cfg; M=$1; A=$2; C=$3; LG=$L/logs/tp_${M}_${C}.log
  LC_THETA_G=4000000 LC_SEQ=16384 LC_CKPT=$C timeout 600 $PY_TRAIN $L/code/lc_train.py --kind saga7b --init $INIT --data $DATA --out $L/runs/tp_probe --steps 400 \
    --micro $M --accum $A --lr 1e-6 --emb-lr 1e-7 --warmup 5 --no-reinit-special --val-every 100000 --save-every 100000 > $LG 2>&1 &
  P=$!
  for i in $(seq 1 120); do grep -q '"step": 20,' $LG && break; kill -0 $P 2>/dev/null || break; sleep 5; done
  T=$(grep '"step": 20,' $LG | grep -o '"tok_s": [0-9]*' | grep -o '[0-9]*'); K=$(grep '"step": 20,' $LG | grep -o '"peak_gib": [0-9.]*' | grep -o '[0-9.]*$')
  pkill -P $P 2>/dev/null; kill $P 2>/dev/null; sleep 8
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do [ "$(ps -o ppid= -p $p | tr -d ' ')" = 1 ] && [ $p != 2708992 ] && [ $p != 2709731 ] && ps -o args= -p $p | grep -q lc_train && kill $p; done
  echo "$M $A $C ${T:-0} ${K:-OOM}" | tee -a $OUT
done
sort -k4 -n -r $OUT | awk '$5!="OOM" && $5<255 {print "BEST", $1, $2, $3, $4, $5; exit}'
