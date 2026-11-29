#!/bin/bash
# Phase 2: full-size throughput, 4 shapes x 30 steps, one GPU lock. Owner: epic15a19 (Epic 15B/A1.9B line).
W=/opt/pretrain_next/epic15a19_20261129; C=$W/configs
exec flock /opt/pretrain_next/.gpu_lock bash -c '
W=/opt/pretrain_next/epic15a19_20261129; C=$W/configs
echo "Q_BEGIN $(date -u +%FT%TZ) owner=epic15a19"
for s in full_A_d2048_L27_e64x1408k4 full_B_d2560_L28_e60x1152k3 full_C_d3072_L26_e80x768k2 full_base_d3072_L26_e44x1408k3; do
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "GPU busy, abort"; exit 75; fi
  n=tp1_${s%%_d*}; n=tp1_$(echo $s | cut -d_ -f2)
  nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu,clocks.sm --format=csv,noheader -lms 2000 > $W/logs/$n.power.csv 2>&1 & sp=$!
  echo "RUN_START $n $(date -u +%FT%TZ)"
  timeout --kill-after=30s 1500 bash $W/code/run_full.sh $n $C/$s.json 8 32 30
  echo "RUN_END $n rc=$? $(date -u +%FT%TZ)"
  kill $sp
done
echo "Q_END $(date -u +%FT%TZ)"
'
