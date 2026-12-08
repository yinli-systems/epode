#!/bin/bash
# deepopt: 120-step AB/BA throughput comparison (A = current best config, B = candidate), each run under the GPU lock via
# gpu_job.sh, order A1 B1 B2 A2. Waits for the flagship queue (epic15a19 master_seq7) to end first, as agreed with main.
# usage: abba120.sh TAG "B_VARS"   (B_VARS: space separated VAR=VAL added to the A environment)
set -u
D=/opt/pretrain_next/epic15a19_20261129/deepopt
TAG=$1; BV=$2
SCHED=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
AV="KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=/opt/pretrain_next/epic15a19_20261129/results/tilemap_c/SELECTED_MAP_C.json"
echo "ABBA_BEGIN $TAG $(date -u +%FT%TZ) B_VARS=$BV"
until grep -q SEQ7_END /opt/pretrain_next/epic15a19_20261129/logs/master_seq7.log 2>/dev/null || [ "${DP_NO_WAIT:-0}" = 1 ]; do sleep 30; done
echo "seq7 gone $(date -u +%FT%TZ)"
for arm in A1 B1 B2 A2; do
  N=dp120_${TAG}_$arm
  if [[ $arm == A* ]]; then V="$AV"; else V="$AV $BV"; fi
  DP_YIELD=1 bash $D/tools/gpu_job.sh $N 120 1200 $V
  echo "$arm done $(date -u +%FT%TZ)"
done
cd $D && python3 tools/compare_deep.py runs/dp120_${TAG}_A1 runs/dp120_${TAG}_A1 runs/dp120_${TAG}_B1 runs/dp120_${TAG}_B2 runs/dp120_${TAG}_A2 > results/abba120_${TAG}.json
echo "ABBA_END $TAG $(date -u +%FT%TZ)"
