#!/bin/bash
# epic15a19 master sequence 2 (replaces the tail of master_seq1): wait for the running f400_C chain (PID arg),
# then owner-generic C 30-step test, then B full-size 200 steps (no save), then proxy LR/horizon sweep for C (jobs_px2.txt).
W=/opt/pretrain_next/epic15a19_20261129; CPID=$1
echo "SEQ2_BEGIN $(date -u +%FT%TZ) waiting for chain pid $CPID"
while kill -0 $CPID 2>/dev/null; do sleep 20; done
echo "SEQ2 owner test $(date -u +%FT%TZ)"
flock /opt/pretrain_next/.gpu_lock bash -c '
  W=/opt/pretrain_next/epic15a19_20261129
  [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "foreign GPU, skip owner test"; exit 3; }
  nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu,clocks.sm --format=csv,noheader -lms 2000 > $W/logs/own30_C.power.csv 2>&1 & SP=$!
  timeout --kill-after=30s 1500 bash $W/code_owner/run_owner_generic.sh own30_C $W/configs/full_C_d3072_L26_e80x768k2.json 8 32 30; echo "own30_C rc=$?"
  kill $SP'
bash $W/code/chain_full_n.sh f200_B $W/configs/full_B_d2560_L28_e60x1152k3.json 200 1800
bash $W/code/queue_px.sh $W/code/jobs_px2.txt
echo "SEQ2_END $(date -u +%FT%TZ)"
