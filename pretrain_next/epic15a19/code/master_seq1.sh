#!/bin/bash
# epic15a19 master sequence 1 (after proxy queue): C full400 (+resume test) -> owner-generic C 30-step test -> B full400 (no ckpt).
W=/opt/pretrain_next/epic15a19_20261129; C=$W/configs
echo "SEQ1_BEGIN $(date -u +%FT%TZ)"
bash $W/code/chain_full400.sh f400_C $C/full_C_d3072_L26_e80x768k2.json 1
echo "SEQ1 owner test $(date -u +%FT%TZ)"
flock /opt/pretrain_next/.gpu_lock bash -c '
  W=/opt/pretrain_next/epic15a19_20261129
  [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "foreign GPU, skip owner test"; exit 3; }
  nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu,clocks.sm --format=csv,noheader -lms 2000 > $W/logs/own30_C.power.csv 2>&1 & SP=$!
  timeout --kill-after=30s 1500 bash $W/code_owner/run_owner_generic.sh own30_C $W/configs/full_C_d3072_L26_e80x768k2.json 8 32 30; echo "own30_C rc=$?"
  kill $SP'
bash $W/code/chain_full400.sh f400_B $C/full_B_d2560_L28_e60x1152k3.json 0
echo "SEQ1_END $(date -u +%FT%TZ)"
