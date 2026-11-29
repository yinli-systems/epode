#!/bin/bash
# epic15a19 master sequence 3 (replaces seq2 before it started any GPU work): wait for the running f400_C chain (PID arg), then
#  owner-generic C: own30_C (plain 8x32, numerics+speed vs tp1_C), own30_C_m12 (mixed micro 12x20+8x2, same 256 rows),
#  own20_C_acc64 (2M tokens/step option, throughput only), then B full-size 200 steps, then proxy sweep jobs_px2, then valsuite scoring.
W=/opt/pretrain_next/epic15a19_20261129; CPID=$1; CFGC=$W/configs/full_C_d3072_L26_e80x768k2.json
echo "SEQ3_BEGIN $(date -u +%FT%TZ) waiting for chain pid $CPID"
while kill -0 $CPID 2>/dev/null; do sleep 20; done
own() {  # NAME STOP MICRO ACC [VAR=VAL...]
  local N=$1 ST=$2 MI=$3 AC=$4; shift 4
  flock /opt/pretrain_next/.gpu_lock bash -c '
    W=/opt/pretrain_next/epic15a19_20261129; N=$1; ST=$2; MI=$3; AC=$4; CFG=$5; shift 5
    [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "foreign GPU, skip $N"; exit 3; }
    echo "$(date -u +%FT%TZ) got-lock [epic15a19 owner] $N"
    nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu,clocks.sm --format=csv,noheader -lms 2000 > $W/logs/$N.power.csv 2>&1 & SP=$!
    timeout --kill-after=30s 1500 bash $W/code_owner/run_owner_generic.sh $N $CFG $MI $AC $ST "$@"; echo "$N rc=$? $(date -u +%FT%TZ)"
    kill $SP' _ $N $ST $MI $AC $CFGC "$@"
}
own own30_C 30 8 32
own own30_C_m12 30 8 32 KF_MICRO_SCHEDULE=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
own own20_C_acc64 20 8 64
bash $W/code/chain_full_n.sh f200_B $W/configs/full_B_d2560_L28_e60x1152k3.json 200 1800
bash $W/code/queue_px.sh $W/code/jobs_px2.txt
bash $W/code/score_valsuite.sh px_base px_A px_B px_C
echo "SEQ3_END $(date -u +%FT%TZ)"
