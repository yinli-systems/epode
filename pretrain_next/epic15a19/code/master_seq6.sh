#!/bin/bash
# epic15a19 master sequence 6 (13:58 UTC; replaces seq5 after its 30-step tile-map gate).
# own30_C_m12_tm passed numerics (loss 1.0e-4, gnorm 0.03 %, hash 30/30, 100 % of C expert GEMMs on the selected QuACK geometry)
# but its 30-step median (168,250) was within noise of own30_C_m12 (168,135; gate wanted +0.5 %), so the 30-step window cannot
# decide. Measure both arms for 120 steps (stable windows 40..120): tile map first, then the Triton path; each only if it ends
# before the 15:15 UTC cutoff. jobs_px3 (aux0, seed18) and the px2 valsuite are dropped unless time is left.
W=/opt/pretrain_next/epic15a19_20261129; CFGC=$W/configs/full_C_d3072_L26_e80x768k2.json; R=$W/results/tilemap_c
SCHED=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
echo "SEQ6_BEGIN $(date -u +%FT%TZ)"
left(){ echo $(( $(date -u -d 'today 15:15' +%s) - $(date -u +%s) )); }
own() {  # NAME STOP TIMEOUT [VAR=VAL...]
  local N=$1 ST=$2 TO=$3; shift 3
  flock /opt/pretrain_next/.gpu_lock bash -c '
    W=/opt/pretrain_next/epic15a19_20261129; N=$1; ST=$2; TO=$3; CFG=$4; shift 4
    [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "foreign GPU, skip $N"; exit 3; }
    left=$(( $(date -u -d "today 15:15" +%s) - $(date -u +%s) )); [ $left -lt $TO ] && { echo "skip $N: only $left s before cutoff"; exit 4; }
    echo "$(date -u +%FT%TZ) got-lock [epic15a19 owner] $N"
    nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu,clocks.sm --format=csv,noheader -lms 2000 > $W/logs/$N.power.csv 2>&1 & SP=$!
    timeout --kill-after=30s $TO bash $W/code_owner/run_owner_generic.sh $N $CFG 8 32 $ST "$@"; echo "$N rc=$? $(date -u +%FT%TZ)"
    kill $SP' _ $N $ST $TO $CFGC "$@"
}
own own120_C_m12_tm 120 1080 KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=$R/SELECTED_MAP_C.json
own own120_C_m12 120 1080 KF_MICRO_SCHEDULE=$SCHED
if [ $(left) -gt 1500 ]; then bash $W/code/queue_px.sh $W/code/jobs_px3.txt; else echo "skip jobs_px3: $(left) s left"; fi
if [ $(left) -gt 900 ]; then bash $W/code/score_valsuite.sh pxC_lr075_h2000 pxC_lr30_h2000 pxC_lr075_h1000 pxC_lr15_h1000; else echo "skip valsuite px2: $(left) s left"; fi
echo "SEQ6_END $(date -u +%FT%TZ)"
