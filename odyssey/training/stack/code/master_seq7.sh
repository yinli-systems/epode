#!/bin/bash
# epic15a19 master sequence 7.
# 1) inference-time checks on the trained C proxy (top-k 3 / 4, no retraining) + the 2327-item code-pair probe (base, C, C top-k 3/4)
# 2) full-size C-k3 (120 x 512, top-3; same total/active as C): tile-map bench for its shapes + 30-step owner-stack speed test
# 3) proxies (jobs_px4): seed 18 for base and C, C-k3, C with code 28 %   4) valsuite (suite_v1 + code4k) for those endpoints
W=/opt/pretrain_next/epic15a19_20261129; PPID6=$1; SCHED=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
CFGK=$W/configs/full_Ck3_d3072_L26_e120x512k3.json
echo "SEQ7_BEGIN $(date -u +%FT%TZ) waiting for seq6 pid $PPID6"
while kill -0 $PPID6 2>/dev/null; do sleep 10; done
bash $W/code/codeprobe/score_list.sh $W/code/codeprobe/list_infer.txt
bash $W/code_owner/tilemap_c/run_bench_ck3.sh
own() {  # NAME STOP TIMEOUT CFG [VAR=VAL...]
  local N=$1 ST=$2 TO=$3 CF=$4; shift 4
  flock /opt/pretrain_next/.gpu_lock bash -c '
    W=/opt/pretrain_next/epic15a19_20261129; N=$1; ST=$2; TO=$3; CFG=$4; shift 4
    [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "foreign GPU, skip $N"; exit 3; }
    echo "$(date -u +%FT%TZ) got-lock [epic15a19 owner] $N"
    nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu,clocks.sm --format=csv,noheader -lms 2000 > $W/logs/$N.power.csv 2>&1 & SP=$!
    timeout --kill-after=30s $TO bash $W/code_owner/run_owner_generic.sh $N $CFG 8 32 $ST "$@"; echo "$N rc=$? $(date -u +%FT%TZ)"
    kill $SP' _ $N $ST $TO $CF "$@"
}
if [ -s $W/results/tilemap_ck3/SELECTED_MAP_CK3.json ]; then
  own own30_Ck3_m12_tm 30 1200 $CFGK KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=$W/results/tilemap_ck3/SELECTED_MAP_CK3.json
  grep -q '"step": 30,' $W/runs/own30_Ck3_m12_tm/log.jsonl 2>/dev/null || own own30_Ck3_tm 30 1200 $CFGK EPIC15A19_C_TILEMAP=$W/results/tilemap_ck3/SELECTED_MAP_CK3.json
else
  own own30_Ck3_m12 30 1200 $CFGK KF_MICRO_SCHEDULE=$SCHED
fi
bash $W/code/queue_px.sh $W/code/jobs_px4.txt
bash $W/code/codeprobe/score_list.sh $W/code/codeprobe/list_px4.txt
echo "SEQ7_END $(date -u +%FT%TZ)"
