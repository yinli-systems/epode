#!/bin/bash
# epic15a19 master sequence 5.
# 1) wait for the tile-map microbenchmark (run_bench_c.sh, PID arg) -> merge SELECTED_MAP_C.json
# 2) own30_C_m12_tm: owner stack + mixed micro + C tile map, 30 steps, gate vs tp1_C (hash/loss/gnorm) and speed vs own30_C_m12
# 3) own120: 120-step stable-throughput run with the tile map if (2) passed and was faster, else without it
# 4) jobs_px3 (aux0 + seed18 proxies) and valsuite for the LR-sweep endpoints, each only if it can end before 15:15 UTC.
W=/opt/pretrain_next/epic15a19_20261129; BPID=$1; CFGC=$W/configs/full_C_d3072_L26_e80x768k2.json; R=$W/results/tilemap_c
SCHED=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
echo "SEQ5_BEGIN $(date -u +%FT%TZ) waiting for bench pid $BPID"
while kill -0 $BPID 2>/dev/null; do sleep 10; done
left(){ echo $(( $(date -u -d 'today 15:15' +%s) - $(date -u +%s) )); }
own() {  # NAME STOP TIMEOUT [VAR=VAL...]
  local N=$1 ST=$2 TO=$3; shift 3
  flock /opt/pretrain_next/.gpu_lock bash -c '
    W=/opt/pretrain_next/epic15a19_20261129; N=$1; ST=$2; TO=$3; CFG=$4; shift 4
    [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "foreign GPU, skip $N"; exit 3; }
    echo "$(date -u +%FT%TZ) got-lock [epic15a19 owner] $N"
    nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu,clocks.sm --format=csv,noheader -lms 2000 > $W/logs/$N.power.csv 2>&1 & SP=$!
    timeout --kill-after=30s $TO bash $W/code_owner/run_owner_generic.sh $N $CFG 8 32 $ST "$@"; echo "$N rc=$? $(date -u +%FT%TZ)"
    kill $SP' _ $N $ST $TO $CFGC "$@"
}
TM=0
if [ -s $R/bench_micro12.json ] && [ -s $R/bench_micro8.json ]; then
  /opt/te-venv/bin/python $W/code_owner/tilemap_c/merge_map.py $R/bench_micro12.json $R/bench_micro8.json $R/SELECTED_MAP_C.json
  if grep -q '"selected": "[^t]' $R/SELECTED_MAP_C.json; then
    own own30_C_m12_tm 30 1500 KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=$R/SELECTED_MAP_C.json
    python3 $W/code/compare_owner.py $W/runs/tp1_C/log.jsonl $W/runs/own30_C_m12/log.jsonl $W/runs/own30_C_m12_tm/log.jsonl > $R/own30_C_m12_tm_gate.json
    TM=$(python3 -c "
import json; d=json.load(open('$R/own30_C_m12_tm_gate.json')); a=d['$W/runs/own30_C_m12/log.jsonl']; b=d['$W/runs/own30_C_m12_tm/log.jsonl']
print(1 if b['numerics_passed'] and b['tok_s_median_10plus'] > a['tok_s_median_10plus'] * 1.005 else 0)")
    echo "TILEMAP_GATE tm=$TM $(date -u +%FT%TZ)"
  else echo "no key beat Triton in the microbenchmark: keep Triton"; fi
else echo "bench results missing: keep Triton"; fi
if [ $(left) -gt 1080 ]; then
  if [ "$TM" = 1 ]; then own own120_C_m12_tm 120 1080 KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=$R/SELECTED_MAP_C.json
  else own own120_C_m12 120 1080 KF_MICRO_SCHEDULE=$SCHED; fi
else echo "skip own120: $(left) s left"; fi
if [ $(left) -gt 1500 ]; then bash $W/code/queue_px.sh $W/code/jobs_px3.txt; else echo "skip jobs_px3: $(left) s left"; fi
if [ $(left) -gt 900 ]; then bash $W/code/score_valsuite.sh pxC_lr075_h2000 pxC_lr30_h2000 pxC_lr075_h1000 pxC_lr15_h1000; else echo "skip valsuite px2: $(left) s left"; fi
echo "SEQ5_END $(date -u +%FT%TZ)"
