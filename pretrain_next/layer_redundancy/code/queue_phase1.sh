#!/bin/bash
# phase 1 + 2 queue (each GPU step under the shared lock, one after another). usage: nohup queue_phase1.sh > ../logs/queue_phase1.log 2>&1 &
source /opt/pretrain_next/layer_redundancy/code/env.sh queue_phase1
cd $W/code
set -o pipefail
LK=/opt/pretrain_next/.epode_gpu_lock
flock $LK $PY diag_layers.py --out $W/results/diag_smoke.pt --docs 4 --seq 512 --domains edu_en,code_py,chat_plain > $W/logs/diag_smoke.log 2>&1 || { echo SMOKE_FAIL; tail -20 $W/logs/diag_smoke.log; exit 1; }
grep -E "sanity|DONE" $W/logs/diag_smoke.log
$PY analyze_diag.py $W/results/diag_smoke.pt --figs $W/figs/smoke --csv $W/results/smoke --tag smoke > $W/logs/analyze_smoke.log 2>&1 || { echo ANALYZE_SMOKE_FAIL; tail -20 $W/logs/analyze_smoke.log; }
flock $LK $PY diag_layers.py --out $W/results/diag_x24q.pt --docs 64 --seq 2048 > $W/logs/diag_x24q.log 2>&1 || { echo DIAG_FAIL; tail -20 $W/logs/diag_x24q.log; exit 1; }
grep -E "sanity|DONE" $W/logs/diag_x24q.log
$PY analyze_diag.py $W/results/diag_x24q.pt --figs $W/figs --csv $W/results > $W/logs/analyze_x24q.log 2>&1 || { echo ANALYZE_FAIL; tail -20 $W/logs/analyze_x24q.log; }
flock $LK $PY weight_sim.py --out $W/results/weight_sim.json > $W/logs/weight_sim.log 2>&1 || { echo WSIM_FAIL; tail -20 $W/logs/weight_sim.log; }
./run_ablate.sh $W/results/ablate_single.jsonl $(ls $W/code/variants/single_*.json)
echo QUEUE_PHASE1_DONE
