#!/bin/bash
# deepopt chain v2: route unit test -> A1 (+profiler windows) -> B1 (+same windows; numerics gate = B1 steps 1..30 vs A1 and
# vs own120_C_m12_tm) -> B2 -> A2, all 120 steps. The profiler windows (steps 20-21 GPU only, 25-26 CPU+GPU) lie before the
# stable window (tok_s windows logged at steps 40..120 = steps 31..120) and the trainer restarts its tok_s clock after them.
# Every job goes through gpu_job.sh / gpu_run.sh (lock, yield to any waiting non-deepopt job, retry if the GPU is busy).
# usage: chain_abba2.sh TAG "B_VARS"
set -u
D=/opt/pretrain_next/epic15a19_20261129/deepopt; cd $D
TAG=$1; BV=$2
SCHED=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
AV="KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=/opt/pretrain_next/epic15a19_20261129/results/tilemap_c/SELECTED_MAP_C.json"
PV="DEEPOPT_PROFILE=20:2:gpu,25:2:cpu"
REF=/opt/pretrain_next/epic15a19_20261129/runs/own120_C_m12_tm
echo "CHAIN2_BEGIN $TAG $(date -u +%FT%TZ) B_VARS=$BV"
[ "${SKIP_UNIT:-0}" = 1 ] || bash tools/gpu_run.sh dp_unit_route2 240 env CUDA_VISIBLE_DEVICES=0 TRITON_CACHE_DIR=$D/code_owner/cache/triton_unit TORCHINDUCTOR_CACHE_DIR=$D/code_owner/cache/inductor_unit /opt/te-venv/bin/python tools/test_route_gpu.py
[ "${SKIP_UNIT:-0}" = 1 ] || grep -q '"all_exact": true' logs/dp_unit_route2.log || { echo "ROUTE_UNIT_FAILED $(date -u +%FT%TZ)"; exit 2; }
P=dp120_${TAG}
bash tools/gpu_job.sh ${P}_A1 120 1500 $AV $PV;      echo "A1 done $(date -u +%FT%TZ)"
bash tools/gpu_job.sh ${P}_B1 120 1800 $AV $BV $PV;  echo "B1 done $(date -u +%FT%TZ)"
python3 tools/compare_deep.py $REF runs/${P}_A1 runs/${P}_B1 > results/gate_${TAG}_vs_own120tm.json
python3 tools/compare_deep.py runs/${P}_A1 runs/${P}_B1 > results/gate_${TAG}_vs_A1.json
python3 -c "import json,sys; d=json.load(open('results/gate_${TAG}_vs_own120tm.json'))['runs']; r=d['runs/${P}_B1']; print('B1 gate', r['gate_1_30'], 'skipped', r['skipped_steps'], 'stable', r['stable_40_120'], 'peak', r['peak_gib']); sys.exit(0 if r['numerics_passed'] else 3)" || { echo "GATE_FAILED $(date -u +%FT%TZ)"; exit 3; }
echo "GATE_PASSED $(date -u +%FT%TZ)"
bash tools/gpu_job.sh ${P}_B2 120 1800 $AV $BV;      echo "B2 done $(date -u +%FT%TZ)"
bash tools/gpu_job.sh ${P}_A2 120 1500 $AV;          echo "A2 done $(date -u +%FT%TZ)"
python3 tools/compare_deep.py runs/${P}_A1 runs/${P}_A1 runs/${P}_B1 runs/${P}_B2 runs/${P}_A2 > results/abba120_${TAG}.json
echo "CHAIN2_END $TAG $(date -u +%FT%TZ)"
