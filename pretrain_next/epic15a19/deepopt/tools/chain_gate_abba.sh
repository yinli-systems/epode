#!/bin/bash
# deepopt chain (after the flagship queue master_seq7 has ended): route unit test -> candidate 30-step numerics gate with
# profiler windows -> if the gate passes (compare_deep.py vs own120_C_m12_tm, steps 1..30) -> 120-step A1 B1 B2 A2.
# usage: chain_gate_abba.sh TAG "B_VARS"
set -u
D=/opt/pretrain_next/epic15a19_20261129/deepopt; cd $D
TAG=$1; BV=$2
SCHED=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
AV="KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=/opt/pretrain_next/epic15a19_20261129/results/tilemap_c/SELECTED_MAP_C.json"
echo "CHAIN_BEGIN $TAG $(date -u +%FT%TZ)"
until grep -q SEQ7_END /opt/pretrain_next/epic15a19_20261129/logs/master_seq7.log 2>/dev/null || [ "${DP_NO_WAIT:-0}" = 1 ]; do sleep 30; done
echo "seq7 ended $(date -u +%FT%TZ)"
bash tools/gpu_run.sh dp_unit_route2 240 env CUDA_VISIBLE_DEVICES=0 TRITON_CACHE_DIR=$D/code_owner/cache/triton_unit TORCHINDUCTOR_CACHE_DIR=$D/code_owner/cache/inductor_unit /opt/te-venv/bin/python tools/test_route_gpu.py
grep -q '"all_exact": true' logs/dp_unit_route2.log || { echo "route unit test failed $(date -u +%FT%TZ)"; exit 2; }
G=dp_gate_${TAG}
bash tools/gpu_job.sh $G 30 1500 $AV $BV DEEPOPT_PROFILE=20:2:gpu,25:2:cpu
python3 tools/compare_deep.py /opt/pretrain_next/epic15a19_20261129/runs/own120_C_m12_tm runs/$G > results/gate_${TAG}.json
python3 -c "import json,sys; d=json.load(open('results/gate_${TAG}.json'))['runs']; r=list(d.values())[0]; print('gate', r['gate_1_30'], r['skipped_steps'], r['tok_s_windows'], r['peak_gib']); sys.exit(0 if r['numerics_passed'] else 3)" || { echo "GATE_FAILED $(date -u +%FT%TZ)"; exit 3; }
echo "GATE_PASSED $(date -u +%FT%TZ)"
DP_NO_WAIT=1 bash tools/abba120.sh $TAG "$BV"
echo "CHAIN_END $TAG $(date -u +%FT%TZ)"
