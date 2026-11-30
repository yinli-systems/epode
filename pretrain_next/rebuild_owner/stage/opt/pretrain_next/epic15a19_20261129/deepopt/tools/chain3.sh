#!/bin/bash
# deepopt chain 3: symmetric order A1 (dp120_c2_A1, 18:06) B1 | C1 D1 D2 C2 | B2 A2, all 120 steps, so linear
# drift (thermal / power state) cancels for every pairwise comparison. Gate (steps 1..30 vs own120_C_m12_tm and vs A1) on the
# first run of each new config (C1, D1: profiler windows at steps 20-21 / 25-26, before the stable window).
#   B = BIDIR + NCCL Simple/64ch + FUSED_TQ + FORK + ROUTE           (chain2_c2)
#   C = B + RPOST + ATTN                                              (router post fusion, attention post-projection fusion)
#   D = (C if C passed, else B) + HEAD + micro 14 schedule (14 x 18 + 2 x 2 rows) + tile map with the micro-14 keys
set -u
D=/opt/pretrain_next/epic15a19_20261129/deepopt; cd $D
TAG=c3; P=dp120_$TAG; A1REF=runs/dp120_c2_A1
SCHED=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
SCHED14=14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,2,2
MAPC=/opt/pretrain_next/epic15a19_20261129/results/tilemap_c/SELECTED_MAP_C.json
MAP14=$D/results/SELECTED_MAP_C_ALL_extreme.json
AV="KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=$MAPC"
BV="DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=64 NCCL_MAX_NCHANNELS=64 DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1"
CV="$BV DEEPOPT_RPOST=1 DEEPOPT_ATTN=1"
PV="DEEPOPT_PROFILE=20:2:gpu,25:2:cpu"
REF=/opt/pretrain_next/epic15a19_20261129/runs/own120_C_m12_tm
gate() {  # RUN -> 0 if steps 1..30 pass vs REF
  python3 tools/compare_deep.py $REF runs/$1 > results/gate_${1}_vs_own120tm.json 2>/dev/null
  python3 tools/compare_deep.py $A1REF runs/$1 > results/gate_${1}_vs_A1.json 2>/dev/null
  python3 -c "import json,sys; r=json.load(open('results/gate_${1}_vs_own120tm.json'))['runs']['runs/$1']; print('gate $1', r['gate_1_30'], 'skipped', r['skipped_steps'], 'stable', r['stable_40_120'], 'peak', r['peak_gib']); sys.exit(0 if r['numerics_passed'] and r['stable_40_120']['n'] == 9 else 3)"
}
echo "CHAIN3_BEGIN $(date -u +%FT%TZ)"
bash tools/gpu_job.sh ${P}_B1 120 1800 $AV $BV $PV; echo "B1 done $(date -u +%FT%TZ)"
if gate ${P}_B1; then echo "B_GATE_PASSED"; else echo "B_GATE_FAILED"; exit 4; fi
bash tools/gpu_job.sh ${P}_C1 120 1800 $AV $CV $PV; echo "C1 done $(date -u +%FT%TZ)"
if gate ${P}_C1; then echo "C_GATE_PASSED"; DBASE="$CV"; CPASS=1; else echo "C_GATE_FAILED"; DBASE="$BV"; CPASS=0; fi
DV="KF_MICRO_SCHEDULE=$SCHED14 EPIC15A19_C_TILEMAP=$MAP14 $DBASE DEEPOPT_HEAD=1"
bash tools/gpu_job.sh ${P}_D1 120 1800 $DV $PV; echo "D1 done $(date -u +%FT%TZ)"
if gate ${P}_D1; then echo "D_GATE_PASSED"; DPASS=1; else echo "D_GATE_FAILED"; DPASS=0; fi
[ $DPASS = 1 ] && { bash tools/gpu_job.sh ${P}_D2 120 1800 $DV; echo "D2 done $(date -u +%FT%TZ)"; }
[ $CPASS = 1 ] && { bash tools/gpu_job.sh ${P}_C2 120 1800 $AV $CV; echo "C2 done $(date -u +%FT%TZ)"; }
bash tools/gpu_job.sh ${P}_B2 120 1800 $AV $BV; echo "B2 done $(date -u +%FT%TZ)"
bash tools/gpu_job.sh ${P}_A2 120 1500 $AV; echo "A2 done $(date -u +%FT%TZ)"
python3 tools/compare_deep.py $A1REF $A1REF runs/${P}_B1 runs/${P}_C1 runs/${P}_D1 runs/${P}_D2 runs/${P}_C2 runs/${P}_B2 runs/${P}_A2 > results/abba120_${TAG}_all.json 2>&1
echo "CHAIN3_END $(date -u +%FT%TZ)"
