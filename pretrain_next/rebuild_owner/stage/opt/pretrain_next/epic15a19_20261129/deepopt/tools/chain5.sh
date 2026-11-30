#!/bin/bash
# deepopt chain 5 (replaces the tail of chain4 after its E1): F2 G1 G2 A3, 120 steps each.
#   G = F + KF_GC_FREEZE=1 (inherited trainer switch: gc.freeze() + gc.disable() after setup, gc.collect() every 100 steps).
#   Reason: the 120-step logs show one slow step (+0.4..0.9 s) about every 15.5-16 steps in every config (A, B, C, F),
#   i.e. a step-periodic pause, the signature of Python's generation-2 collection over the large compiled-graph heap.
set -u
D=/opt/pretrain_next/epic15a19_20261129/deepopt; cd $D
TAG=c3; P=dp120_$TAG; A1REF=runs/dp120_c2_A1
SCHED=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
MAPC=/opt/pretrain_next/epic15a19_20261129/results/tilemap_c/SELECTED_MAP_C.json
AV="KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=$MAPC"
BV="DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=64 NCCL_MAX_NCHANNELS=64 DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1"
FV="$BV DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_RESADD=1 DEEPOPT_RLIN=1"
GV="$FV KF_GC_FREEZE=1"
PV="DEEPOPT_PROFILE=20:2:gpu,25:2:cpu"
REF=/opt/pretrain_next/epic15a19_20261129/runs/own120_C_m12_tm
gate() {
  python3 tools/compare_deep.py $REF runs/$1 > results/gate_${1}_vs_own120tm.json 2>/dev/null
  python3 tools/compare_deep.py $A1REF runs/$1 > results/gate_${1}_vs_A1.json 2>/dev/null
  python3 -c "import json,sys; r=json.load(open('results/gate_${1}_vs_own120tm.json'))['runs']['runs/$1']; print('gate $1', r['gate_1_30'], 'skipped', r['skipped_steps'], 'stable', r['stable_40_120'], 'peak', r['peak_gib']); sys.exit(0 if r['numerics_passed'] and r['stable_40_120']['n'] == 9 else 3)"
}
echo "CHAIN5_BEGIN $(date -u +%FT%TZ)"
until grep -q "${P}_E1 rc=" logs/chain4_$TAG.log 2>/dev/null; do sleep 20; done
sleep 5; gate ${P}_E1 && echo "E_GATE_PASSED" || echo "E_GATE_FAILED"
bash tools/gpu_job.sh ${P}_F2 120 1800 $AV $FV; echo "F2 done $(date -u +%FT%TZ)"
bash tools/gpu_job.sh ${P}_G1 120 1800 $AV $GV $PV; echo "G1 done $(date -u +%FT%TZ)"
gate ${P}_G1 && echo "G_GATE_PASSED" || echo "G_GATE_FAILED"
bash tools/gpu_job.sh ${P}_G2 120 1800 $AV $GV; echo "G2 done $(date -u +%FT%TZ)"
bash tools/gpu_job.sh ${P}_A3 120 1500 $AV; echo "A3 done $(date -u +%FT%TZ)"
echo "CHAIN5_END $(date -u +%FT%TZ)"
