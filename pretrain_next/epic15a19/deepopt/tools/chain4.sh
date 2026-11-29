#!/bin/bash
# deepopt chain 4 (after chain3_c3): F1 E1 F2 A3, 120 steps each.
#   F = C + RESADD (residual + routed + shared in one graph) + RLIN (router backward reuses h_experts)
#   E = F + TE spec with o in full MXFP8 (precision-class change: o's dgrad / wgrad BF16 -> MXFP8; informational, needs sign-off)
set -u
D=/opt/pretrain_next/epic15a19_20261129/deepopt; cd $D
TAG=c3; P=dp120_$TAG; A1REF=runs/dp120_c2_A1
SCHED=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
MAPC=/opt/pretrain_next/epic15a19_20261129/results/tilemap_c/SELECTED_MAP_C.json
AV="KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=$MAPC"
BV="DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=64 NCCL_MAX_NCHANNELS=64 DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1"
CV="$BV DEEPOPT_RPOST=1 DEEPOPT_ATTN=1"
FV="$CV DEEPOPT_RESADD=1 DEEPOPT_RLIN=1"
EV="$FV DEEPOPT_TE_SPEC_OK=1 KF_TE_SPEC=qg=mxfp8,kv=bf16,o=mxfp8,sw13=mxfp8,sw2=mxfp8_fwd,dw13=mxfp8,dw2=mxfp8"
PV="DEEPOPT_PROFILE=20:2:gpu,25:2:cpu"
REF=/opt/pretrain_next/epic15a19_20261129/runs/own120_C_m12_tm
gate() {
  python3 tools/compare_deep.py $REF runs/$1 > results/gate_${1}_vs_own120tm.json 2>/dev/null
  python3 tools/compare_deep.py $A1REF runs/$1 > results/gate_${1}_vs_A1.json 2>/dev/null
  python3 -c "import json,sys; r=json.load(open('results/gate_${1}_vs_own120tm.json'))['runs']['runs/$1']; print('gate $1', r['gate_1_30'], 'skipped', r['skipped_steps'], 'stable', r['stable_40_120'], 'peak', r['peak_gib']); sys.exit(0 if r['numerics_passed'] and r['stable_40_120']['n'] == 9 else 3)"
}
echo "CHAIN4_BEGIN $(date -u +%FT%TZ)"
until grep -q CHAIN3_END logs/chain3_c3.log 2>/dev/null; do sleep 30; done
cp code_owner/deepopt_fork.py code_owner/deepopt_fork.C.py; cp staging/deepopt_fork.py code_owner/deepopt_fork.py   # F code (RESADD / RLIN switches; same B/C paths)
echo "deployed F fork $(sha256sum code_owner/deepopt_fork.py | cut -c1-16) $(date -u +%FT%TZ)"
bash tools/gpu_job.sh ${P}_F1 120 1800 $AV $FV $PV; echo "F1 done $(date -u +%FT%TZ)"
if gate ${P}_F1; then echo "F_GATE_PASSED"; FPASS=1; else echo "F_GATE_FAILED"; FPASS=0; fi
if [ $FPASS = 1 ]; then XV="$EV"; else XV="$CV DEEPOPT_TE_SPEC_OK=1 KF_TE_SPEC=qg=mxfp8,kv=bf16,o=mxfp8,sw13=mxfp8,sw2=mxfp8_fwd,dw13=mxfp8,dw2=mxfp8"; fi
bash tools/gpu_job.sh ${P}_E1 120 1800 $AV $XV $PV; echo "E1 done $(date -u +%FT%TZ)"
gate ${P}_E1 && echo "E_GATE_PASSED" || echo "E_GATE_FAILED"
[ $FPASS = 1 ] && { bash tools/gpu_job.sh ${P}_F2 120 1800 $AV $FV; echo "F2 done $(date -u +%FT%TZ)"; }
bash tools/gpu_job.sh ${P}_A3 120 1500 $AV; echo "A3 done $(date -u +%FT%TZ)"
python3 tools/compare_deep.py $A1REF $A1REF runs/${P}_B1 runs/${P}_C1 runs/${P}_D1 runs/${P}_D2 runs/${P}_C2 runs/${P}_B2 runs/${P}_A2 runs/${P}_F1 runs/${P}_E1 runs/${P}_F2 runs/${P}_A3 > results/abba120_all_final.json 2>&1
echo "CHAIN4_END $(date -u +%FT%TZ)"
