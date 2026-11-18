#!/bin/bash
# Data v1 on the H200 pod, resumable end to end: (stage 0 controls + pools) -> trainer smoke on this GPU -> teacher
# generation (vLLM server, one conversation per task, saved as it finishes) -> verification -> SFT mix v1.
# Each step is skipped when its output exists, so rerunning this after a pod restart + restore.py continues.
C=/opt/chat17; RC=/opt/keyframe-v12-20261106/runs17/chat
L=$C/persist.list; add() { grep -qxF "$1" $L 2>/dev/null || echo "$1" >> $L; }
grep -q STAGE0_DONE $C/logs/stage0.log 2>/dev/null || bash $RC/stage0_data.sh > $C/logs/stage0.log 2>&1
grep -q STAGE0_DONE $C/logs/stage0.log || { echo STAGE1B_FAIL stage0; exit 1; }
grep -q SMOKE_SFT_DONE $C/logs/smoke_sft_h200.log 2>/dev/null || bash $RC/smoke_sft.sh > $C/logs/smoke_sft_h200.log 2>&1
add "tree $C/data/smoke"
CAPS="wc_en=24000,wc_zh=14000,oa=5887,mg_zh=10000,cq_zh=8000,emp_en=5300,emp_zh=7128,rw=3000,ident=336,math_t=34949,code_t=24000"
{ grep -q "TEACHER_DONE v1" $C/logs/teacher_v1.log 2>/dev/null && [ -s $C/data/gen/v1/verified.jsonl ]; } || bash $RC/run_teacher_srv.sh v1 "$CAPS" >> $C/logs/teacher_v1.log 2>&1
grep -q "TEACHER_DONE v1" $C/logs/teacher_v1.log && [ -s $C/data/gen/v1/verified.jsonl ] || { echo STAGE1B_FAIL teacher; exit 1; }
grep -q "BUILD_MIX_DONE" $C/logs/build_mix_v1.log 2>/dev/null || bash $RC/build_mix.sh v1 v1 > $C/logs/build_mix_v1.log 2>&1
grep -q BUILD_MIX_DONE $C/logs/build_mix_v1.log || { echo STAGE1B_FAIL mix; exit 1; }
add "tree $C/data/mix/v1"; add "file $C/data/replay/verse1b.u32"; add "file $C/data/replay/canto3b.u32"
add "file $C/data/replay/verse1b.u32.json"; add "file $C/data/replay/canto3b.u32.json"
echo STAGE1B_DONE
