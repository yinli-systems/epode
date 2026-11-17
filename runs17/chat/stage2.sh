#!/bin/bash
# Stage 2 (approved 2026-11-18): SFT learning-rate sweep on mix v1, one epoch per run, each followed by the full suite.
# Verse 1B: 5e-5 / 1e-4 / 2e-4 in parallel; then Canto 3.3B: 1e-4 / 2e-4 in parallel. Final runs are chosen from these.
C=/opt/chat17; RC=/opt/keyframe-v12-20261106/runs17/chat
until grep -q STAGE1_DONE $C/logs/stage1.log 2>/dev/null; do sleep 60; done
grep -q BUILD_MIX_DONE $C/logs/build_mix_v1.log || { echo "STAGE2_ABORT: mix v1 not built"; exit 1; }
for lr in 5e-5 1e-4 2e-4; do bash $RC/run_sft.sh v1_verse_lr$lr verse1b v1 1 $lr 16 4 > $C/logs/sft_v1_verse_lr$lr.log 2>&1 & sleep 90; done
wait
for lr in 1e-4 2e-4; do bash $RC/run_sft.sh v1_canto_lr$lr canto3b v1 1 $lr 8 8 > $C/logs/sft_v1_canto_lr$lr.log 2>&1 & sleep 90; done
wait
echo STAGE2_DONE; tail -6 $C/eval/summary.jsonl
