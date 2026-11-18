#!/bin/bash
# Stage 2 on the H200 pod (plan approved 2026-11-18): after mix v1 exists ->
#   1. base suites of both models on this GPU (same-hardware baselines for every comparison)
#   2. Canto 3.3B trainer smoke on the H200 (220 steps, micro 4 x accum 16; deferred from stage 1b)
#   3. SFT learning-rate sweep on mix v1, one epoch per run, sequential (one GPU), each followed by the full suite:
#      Verse 1B 5e-5 / 1e-4 / 2e-4 (micro 16 x 4), then Canto 3.3B 1e-4 / 2e-4 (micro 4 x 16; val loss rose after ~2 epochs in the smoke)
# Steps already done (SUITE_DONE / RUN_SFT_DONE in their logs) are skipped on a rerun.
C=/opt/chat17; RC=/opt/keyframe-v12-20261106/runs17/chat
until grep -q STAGE1B_DONE $C/logs/stage1b_r4.log 2>/dev/null; do grep -q STAGE1B_FAIL $C/logs/stage1b_r4.log 2>/dev/null && { echo STAGE2_ABORT stage1b failed; exit 1; }; sleep 60; done
grep -q BUILD_MIX_DONE $C/logs/build_mix_v1.log || { echo "STAGE2_ABORT: mix v1 not built"; exit 1; }
grep -q "SUITE_DONE verse1b_base_h200" $C/logs/base_h200.log 2>/dev/null || {
  bash $RC/suite_small.sh verse1b_base_h200 verse1b $C/weights/verse1b_mid15_2000.pt $C/hfx/verse1b_base > $C/logs/base_h200.log 2>&1; }
grep -q "SUITE_DONE canto3b_base_h200" $C/logs/base_h200.log || {
  bash $RC/suite_small.sh canto3b_base_h200 canto3b $C/weights/canto3b_soup_1000_2000.pt $C/hfx/canto3b_base >> $C/logs/base_h200.log 2>&1; }
grep -aE "SUITE_DONE" $C/logs/base_h200.log
if ! grep -q SMOKE_C_H200_DONE $C/logs/smoke_c_h200.log 2>/dev/null; then
  export PYTHONPATH=/opt/keyframe-v12-20261106:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=$C/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
  $C/venv/bin/python $RC/train_chat.py --kind canto3b --init $C/weights/canto3b_soup_1000_2000.pt --data $C/data/smoke/pack_canto3b --out $C/runs/smoke_c_h200 \
     --steps 220 --micro 4 --accum 16 --lr 1e-4 --warmup 20 --save-every 220 --val-every 50 > $C/logs/smoke_c_h200.log 2>&1 && echo SMOKE_C_H200_DONE >> $C/logs/smoke_c_h200.log
fi
grep -q SMOKE_C_H200_DONE $C/logs/smoke_c_h200.log || { echo STAGE2_ABORT canto smoke failed; tail -5 $C/logs/smoke_c_h200.log; exit 1; }
for lr in 1e-4 5e-5 2e-4; do n=v1_verse_lr$lr
  grep -q "RUN_SFT_DONE $n" $C/logs/sft_$n.log 2>/dev/null || bash $RC/run_sft.sh $n verse1b v1 1 $lr 16 4 > $C/logs/sft_$n.log 2>&1
  grep -aE "SFT |SUITE_DONE|RUN_SFT_DONE|Traceback" $C/logs/sft_$n.log | cut -c1-300
done
for lr in 1e-4 2e-4; do n=v1_canto_lr$lr
  grep -q "RUN_SFT_DONE $n" $C/logs/sft_$n.log 2>/dev/null || bash $RC/run_sft.sh $n canto3b v1 1 $lr 4 16 > $C/logs/sft_$n.log 2>&1
  grep -aE "SFT |SUITE_DONE|RUN_SFT_DONE|Traceback" $C/logs/sft_$n.log | cut -c1-300
done
echo STAGE2_DONE; tail -8 $C/eval/summary.jsonl
