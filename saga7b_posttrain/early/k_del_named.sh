#!/bin/bash
# Deletion of the checkpoints named on 2026-11-25 ~21:55 UTC (: m1, m2, r10, r11, r12, r13, r16, r23, r5, r6, l2_64k
# steps 400 / 800, K1 steps 6000 / 10000, chat_v1, saga_chat dpo2 / sft2, deep_frontier_v2). Regular files are removed from pod M.
# Files already offloaded (symlink to a verified /workspace copy) are left as they are. Partial /workspace copies (.part) of
# these files are removed. Eval summaries, logs and every other file stay.
source /opt/saga_loop/code/env.sh
R=/opt/saga_loop/runs; K=/opt/keyframe-v12-20261106; W=/workspace/saga_loop/old_ckpt
B=$(df -BG --output=avail /opt | tail -1 | tr -dc 0-9); del=0; lnk=0
for F in $R/m1/step_000001.pt $R/m2/step_000001.pt $R/r10_cpt32/step_000420.pt $R/r11_chat/step_000200.pt $R/r12_fix/step_000110.pt \
         $R/r13_fix/step_000130.pt $R/r16_sem/step_000180.pt $R/r23_sft/step_000600.pt $R/r5_sft/step_000250.pt $R/r6_dpo/step_000046.pt \
         $R/l2_64k/step_000400.pt $R/l2_64k/step_000800.pt $R/k1_know/step_006000.pt $R/k1_know/step_010000.pt \
         $K/runs_pt/chat_v1/final.pt $K/runs_pt/chat_v1/post_s000847.pt /opt/saga_chat/runs/dpo2/step_000050.pt \
         /opt/saga_chat/runs/sft2_lr1e-4/step_000180.pt /opt/saga_deep_p2/runs/deep_frontier_v2/step_000160.pt \
         /opt/saga_deep_p2/runs/deep_sft2_init.pt /opt/saga_chat/hfx/dpo2/model-*.safetensors /opt/saga_chat/hfx/sft2_lr1e-4/model-*.safetensors \
         /opt/saga_deep_p2/hfx/deep_frontier_v2/model-*.safetensors; do
  rm -f "$W$F.part"
  if [ -L "$F" ]; then lnk=$((lnk + 1)); elif [ -f "$F" ]; then rm -f "$F" && del=$((del + 1)); fi
done
A=$(df -BG --output=avail /opt | tail -1 | tr -dc 0-9)
logmd "CLEANUP (named: m1 m2 r10 r11 r12 r13 r16 r23 r5 r6, l2_64k 400/800, K1 6000/10000, chat_v1, saga_chat dpo2/sft2, deep_frontier_v2): deleted $del files from pod M, $lnk already on /workspace kept as symlinks; /opt free ${B}G -> ${A}G"
echo "deleted=$del already_offloaded=$lnk free ${B}G -> ${A}G"
