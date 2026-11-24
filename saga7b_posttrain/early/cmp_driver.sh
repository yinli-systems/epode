#!/bin/bash
set -u; source /opt/saga_loop/code/env.sh; cd $L; mkdir -p $L/cmp
Q06=/opt/train-cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca; Q4=/opt/frame-studio/models/qwen3-4b-instruct
# phase 1: small public models in the R12-training window (~20 GB free)
until grep -q "TRAIN_START r12_fix" /workspace/saga_loop/LOG.md; do sleep 30; done; sleep 240
logmd "CMP phase1 start (qwen3-0.6b, qwen3-4b-instruct-2507) during R12 training"
bash $L/code/cmp_one.sh qwen3_0.6b $Q06 hf 0.05 33792 > $L/logs/cmp_q06.log 2>&1
bash $L/code/cmp_one.sh qwen3_4b_inst $Q4 hf 0.065 33792 > $L/logs/cmp_q4.log 2>&1
python3 $L/code/cmp_summ.py >> $L/logs/cmp_summary.log; logmd "CMP phase1 done"
# phase 2: our models + Verse 1B + judges once the GPU is free (after final ranking + bench)
until grep -q "FINAL_DRIVER_DONE" /workspace/saga_loop/LOG.md; do sleep 30; done
W=$(head -1 $L/logs/best_final.txt | cut -d' ' -f1)
bash $L/code/cmp_one.sh verse_1b /workspace/epode_hf/release_1121/verse epode 0.12 4096 > $L/logs/cmp_verse.log 2>&1 &
sleep 120; bash $L/code/cmp_one.sh saga_r1_lc $L/hfx/r1_lc epode 0.12 33792 > $L/logs/cmp_r1.log 2>&1 &
sleep 120; bash $L/code/cmp_one.sh saga_$W $L/hfx/$W epode 0.12 33792 > $L/logs/cmp_w.log 2>&1 &
wait
for N in qwen3_0.6b qwen3_4b_inst verse_1b saga_r1_lc saga_$W; do
  [ -f /opt/chat17/chat_eval/judge2_cmp_$N.json ] || retry $PY_VLLM $L/code/judge.py cmp_$N 0.30 > $L/cmp/$N/judge2.log 2>&1
  [ -f /opt/chat17/chat_eval/judge3_cmp_$N.json ] || retry $PY_VLLM $L/code/judge3.py cmp_$N 0.30 > $L/cmp/$N/judge3.log 2>&1
done
python3 $L/code/cmp_summ.py > $L/cmp/summary.txt; logmd "CMP_DONE $(tr '\n' ' ' < $L/cmp/summary.txt | cut -c1-1500)"
