#!/bin/bash
# comparison phase 2 during L2 training (~16 GB headroom): our models + Verse 1B, sequential at low util; judges for all after L2.
set -u; source /opt/saga_loop/code/env.sh; cd $L
until [ $(grep -c "TRAIN_START l2_64k" /workspace/saga_loop/LOG.md) -ge 2 ]; do sleep 30; done; sleep 420
for q in qwen3_0.6b qwen3_1.7b qwen3_4b_inst; do mv -f /opt/chat17/chat_eval/cmp_$q.jsonl /opt/chat17/chat_eval/cmp_$q.t07.jsonl 2>/dev/null; done
bash $L/code/cmp_one.sh qwen3_0.6b /opt/train-cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca hf 0.05 33792 > $L/logs/cmp_q06b.log 2>&1
bash $L/code/cmp_one.sh qwen3_1.7b /opt/saga_loop/models/qwen3-1.7b hf 0.06 33792 > $L/logs/cmp_q17b.log 2>&1
bash $L/code/cmp_one.sh qwen3_4b_inst /opt/frame-studio/models/qwen3-4b-instruct hf 0.065 33792 > $L/logs/cmp_q4b.log 2>&1
W=$(head -1 $L/logs/best_final.txt | cut -d' ' -f1); logmd "CMP phase2 (during L2): verse_1b, saga_r1_lc, saga_$W"
bash $L/code/cmp_one.sh verse_1b /workspace/epode_hf/release_1121/verse epode 0.055 4096 > $L/logs/cmp_verse.log 2>&1
bash $L/code/cmp_one.sh saga_r1_lc $L/hfx/r1_lc epode 0.06 33792 > $L/logs/cmp_r1.log 2>&1
bash $L/code/cmp_one.sh saga_$W $L/hfx/$W epode 0.06 33792 > $L/logs/cmp_w.log 2>&1
python3 $L/code/cmp_summ.py > $L/cmp/summary.txt; logmd "CMP_CORE $(tr '\n' ' ' < $L/cmp/summary.txt | cut -c1-2500)"
until grep -q "L2_DONE" /workspace/saga_loop/LOG.md; do sleep 60; done
for N in qwen3_0.6b qwen3_1.7b qwen3_4b_inst verse_1b saga_r1_lc saga_$W; do
  [ -f /opt/chat17/chat_eval/judge2_cmp_$N.json ] || retry $PY_VLLM $L/code/judge.py cmp_$N 0.30 > $L/cmp/$N/judge2.log 2>&1
  [ -f /opt/chat17/chat_eval/judge3_cmp_$N.json ] || retry $PY_VLLM $L/code/judge3.py cmp_$N 0.30 > $L/cmp/$N/judge3.log 2>&1
done
python3 $L/code/cmp_summ.py > $L/cmp/summary.txt; logmd "CMP_FINAL $(tr '\n' ' ' < $L/cmp/summary.txt | cut -c1-2500)"
