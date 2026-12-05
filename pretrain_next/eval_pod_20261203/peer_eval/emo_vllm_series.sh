#!/bin/bash
# emo_vllm_series.sh (peer-eval pod; 2026-12-05 ~21:50 Dubai). "emo就测试一下退火前退火后和130b吧 ... 我需要你做到极致的
# 速度，深度极致". EMO checkpoints on vLLM nightly (Transformers backend + fused Triton MoE) instead of the HF path (7-10 requests/s):
#   Emo_1b14b_1T (EMO main, 1T + 50B anneal), StdMoE_1b14b_1T_Preanneal (1T, before anneal), StdMoE_1b14b_1T (same run after the 50B
#   anneal), StdMoE_1b14b_130B (130B). Dropped: Emo_1b14b_130B, StdMoE_1b14b_1T_EmoAnnealed. Full suite (all 23 groups) + BPB, all four
#   in parallel, each started through the gate (gated_run.sh: one start at a time, waits for NEED GB free).
cd /opt/peer_eval
U=${GPU_UTIL:-0.13}; NEED=${NEED:-40}
for m in allenai__Emo_1b14b_1T allenai__StdMoE_1b14b_1T_Preanneal allenai__StdMoE_1b14b_1T allenai__StdMoE_1b14b_130B; do
  echo "$(date -u +%T) queue $m on vLLM nightly Transformers backend (share $U)" >> logs/ckpt_series.log
  GPU_UTIL=$U setsid nohup bash gated_run.sh $NEED $m logs/run_vn_$m.log bash run_one_vn_tf.sh peer_$m models/$m results/$m all > /dev/null 2>&1 < /dev/null &
  sleep 2
done
