#!/bin/bash
# served quality (gsm8k_cot 8-shot, humaneval 0-shot through each server) for ours / vLLM x BF16 / FP8 on x15m; the first
# attempt (17:32-18:00) failed: lm-eval API client needed tenacity in /opt/vllm-venv. Runs after the step-18000 scoring.
F=/opt/t18/fm; export CK=/opt/ev41/ckpt/x15m.f16.pt PY=/opt/ev/venv/bin/python VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0
say() { echo "$(date -u +%T) QUAL $*"; }
until grep -q SCORE18_DONE /opt/ev41/run.log 2>/dev/null; do sleep 60; done
for j in "ours bf16" "ours fp8" "vllm bf16" "vllm fp8"; do
  set -- $j; name=q_${1}_${2}
  bash $F/lockrun_v3.sh $F/rv/$name.log $F/port11/fm_job22_quality.sh $1 $2 quality
  say "$name: $(grep -a -E "FM22 .*(up=|quality|control)" $F/rv/$name.log | cut -c1-260 | tr "\n" " ")"
done
say QUAL_DONE
