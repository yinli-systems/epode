#!/bin/bash
# ab_test.sh: stock vs fast loglikelihood on the same items
# (OLMoE-1B-7B, avg8 + MMLU 5-shot, the first 40 docs of every task); scores must match before the fast path is used for the full runs.
source /opt/peer_eval/env.sh
export VLLM_EXTRA='{"moe_backend": "triton", "max_num_seqs": 512, "max_num_batched_tokens": 16384}'
M=/opt/peer_eval/models/allenai__OLMoE-1B-7B-0924
for mode in 0 1; do
  t0=$(date +%s)
  FASTLL=$mode GPU_UTIL=0.5 /opt/peer_eval/venv/bin/python /opt/peer_eval/run_model.py ab_$mode $M /opt/peer_eval/results/ab_$mode avg8,mmlu5 40 > /opt/peer_eval/logs/ab_$mode.log 2>&1
  echo "mode $mode rc=$? $(( $(date +%s) - t0 )) s"
done
echo AB_DONE
