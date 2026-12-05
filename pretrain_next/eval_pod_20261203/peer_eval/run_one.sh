#!/bin/bash
# run_one.sh NAME MODEL_DIR OUT_DIR [GROUPS] [LIMIT]  (peer-eval pod; 2026-12-05): run_model.py (all lm-eval groups: the eval pod's
# standard set + extras) with the forced local caches and the Triton MoE backend (the FlashInfer fused-MoE JIT for sm_103 needs 15+ min
# of nvcc on this pod's ~14 CPU cores), then the BPB measurements (bpb_vllm.py: Paloma, main_v2, fresh, reference answers) in the same
# GPU share, skipped when OUT_DIR/bpb.json exists.
source /opt/peer_eval/env.sh
export UEVAL_LOG="$3/ueval_items.jsonl"   # 12-05: UEval per-item log-likelihoods (utils_ueval.py) for calibrated scores
export VLLM_EXTRA='{"moe_backend": "triton", "max_num_seqs": 512, "max_num_batched_tokens": 16384}'
/opt/peer_eval/venv/bin/python /opt/peer_eval/run_model.py "$@"
rc=$?
# 12-05: up to 3 attempts (a vLLM start can fail its memory-profiling check when another engine exits at the same moment)
for t in 1 2 3; do
  { [ -n "${5:-}" ] || [ -s "$3/bpb.json" ]; } && break
  [ $t -gt 1 ] && { echo "BPB_RETRY $t"; sleep 30; }
  /opt/peer_eval/venv/bin/python /opt/peer_eval/bpb_vllm.py "$1" "$2" "$3/bpb.json"
done
exit $rc
