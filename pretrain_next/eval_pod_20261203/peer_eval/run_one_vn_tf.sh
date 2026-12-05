#!/bin/bash
# run_one_vn_tf.sh NAME MODEL_DIR OUT_DIR [GROUPS] [LIMIT]  (peer-eval pod; 2026-12-05 ~21:50 Dubai, rev 22:35): run_one_vn.sh for
# models that vLLM nightly serves only through its Transformers backend (allenai EMO / StdMoE: remote code patched by patch_emo_tf5.py,
# tokenizer forced to tokenizer.json, experts on vLLM's fused Triton MoE). Same groups, same BPB step, same caches.
# 22:35: KV cache size fixed (6 GiB, kv_cache_memory_bytes) instead of profiled: the profiling counts the memory other processes on the
# GPU allocate meanwhile (the Ling-mini HF run moves by 15+ GB), which left "no memory for cache blocks" at shares 0.12-0.14.
# Up to 3 attempts of run_model.py when it exits non-zero (finished groups are skipped).
# 22:05: vLLM still checks free memory >= GPU_UTIL x total at start-up, and another job's next step (e.g. its BPB engine) can take the
# memory the gate saw free. GPU_UTIL 0.13 (~34.8 GiB; the fixed-KV engine uses ~34 GiB) and every attempt first waits (up to 40 min)
# for 38 GB free; 6 attempts.
source /opt/peer_eval/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 GPU_UTIL=0.13
free_gb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }
wait_free(){ for i in $(seq 1 120); do [ $(free_gb) -ge 38 ] && return 0; sleep 20; done; }
export UEVAL_LOG="$3/ueval_items.jsonl"
export VLLM_MAX_STOP_STRINGS=16
export VLLM_EXTRA='{"model_impl": "transformers", "moe_backend": "triton", "max_num_seqs": 256, "max_num_batched_tokens": 16384, "kv_cache_memory_bytes": 6442450944}'
export BPB_EXTRA='{"model_impl": "transformers", "kv_cache_memory_bytes": 6442450944}'
for t in 1 2 3 4 5 6; do
  wait_free
  /opt/peer_eval/venv_vn/bin/python /opt/peer_eval/run_model.py "$@"; rc=$?
  [ $rc = 0 ] && break
  echo "RUN_MODEL_RETRY after rc=$rc (attempt $t)"; sleep 45
done
for t in 1 2 3; do
  { [ -n "${5:-}" ] || [ -s "$3/bpb.json" ]; } && break
  [ $t -gt 1 ] && { echo "BPB_RETRY $t"; sleep 30; }
  wait_free
  /opt/peer_eval/venv_vn/bin/python /opt/peer_eval/bpb_vllm.py "$1" "$2" "$3/bpb.json"
done
exit $rc
