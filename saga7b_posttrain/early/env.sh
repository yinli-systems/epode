export ROOT=/opt/keyframe-v12-20261106 CHAT=/opt/keyframe-v12-20261106/runs17/chat
export HERE=$CHAT/saga_deep L=/opt/saga_loop
export PY_TRAIN=/opt/omni-tide-20261102/.venv/bin/python PY_VLLM=/opt/vllm-venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$ROOT:$CHAT:$HERE:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export FASTMC_ENGINE=/opt/t18ev/fused VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 VLLM_USE_DEEP_GEMM=0
export TEACHER=/opt/saga_chat/models/qwen3_30b_fp8 RM=/opt/saga_chat/models/Skywork-Reward-V2-Llama-3.1-8B
logmd(){ echo "$(date -u +%m-%d_%H:%M) $*" >> /workspace/saga_loop/LOG.md; }
# block until N GiB free (never touches other processes)
waitvram(){ while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $(( $1 * 1024 )) ]; do sleep 20; done; }
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
# retry a command up to 3x (vLLM engines that start concurrently can fail memory profiling)
retry(){ for i in 1 2 3; do "$@" && return 0; echo "RETRY $i: $*" >&2; sleep $((60 + RANDOM % 60)); done; return 1; }
# wait for an exact marker line ("<ts> MARKER ...") logged AFTER this call (prevents false triggers from notes / stale lines)
waitmark(){ local S=$(date -u +%m-%d_%H:%M); until awk -v s="$S" -v m="$1" '$1>=s && $2==m{f=1} END{exit !f}' /workspace/saga_loop/LOG.md; do sleep 30; done; }
# 2026-11-26: CMMLU (haonan-li/cmmlu) and other script-based eval datasets need this with datasets 3.6; without it the
# cmmlu,ceval-valid spec crashes fulleval7b and gen/summary.json (GSM8K, HumanEval, MBPP, MATH) is never written.
export HF_DATASETS_TRUST_REMOTE_CODE=1
