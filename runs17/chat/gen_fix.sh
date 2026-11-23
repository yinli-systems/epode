#!/bin/bash
# 2026-11-22 15:40: vLLM on sm_120 needs VLLM_USE_FLASHINFER_MOE_FP16/FP8=0 (FlashInfer CUTLASS MoE JIT needs CUDA >= 12.9);
# suite_small's gen queue and the parallel IFEval failed without it. Rerun both with the fix, in parallel with the HF queues.
# usage: gen_fix.sh [NAME=canto_v2] [EXPORT_DIR=/opt/chat17/hfx/canto_v2] [CHAT=1: also IFEval with the chat template]
N=${1:-canto_v2}; C=/opt/chat17; R=/opt/keyframe-v12-20261106; X=${2:-$C/hfx/canto_v2}; O=$C/eval/$N; CHAT=${3:-1}
export HF_HOME=/opt/hf17 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false \
       VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 PYTHONPATH=$C/vplug:/opt/t18/mathlibs
L=$C/logs/stage_canto_v2.log
cd $R
if [ "$CHAT" = 1 ]; then
  ( $C/vllm/bin/python -m lm_eval --model vllm \
      --model_args "pretrained=$X,dtype=bfloat16,gpu_memory_utilization=0.22,seed=1234,max_model_len=4096,attention_backend=TRITON_ATTN" \
      --tasks ifeval --apply_chat_template --batch_size auto --seed 1234 --log_samples --output_path $C/eval/${N}_ifeval > $C/logs/ifeval_$N.log 2>&1
    echo "$(date -u +%T) CANTO2 IFEval $N: $(grep -E '(prompt_level|inst_level)_(strict|loose)_acc' $C/logs/ifeval_$N.log | grep -v stderr | tr -s ' ' | cut -c1-90 | tr '\n' ' ')" >> $L ) &
  sleep 90
fi
rm -rf $O/gen; mkdir -p $O/gen
$C/vllm/bin/python -m lm_eval --model vllm \
  --model_args "pretrained=$X,dtype=bfloat16,gpu_memory_utilization=0.25,seed=1234,add_bos_token=True,max_model_len=4096,attention_backend=TRITON_ATTN" \
  --tasks gsm8k_cot,humaneval,humaneval_plus,mbpp,mbpp_plus,bbh_cot_fewshot,minerva_math --include_path $R/evals17/tasks --batch_size auto \
  --confirm_run_unsafe_code --seed 1234 --log_samples --output_path $O/gen/out > $O/gen_fix.log 2>&1
echo "$(date -u +%T) CANTO2 gen $N (base prompts): $(grep -E '^\|(gsm8k_cot|humaneval|humaneval_plus|mbpp|mbpp_plus|bbh_cot_fewshot|minerva_math) ' $O/gen_fix.log | tr -s ' ' | cut -c1-90 | tr '\n' ' ')" >> $L
wait
