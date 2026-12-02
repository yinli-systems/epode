#!/bin/bash
# DROP only for Saga + Qwen; qwen25_0.5B already running under the old queue. GPU1, gpu lock.
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  CUDA_VISIBLE_DEVICES=1 TOKENIZERS_PARALLELISM=false HF_HUB_ENABLE_HF_TRANSFER=0
B=/opt/pretrain_next/evalsci/nlu_bench; M=/opt/pretrain_next/evalsci/models; PY=/opt/omni-tide-20261102/.venv/bin/python; L=$B/run_nlu.log
for mp in saga7b_base:$M/saga7b_base saga7b_mix07:/opt/saga_math/init/Saga-7B-Instruct_mix07 qwen25_1.5B:$M/Qwen2.5-1.5B qwen25_3B:$M/Qwen2.5-3B qwen25_7B:$M/Qwen2.5-7B; do
  n=${mp%%:*}; p=${mp#*:}; echo "$(date -u +%T) start drop $n" >> $L
  flock /opt/pretrain_next/.gpu_lock $PY $B/lmeval_sdp_safe.py --model hf --model_args pretrained=$p,dtype=bfloat16,trust_remote_code=True \
    --tasks drop --limit 500 --gen_kwargs max_new_tokens=32,do_sample=False --batch_size auto:4 --output_path $B/results/drop/$n > $B/logs/drop_$n.log 2>&1
  echo "$(date -u +%T) rc=$? drop $n" >> $L
done; echo DROP_SUBSET_DONE >> $L
