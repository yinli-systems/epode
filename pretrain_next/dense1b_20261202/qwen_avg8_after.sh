#!/bin/bash
# qwen_avg8_after.sh: Qwen2.5-0.5B through the same avg8 harness (lm-eval 0.4.13, 0-shot, full sets) as the 1B dense and Prelude, on GPU1
# once our own full_eval chain there is done ("ours mbpp3" in progress.log).
D=/opt/pretrain_next/dense1b_20261202; O=$D/full_eval
until grep -q "ours mbpp3" $O/progress.log; do sleep 30; done
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR=/opt/cache/triton
cd /opt/tmp; PY=/opt/omni-tide-20261102/.venv/bin/python
CUDA_VISIBLE_DEVICES=1 $PY /opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py /opt/omni-tide-20261102/.venv/lib/python3.12/site-packages/lm_eval/__main__.py \
  --model hf --model_args pretrained=/opt/pretrain_next/evalsci/models/Qwen2.5-0.5B,dtype=bfloat16 \
  --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq --batch_size 32 --output_path $O/qwen25_0.5B_avg8 > $O/qwen25_0.5B_avg8.log 2>&1
echo "$(date -u +%T) qwen avg8 rc=$?" >> $O/progress.log
