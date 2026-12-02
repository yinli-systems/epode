#!/bin/bash
# full_eval_retry.sh (18:35Z): re-run what failed in full_eval_run.sh once both chains are done:
#  ours MMLU 5-shot OOM'd at memory fraction 0.3 / batch 32 -> 0.85 / batch 16 (GPU1 is ours alone);  GSM8K was run offline but only the hub
#  cache has it -> online. Prelude / Qwen GSM8K online on GPU0 meanwhile.
D=/opt/pretrain_next/dense1b_20261202; O=$D/full_eval; C=$D/eval_ckpts/cont_step_0005050.pt
until grep -q ALL_DONE $O/progress.log; do sleep 30; done
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false HF_ALLOW_CODE_EVAL=1
export PYTHONPATH=$D/hfshim:/opt/pretrain_next/evalsci/models/verse_base:/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
PY=/opt/omni-tide-20261102/.venv/bin/python; R=/opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py; LE=/opt/omni-tide-20261102/.venv/lib/python3.12/site-packages/lm_eval/__main__.py
say(){ echo "$(date -u +%T) $*" >> $O/progress.log; }
( cd /opt/keyframe-v12-20261106; export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 FE_MEMFRAC=0.85 FE_BATCH=16
  CUDA_VISIBLE_DEVICES=1 $PY $R $D/full_eval.py $C $D/cfg_dense1b.json $O/ours_mmlu5.json mmlu 5 > $O/ours_mmlu5.log 2>&1; say "retry ours mmlu5 rc=$?"
  export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0
  CUDA_VISIBLE_DEVICES=1 $PY $R $D/full_eval.py $C $D/cfg_dense1b.json $O/ours_gsm8k5.json gsm8k 5 > $O/ours_gsm8k5.log 2>&1; say "retry ours gsm8k5 rc=$?" ) &
( cd /opt/tmp; export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0; M=/opt/pretrain_next/evalsci/models
  for x in "prelude1b:$M/Prelude-1B-Base" "qwen25_0.5B:$M/Qwen2.5-0.5B"; do n=${x%%:*}; p=${x#*:}
    grep -q "$n gsm8k5 rc=0" $O/progress.log && continue
    CUDA_VISIBLE_DEVICES=0 $PY $R $LE --model hf --model_args pretrained=$p,dtype=bfloat16 --tasks gsm8k --num_fewshot 5 --batch_size 32 \
      --output_path $O/${n}_gsm8k5 > $O/${n}_gsm8k5.log 2>&1; say "retry $n gsm8k5 rc=$?"; done ) &
wait; say "RETRY_DONE"
