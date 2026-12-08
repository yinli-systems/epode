#!/bin/bash
# zh_kb_ckpt.sh STEP：CMMLU + C-Eval(valid) 0-shot 全量（和其它模型同口径）跑在 main1b 的 step_STEP.pt 上，GPU1 与训练共用
D=/opt/pretrain_next/dense1b_20261202; S=$(printf %07d $1); mkdir -p $D/eval_ckpts $D/zh
C=$D/eval_ckpts/step_$S.pt; [ -f $C ] || ln $D/runs/main1b/step_$S.pt $C
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$D/hfshim:/opt/pretrain_next/evalsci/models/verse_base:/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace:/opt/pretrain_next/evalsci/nlu_bench/clue_tasks
cd /opt/keyframe-v12-20261106
CUDA_VISIBLE_DEVICES=1 /opt/omni-tide-20261102/.venv/bin/python /opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py $D/zh_eval_kb.py \
  $C $D/cfg_dense1b.json $D/zh/kb_step_$S.json cmmlu,ceval-valid > $D/zh/kb_step_$S.log 2>&1
echo "RC=$?" >> $D/zh/kb_step_$S.log
