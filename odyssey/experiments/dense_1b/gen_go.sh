#!/bin/bash
D=/opt/pretrain_next/dense1b_20261202
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv
export PYTHONPATH=$D/hfshim:/opt/pretrain_next/evalsci/models/verse_base:/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
cd /opt/keyframe-v12-20261106
CUDA_VISIBLE_DEVICES=1 /opt/omni-tide-20261102/.venv/bin/python /opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py $D/gen_samples.py \
  $D/eval_ckpts/step_0008600.pt $D/cfg_dense1b.json $D/samples_step8600.json > $D/samples_step8600.log 2>&1
echo "RC=$?" >> $D/samples_step8600.log
