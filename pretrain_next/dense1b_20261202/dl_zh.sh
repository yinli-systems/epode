#!/bin/bash
D=/opt/pretrain_next/dense1b_20261202
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_HUB_ENABLE_HF_TRANSFER=0 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false
cd /opt/tmp; nice -n 10 /opt/omni-tide-20261102/.venv/bin/python $D/dl_zh_bench.py > $D/zh/dl.log 2>&1
