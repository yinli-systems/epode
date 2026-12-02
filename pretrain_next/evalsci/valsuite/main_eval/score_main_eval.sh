#!/bin/bash
# usage: score_main_eval.sh NAME HF_DIR [extra score_valsuite args]   (GPU1; caches forced to /opt)
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/ds \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv
mkdir -p $TMPDIR $XDG_CACHE_HOME; V=/opt/pretrain_next/evalsci/valsuite; OUT=$V/${SUITE:-main_v1}_scores; mkdir -p $OUT
PY=${PY:-/opt/te-venv/bin/python}; name=$1; hf=$2; shift 2
CUDA_VISIBLE_DEVICES=${GPU:-1} $PY $V/main_eval/run_sdp_safe.py $V/score_valsuite.py --suite $V/${SUITE:-main_v1} --out $OUT/$name.json --hf $hf --blocks lm --max-len 2048 "$@" > $OUT/$name.log 2>&1
$PY $V/main_eval/main_bpb.py $V/${SUITE:-main_v1}/manifest.json $OUT/$name.json | tee $OUT/$name.main.json
