#!/bin/bash
# eval_ckpt.sh STEP：把 main1b 的 step_STEP.pt 复制一份（防止被保留循环删掉）后用 main_v2 打分（GPU1，和训练共用，bf16 约 3 GB）
D=/opt/pretrain_next/dense1b_20261202; V=/opt/pretrain_next/evalsci/valsuite; S=$(printf %07d $1)
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/ds \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv HF_HUB_OFFLINE=1
mkdir -p $V/main_v2_scores; C=${CKPT:-$D/runs/main1b/step_$S.pt}
export PYTHONPATH=/opt/pretrain_next/dense1b_20261202/hfshim:/opt/pretrain_next/evalsci/models/verse_base:/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
PY=${PY:-/opt/omni-tide-20261102/.venv/bin/python}; name=${NAMEP:-dense1b_s}$1
CUDA_VISIBLE_DEVICES=1 $PY $V/main_eval/run_sdp_safe.py $V/score_valsuite.py --suite $V/main_v2 --out $V/main_v2_scores/$name.json \
  --epode-ckpt $C --epode-cfg $D/cfg_dense1b.json --blocks lm --max-len 2048 > $V/main_v2_scores/$name.log 2>&1
echo "RC=$?" >> $V/main_v2_scores/$name.log
$PY $V/main_eval/main_bpb.py $V/main_v2/manifest.json $V/main_v2_scores/$name.json > $V/main_v2_scores/$name.main.json 2>&1
