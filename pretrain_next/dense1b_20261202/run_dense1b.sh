#!/bin/bash
# 1B dense 数据质量代理：2×B300 单机 DDP（torchrun），train_dense1b.py = train_text13.py + apply_ddp.py。
# 用法：run_dense1b.sh 名字 步数 micro accum [KEY=VAL ...]（LR EMB_LR WARMUP DECAY SAVE_EVERY FP8 NOSAVE RESUME 及 KF_* 开关）
R=/opt/keyframe-v12-20261106; D=/opt/pretrain_next/dense1b_20261202; cd $R; ulimit -n 524288
NAME=$1; STEPS=$2; MICRO=$3; ACC=$4; shift 4; for kv in "$@"; do export "$kv"; done
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_CACHE_DIR=$D/.ind
export KF_FUSED_SWIGLU=${KF_FUSED_SWIGLU-1} KF_BF16_RESID=${KF_BF16_RESID-1} KF_PERF17=${KF_PERF17-1}
MIX=$(cat ${MIXFILE:-$D/mix_dense1b.txt}); OUT=$D/runs/$NAME; mkdir -p $OUT
/opt/omni-tide-20261102/.venv/bin/torchrun --standalone --nproc_per_node=2 $D/train_dense1b.py --out $OUT --reels ${REELS:-/opt/fd1t/reels_s1} \
  --mix "$MIX" --cfg ${CFG:-$D/cfg_dense1b.json} --steps $STEPS --micro $MICRO --accum $ACC --lr ${LR:-1.2e-3} --emb-lr ${EMB_LR:-3e-4} \
  --warmup ${WARMUP:-500} --decay-steps ${DECAY:-$((STEPS/5))} --save-every ${SAVE_EVERY:-1000} --seed ${SEED:-20261202} --share-gpu \
  ${FP8:+--fp8 $FP8} ${NOSAVE:+--no-save} ${RESUME:+--resume} ${INIT:+--init $INIT} >> $OUT/train.log 2>&1
echo "RC=$? $NAME $(date -u +%T)" >> $OUT/train.log
