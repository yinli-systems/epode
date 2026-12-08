#!/bin/bash
# epic15a19 proxy run = copy of /opt/pretrain_next/arch/run_proxy2.sh (same data mix, same trainer + Tier-0 monitor patch), outputs in our dir.
# usage: run_proxy.sh NAME GPU CFG LR STEPS DECAY STOP [VAR=VAL ...]   (called inside the GPU lock by queue_px.sh)
set -u
NAME=$1 GPU=$2 CFG=$3 LR=$4 STEPS=$5 DECAY=$6 STOP=$7; shift 7
W=/opt/pretrain_next/epic15a19_20261129; R=/opt/keyframe-v12-20261106; mkdir -p $W/logs $W/runs
OUT=$W/runs/$NAME; mkdir -p $OUT
PY=/opt/omni-tide-20261102/.venv/bin/python
MIX_DEFAULT="fwedu13=.09,dclm16f=.12,cosmo13=.008,cc_top=.015,stem_crawl=.01,swallow_code=.04,code=.03,infimath13=.03,zh_edu=.02,edu_zh=.01"
export PYTHONPATH=$W/code:/opt/pretrain_next/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 \
       MKL_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4 \
       KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_OPT17=2 KF_GUARD=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       KF_PROFILE_AT=0 KF_REQUIRE_CHAT=0 KF_VAL_EVERY=${KF_VAL_EVERY:-200} KF_VAL_DOCS=${KF_VAL_DOCS:-100} KF_MON_EVERY=${KF_MON_EVERY:-200} \
       TORCHINDUCTOR_CACHE_DIR=$W/.inductor_px TRITON_CACHE_DIR=$W/.triton_px CUDA_VISIBLE_DEVICES=$GPU
MIX=$MIX_DEFAULT
for kv in "$@"; do case "$kv" in MIX=*) MIX=${kv#MIX=};; *) export "$kv";; esac; done
RES=""; ls $OUT/step_*.pt >/dev/null 2>&1 && RES=--resume
cd $R
echo "EPIC15A19 proxy $NAME gpu=$GPU cores=${CORES} cfg=$CFG lr=$LR steps=$STEPS decay=$DECAY stop=$STOP extra=$* $(date -u +%FT%TZ)" >> $W/logs/$NAME.log
taskset -c ${CORES} $PY $W/code/train_text13_arch.py --out $OUT --reels /opt/pretrain_next/arch/data/sub65 --mix "$MIX" --cfg $CFG --steps $STEPS --decay-steps $DECAY --stop-step $STOP \
  --micro ${KF_MICRO:-32} --accum ${KF_ACCUM:-2} --lr $LR --emb-lr ${KF_EMB_LR:-3e-4} --router-bias-lr 3e-3 --warmup ${KF_WARMUP:-200} \
  --save-every ${KF_SAVE_EVERY:-1000} --seed ${KF_SEED:-17} --share-gpu $RES >> $W/logs/$NAME.log 2>&1
echo "PX_EXIT $NAME rc=$? $(date -u +%FT%TZ)" >> $W/logs/$NAME.log
