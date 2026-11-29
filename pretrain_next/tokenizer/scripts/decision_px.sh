#!/bin/bash
# DECISION (b): two C proxies (GPU0, GPU1) + their held-out BPB, inside one GPU-lock hold (<=25 min).
# usage: decision_px.sh RUN1 NAME1 CFG1 [RUN2 NAME2 CFG2 [RUN3 .. [RUN4 ..]]]  (jobs 1,3 on GPU0; 2,4 on GPU1: 2 per GPU like the px runs)      (NAME = cache/lm name, CFG = decision/configs basename)
set -u
T=/opt/pretrain_next/tokenizer; DD=$T/decision; mkdir -p $DD/runs $DD/logs $T/results
PY=/opt/omni-tide-20261102/.venv/bin/python; R=/opt/keyframe-v12-20261106; W=/opt/pretrain_next/epic15a19_20261129
export PYTHONPATH=$T/scripts:$W/code:/opt/pretrain_next/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4 KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_OPT17=2 KF_GUARD=5 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KF_PROFILE_AT=0 KF_REQUIRE_CHAT=0 KF_VAL_EVERY=0 KF_MON_EVERY=0 \
  TORCHINDUCTOR_CACHE_DIR=$DD/.inductor TRITON_CACHE_DIR=$DD/.triton
one() { # RUN NAME CFG GPU CORES
  local RUN=$1 N=$2 CFG=$DD/configs/$3.json G=$4 CO=$5
  local ROWS=$(( $(stat -c %s $DD/reels/$N/lm/part.u32) / 4 / 4097 )); local ST=$(( ROWS / 16 )); local DEC=$(( ST / 5 ))
  echo "$(date -u +%FT%TZ) $RUN rows=$ROWS steps=$ST decay=$DEC" >> $DD/logs/$RUN.log
  CUDA_VISIBLE_DEVICES=$G timeout 1320 taskset -c $CO $PY $T/scripts/decision_train.py --out $DD/runs/$RUN --reels $DD/reels/$N --mix lm=1 --cfg $CFG \
    --steps $ST --decay-steps $DEC --stop-step $ST --micro 8 --accum 2 --lr 1.5e-3 --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 200 \
    --save-every 100000 --seed 17 --share-gpu >> $DD/logs/$RUN.log 2>&1
  echo "TRAIN_EXIT rc=$? $(date -u +%FT%TZ)" >> $DD/logs/$RUN.log
  CUDA_VISIBLE_DEVICES=$G timeout 300 taskset -c $CO $PY $T/scripts/decision_eval.py $N $DD/runs/$RUN $CFG $T/results/decision_px_$RUN.json >> $DD/logs/$RUN.log 2>&1
  echo "EVAL_EXIT rc=$? $(date -u +%FT%TZ)" >> $DD/logs/$RUN.log
}
flock -o /opt/pretrain_next/.gpu_lock bash -c "$(declare -f one); $(declare -p PY T DD R W 2>/dev/null)
  echo \"\$(date -u +%FT%TZ) got-lock [tokenizer decision px] $*\"
  one $1 $2 $3 0 64-79,192-207 & ${4:+one $4 $5 $6 1 96-111,224-239 &} ${7:+one $7 $8 $9 0 80-95,208-223 &} ${10:+one ${10} ${11} ${12} 1 112-127,240-255 &} wait
  echo \"\$(date -u +%FT%TZ) release [tokenizer decision px]\""
