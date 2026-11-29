#!/bin/bash
# Short training probe on the original 7B pipeline: train_text13 (copy: train_text13_expand.py), the 7B stable mix KF_MIX of
# /opt/keyframe-v12-20261106/mix7b.env on the 65K reels /opt/data17/sub65 (the arch/proxy runs' reels), production switches
# (fused SwiGLU, bf16 residual, perf17, spike guard 5), held-out BPB on tok/heldout every KF_VAL_EVERY steps (and at step 0).
# usage: train_probe.sh NAME expand|control LR STEPS [WARMUP] [extra trainer args...]
#   expand : x24q -> design D (code/spec_D.json), only new tensors trained, LR = NorMuon LR of the new matrices (router: LR/10 AdamW)
#   control: x24q itself, all tensors trained (--init), LR = NorMuon LR of all matrices, emb LR = LR/10
# env: SPEC (spec_D.json) MICRO (4) ACCUM (16) CKL (activation-recompute layers, expand default 24) SAVE=1 (write final weights) VAL (100)
source /opt/pretrain_next/saga_expand20b/code/env.sh train "$@"
NAME=$1; MODE=$2; LR=$3; STEPS=$4; WU=${5:-20}; shift 5 2>/dev/null || shift $#
cd $R; ulimit -n 524288; . $R/mix7b.env
export KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_VAL_EVERY=${VAL:-100} KF_TWIN_EVERY=${TWIN:-50}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_CACHE_DIR=$W/.inductor
OUT=$W/runs/$NAME; [ -e $OUT ] && { echo "exists: $OUT"; exit 1; }
DECAY=$(( STEPS / 5 ))
C="--out $OUT --reels /opt/data17/sub65 --cfg /opt/saga_import/x24q/cfg.json --steps $STEPS --micro ${MICRO:-4} --accum ${ACCUM:-16} --lr $LR --warmup $WU --decay-steps $DECAY --router-bias-lr 1e-3 --seed 17 --no-save"
if [ "$MODE" = expand ]; then
  C="$C --expand $W/code/${SPEC:-spec_D.json} --ckpt-layers ${CKL:-24} --emb-lr 0"
  [ -n "${SAVE:-}" ] && C="$C --save-final $W/ckpt/${NAME}_delta.pt"
else
  C="$C --init /opt/saga_import/x24q/x24q.f16.pt --ckpt-layers ${CKL:-0} --emb-lr $(python3 -c "print($LR/10)")"
  [ -n "${SAVE:-}" ] && C="$C --save-final $W/ckpt/${NAME}_bf16.pt"
fi
mkdir -p $W/ckpt
echo "CMD $PY $W/code/train_text13_expand.py $C $*"
exec $PY $W/code/train_text13_expand.py $C "$@" --mix "$KF_MIX"
