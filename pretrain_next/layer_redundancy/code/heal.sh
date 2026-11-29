#!/bin/bash
# KD healing of a compressed x24q on the original 7B pipeline: train_text13 (copy: train_text13_heal.py), the 7B stable mix KF_MIX of
# mix7b.env on the 65K reels /opt/data17/sub65 (same reels as saga_expand20b / expert_transplant), production switches (fused SwiGLU,
# bf16 residual, perf17, spike guard 5), held-out BPB every VAL steps and at step 0 (KF_VAL protocol, 13-gram-overlapping docs
# reported separately as clean BPB). Teacher = x24q, loss = KD_ALPHA * KL + (1 - KD_ALPHA) * CE.
# usage: heal.sh NAME STUDENT.pt LR STEPS [extra trainer args...]    env: VAL (50) CKL (0) EMBLR (0 = embedding frozen) ALPHA (1.0)
#        TRAIN_ONLY (regexes; default all)   -> run dir $W/runs/NAME, final bf16 model $W/ckpt/NAME_final.pt
source /opt/pretrain_next/layer_redundancy/code/env.sh heal "$@"
NAME=$1; STU=$2; LR=$3; STEPS=$4; shift 4
cd $R; ulimit -n 524288; . $R/mix7b.env
export KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_VAL_EVERY=${VAL:-50} KF_TWIN_EVERY=0
export KF_VAL_EXCLUDE=$W/results/heldout_overlap_v2.json
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
OUT=$W/runs/$NAME; [ -e $OUT ] && { echo "exists: $OUT"; exit 1; }
DECAY=$(( STEPS / 5 ))
C="--out $OUT --reels /opt/data17/sub65 --cfg /opt/saga_import/x24q/cfg.json --steps $STEPS --micro ${MICRO:-4} --accum ${ACCUM:-16} --lr $LR --warmup ${WU:-30} --decay-steps $DECAY --router-bias-lr 1e-3 --seed 17 --no-save --share-gpu"
C="$C --student $STU --teacher $X24Q --kd-alpha ${ALPHA:-1.0} --ckpt-layers ${CKL:-0} --emb-lr ${EMBLR:-0} --save-final $W/ckpt/${NAME}_final.pt"
[ -n "${TRAIN_ONLY:-}" ] && C="$C --train-only $TRAIN_ONLY"
echo "CMD $PY $W/code/train_text13_heal.py $C $*"
exec $PY $W/code/train_text13_heal.py $C "$@" --mix "$KF_MIX"
