#!/bin/bash
# One transplant-probe run: train_text13_transplant.py on the original 7B stable mix (mix7b.env KF_MIX) over /opt/data17/sub65,
# production switches (fused SwiGLU, bf16 residual, perf17, spike guard 5), held-out BPB (tok/heldout, 7 domains x 150 docs, plus
# clean BPB without the 124 docs that overlap the reels) at step 0 and every VAL steps. Same as saga_expand20b/code/train_probe.sh
# except: --transplant ARM, x24q fully frozen (router balancing bias frozen too: --router-bias-lr 0), only the branch trains.
# usage: train_arm.sh NAME ARM.pt LR STEPS SEED [extra trainer args]
#   LR: NorMuon LR of W_in / W_out (gate rows: LR/10 AdamW); FLAT_LR (env, default 1e-2): AdamW LR of alpha and b_in
# env: MICRO (4) ACCUM (16) VAL (40) WU (10) FLAT_LR CKL (0) SAVE=1
source /opt/pretrain_next/expert_transplant/code/env.sh train "$@"
NAME=$1; ARM=$2; LR=$3; STEPS=$4; SEED=$5; shift 5
cd $R; ulimit -n 524288; . $R/mix7b.env
export KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_VAL_EVERY=${VAL:-40} KF_TWIN_EVERY=0
export KF_VAL_EXCLUDE=$XW/results/heldout_overlap_v2.json
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_CACHE_DIR=$W/.inductor
OUT=$W/runs/$NAME; [ -e $OUT ] && { echo "exists: $OUT"; exit 1; }
DECAY=$(( STEPS / 5 ))
C="--out $OUT --reels /opt/data17/sub65 --cfg /opt/saga_import/x24q/cfg.json --steps $STEPS --micro ${MICRO:-4} --accum ${ACCUM:-16} --lr $LR --warmup ${WU:-10} --decay-steps $DECAY --router-bias-lr 0 --seed $SEED --no-save --transplant $ARM --ckpt-layers ${CKL:-0} --emb-lr 0 --flat-lr ${FLAT_LR:-1e-2}"
[ -n "${SAVE:-}" ] && C="$C --save-final $W/ckpt/${NAME}_branch.pt"
mkdir -p $W/ckpt
echo "CMD $PY $W/code/train_text13_transplant.py $C $*"
exec $PY $W/code/train_text13_transplant.py $C "$@" --mix "$KF_MIX"
