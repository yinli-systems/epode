#!/bin/bash
# Format-data ablation arm B (2026-11-23, approved): same as runs17/mid41/launch_mid41_fast.sh (Mid-2 = arm A) except the
# mix (runs7b/mid41B_cfg/mix_mid41B.env, answer-format domains removed) and the stop step: steps 8,000 -> 15,000 (7.3B
# tokens), compared with arm A's step-15,000 checkpoint (m41s15000). Same start state, LR schedule (KF_STEPS 27,000,
# decay 19,000, anneal), seed and reels. Only the final checkpoint is saved (disk on M).
set -u
R=/opt/keyframe-v12-20261106; cd $R
OUT=runs7b/mid41B; mkdir -p $OUT logs
[ -e $OUT/step_0008000.pt ] || [ -n "$(ls $OUT/step_*.pt 2>/dev/null)" ] || ln $R/runs7b/stable3_8000/step_0008000.pt $OUT/step_0008000.pt
PROFILE=/opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
. $PROFILE || exit 2
D=19000; S=$((8000 + D))
export KF_SOLO=1 KF_WORKER=1 KF_OUT=$OUT KF_STEPS=$S KF_DECAY_STEPS=$D KF_STOP=15000 KF_LR=4e-4 KF_FLAT_LR=1.2e-4 \
       KF_ANNEAL_START=2000 KF_ANNEAL_TO=3.7022388e-4 \
       KF_MIX_ENV=$R/runs7b/mid41B_cfg/mix_mid41B.env KF_REELS=$R/runs7b/mid41cfg/reels_mid41 KF_SAVE_EVERY=100000 KF_VAL_EVERY=500 KF_NO_KEEPER=1
unset KF_EXTRA
exec bash runs17/mid41/launch_7b_fast.sh stable 16 >> logs/mid41B.log 2>&1
