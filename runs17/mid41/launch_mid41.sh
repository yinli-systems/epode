#!/bin/bash
# mid41: long Dolmino-style mid-training of Saga 7B (plan 2026-11-20, reports/improve_plan_1120.md).
# Start: full stable3 training state at step 8,000 (hard link runs7b/stable3_8000/step_0008000.pt -> runs7b/mid41).
# Schedule: KF_STEPS 8000+D, KF_DECAY_STEPS D: LR continuous at 3.7022e-4 (KF_ANNEAL_TO = the stable3 LR at 8,000,
# verified for the stable3 anneal) then linear to a tenth at the end; mix runs7b/mid41cfg/mix_mid41.env (KF_MIX = decay mix).
# GPU shared with frame-studio -> micro 8 + --share-gpu by default (KF_MICRO=16 KF_EXTRA= when the GPU is ours alone).
set -u
R=/opt/keyframe-v12-20261106; cd $R
OUT=runs7b/mid41; mkdir -p $OUT logs
[ -e $OUT/step_0008000.pt ] || [ -n "$(ls $OUT/step_*.pt 2>/dev/null)" ] || ln $R/runs7b/stable3_8000/step_0008000.pt $OUT/step_0008000.pt
D=${MID41_D:-19000}; S=$((8000 + D))
export KF_SOLO=1 KF_WORKER=1 KF_OUT=$OUT KF_STEPS=$S KF_DECAY_STEPS=$D KF_STOP=$S KF_LR=4e-4 KF_FLAT_LR=1.2e-4 \
       KF_ANNEAL_START=2000 KF_ANNEAL_TO=3.7022388e-4 KF_PROFILE_AT=0 \
       KF_MIX_ENV=$R/runs7b/mid41cfg/mix_mid41.env KF_REELS=$R/runs7b/mid41cfg/reels_mid41 KF_SAVE_EVERY=1000 KF_OPT17=2 KF_VAL_EVERY=500 KF_VAL_DOCS=150
export KF_EXTRA=${KF_EXTRA---share-gpu}
exec bash runs17/stable3/launch_7b_x.sh stable ${KF_MICRO:-8} >> logs/mid41.log 2>&1
