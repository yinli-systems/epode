#!/bin/bash
# 2026-11-19,. Early anneal of stable3 from step 8,000 to 11,000 (3,000 steps, ~3.1B tokens) on pod M.
# Why: val BPB flat at 0.737 from 6,000 to 8,000 and the 2,000-step means flat (a6000 69.23 / a8000 68.93 avg8) at LR ~3.7e-4.
# Schedule (verified with omni_lr_schedule.lr_factor + train_text13 anneal()): KF_STEPS 11000, KF_DECAY_STEPS 3000, so the
# decay starts at 8,000; KF_ANNEAL_TO = the old schedule's LR at 8,000 (3.7022388e-4) keeps the LR continuous; then linear
# to a tenth (3.71e-5 at 10,999; embedding 3e-4 -> 3e-5, flat 1.2e-4 -> 1.2e-5). KF_STOP 11000 (the stable branch stops
# at END otherwise). Mix v12 unchanged (its decay mix is the stable mix: no style drift from a mix switch, the v10d lesson).
# GPU shared with frame-studio / anatomy -> KF_MICRO 8 + --share-gpu (accum 32, same 1.05M tok/step).
# Rollback: runs7b/stable3_8000/step_0008000.pt (hard link, full state) resumes the stable phase with launch_stable3.sh.
set -u
R=/opt/keyframe-v12-20261106; cd $R
OUT=runs7b/stable3; mkdir -p $OUT logs
export KF_SOLO=1 KF_WORKER=1 KF_OUT=$OUT KF_STEPS=11000 KF_DECAY_STEPS=3000 KF_STOP=11000 KF_LR=4e-4 KF_FLAT_LR=1.2e-4 \
       KF_ANNEAL_START=2000 KF_ANNEAL_TO=3.7022388e-4 KF_PROFILE_AT=0 \
       KF_MIX_ENV=$R/runs7b/stable3cfg/mix7b65_v12.env KF_REELS=$R/runs7b/stable3cfg/reels_v12 KF_SAVE_EVERY=1000 KF_OPT17=2 KF_VAL_EVERY=500 KF_VAL_DOCS=150
exec bash runs17/stable3/launch_7b_x.sh stable ${KF_MICRO:-8} >> logs/stable3.log 2>&1
