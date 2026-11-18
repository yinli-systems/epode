#!/bin/bash
# Continued pretraining of Saga 7B from the best model mxs (avg8 70.03) on one worker (pod M); 2026-11-17.
# Start: runs7b/stable3/step_0000000.pt from make_start.py (mxs weights; data positions and optimizer states of the
# pre-decay state stable_35500, so no row is read twice), resumed as step 0 of a new schedule:
#   36,000 steps x 1.05M tokens = 37.7B tokens (about 4.2 days at ~10 s/step)
#   LR: warmup 2,000 steps to 6e-4 (mxs is a decayed model: the decay ended at 8.8e-5 and the mid-training at 3e-4 showed
#   no forgetting; 6e-4 is the end value of the original stable phase), linear anneal to 4e-4 at step 28,800, then the
#   decay branch (20%) to a tenth; flat LR 1.8e-4 (same ratio as before)
#   mix v11 built for 28,800 steps (runs7b/stable3cfg/mix7b65_v11.env; runs17/stable2/mix_v11.py)
# Checkpoints every 1,000 steps; keep7b.py backs up every 5,000th to /workspace and keeps the newest 3 locally.
# After step 28,800: decay with a decay mix, then mid-training, final model = pre-mid 1/2 + mid mean 1/2.
# usage: bash runs17/stable3/run_stable3.sh (supervisor)
set -u
# 2026-11-18: LR peak 6e-4 -> 4e-4 from the step-4000 restart (val BPB kept rising after the peak: 0.7399 / 0.7410 / 0.7450 at 2000 / 2500 / 3000); anneal end 2.67e-4, flat 1.2e-4
# 2026-11-18: mix v12 (v11 x 0.85 + Nemotron-CC-v2.1 High-Quality nemohq40 0.15, 4.67B tokens, decon39) from the step-4000 restart
# 2026-11-18: M's GPU is shared with the frame-studio / FlashVSR services (~115 GB): KF_MICRO=8 (same 1.05M tokens per step via accum 32) and KF_EXTRA=--share-gpu
R=/opt/keyframe-v12-20261106; cd $R
OUT=runs7b/stable3; mkdir -p $OUT logs
ls $OUT/step_*.pt >/dev/null 2>&1 || { echo "no start checkpoint in $OUT"; exit 1; }
export KF_SOLO=1 KF_WORKER=1 KF_OUT=$OUT KF_STEPS=36000 KF_LR=4e-4 KF_FLAT_LR=1.2e-4 KF_ANNEAL_START=2000 KF_ANNEAL_TO=2.67e-4 KF_PROFILE_AT=0 \
       KF_MIX_ENV=$R/runs7b/stable3cfg/mix7b65_v12.env KF_REELS=$R/runs7b/stable3cfg/reels_v12 KF_SAVE_EVERY=1000 KF_OPT17=2 KF_VAL_EVERY=500 KF_VAL_DOCS=150
exec bash runs17/stable3/launch_7b_x.sh stable ${KF_MICRO:-16} >> logs/stable3.log 2>&1
