#!/bin/bash
# Continued pretraining of Saga 7B on one worker (pod M); approved 2026-11-17.
# Why: the decay was started early at step 35,500 (about half of the planned 150B tokens); the gaps to the 7B tier are
# HellaSwag / PIQA / MMLU, which grow with tokens seen, not with mid-training data.
# Plan: resume the full training state stable_35500 (weights + optimizer) and continue the original stable schedule of
# run18_v11.sh: LR 1.0e-3 annealing linearly from step 26,000 to 6e-4 at the decay start 57,200 (KF_STEPS 71,500 with
# the default 20% decay), mix v11 (runs17/stable2/mix_v11.py: audited v10d shares, code27_kod dropped, general web up, mid39 sets one pass). One worker = 1.05M tokens/step,
# ~10 s/step: 21,700 steps to 57,200 are ~2.5 days and ~23B tokens. Then the decay (launch_7b.sh decay with a decay mix)
# and a mid-training round as mid39, then the final model = pre-mid model 1/2 + mid average 1/2 (the mid39 lesson).
# Checkpoints every 1,000 steps; keep7b.py backs up every 5,000th to /workspace and keeps the newest 3 locally.
# Planned addition after approval: Nemotron-CC v2.1 high-quality web (allowed by the user; needs the user's HF token on M
# and a decontaminated build) as a new domain at a mix switch, for HellaSwag / PIQA.
# usage: bash runs17/stable2/run_stable2.sh (supervisor)
set -u
R=/opt/keyframe-v12-20261106; cd $R
OUT=runs7b/stable2; mkdir -p $OUT logs
[ -e $OUT/step_0035500.pt ] || ln $R/runs7b/stable_35500/step_0035500.pt $OUT/step_0035500.pt   # hard link: no copy, original kept
pgrep -f "train_text13.py" >/dev/null && { echo "a trainer is already running"; exit 1; }
export KF_SOLO=1 KF_WORKER=1 KF_OUT=$OUT KF_STEPS=71500 KF_LR=1.0e-3 KF_FLAT_LR=3e-4 KF_ANNEAL_START=26000 KF_ANNEAL_TO=6e-4 \
       KF_MIX_ENV=$R/runs7b/stable2cfg/mix7b65_v11.env KF_REELS=$R/runs7b/stable2cfg/reels_v11 KF_SAVE_EVERY=1000 KF_OPT17=2 KF_VAL_EVERY=500 KF_VAL_DOCS=150
exec bash launch_7b.sh stable >> logs/stable2.log 2>&1
