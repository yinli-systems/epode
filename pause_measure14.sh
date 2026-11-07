#!/bin/bash
# Pause the 1B at its step-1000 checkpoint (with that round's DiLoCo state) and measure, on copies only:
#   A: a 4-step torch.profiler capture resumed from the checkpoint (no DiLoCo, no saves)
#   B: throughput at micro 40 and 48 (240 rows per step) against micro 32
# usage: pause_measure14.sh <A|B> <worker id>
ME=$1; W=$2; R=/opt/keyframe-v12-20261106; cd $R
until [ -s runs14/1b/step_0001000.pt ] && [ -s runs14/1b_outer_state/state_w${W}_s00001000.pt ]; do sleep 15; done
sleep 30
pkill -f go14_1b.sh; pkill -9 -f 'python train_text13.py'; sleep 5
echo "PAUSED $(date -u +%H:%M:%S) step1000 sha=$(sha256sum runs14/1b/step_0001000.pt | cut -c1-16)"
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor14 OMP_NUM_THREADS=8
. ./v14_1b_mix.env; PY=/opt/omni-tide-20261102/.venv/bin/python
if [ "$ME" = A ]; then
  rm -rf runs14/prof; mkdir -p runs14/prof; cp runs14/1b/step_0001000.pt runs14/prof/
  KF_PROFILE_AT=1004 timeout 1200 $PY train_text13.py --reels $R/reels_1b --cfg $R/kf14_A_cfg.json --steps 24000 --micro 32 --accum 8 --lr 1.5e-3 --emb-lr 3e-4 \
    --router-bias-lr 3e-3 --warmup 1000 --decay-steps 4800 --mix "$($PY mix13.py $R/reels_1b "$KF_MIX")" --resume --stop-step 1010 --out runs14/prof --no-save > runs14/prof/profile.log 2>&1
  echo "PROFILE_DONE $(date -u +%H:%M:%S)"
else
  bash bench14.sh "kf14_A_cfg.json:32:- kf14_A_cfg.json:40:- kf14_A_cfg.json:48:-" > runs14/bench_micro.log 2>&1
  grep BENCH runs14/bench_micro.log; echo "BENCH_MICRO_DONE $(date -u +%H:%M:%S)"
fi
