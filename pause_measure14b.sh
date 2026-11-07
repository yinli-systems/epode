#!/bin/bash
# Second measurement pause, at the step-2000 checkpoint, then resume the 1B automatically.
#   A: torch.profiler over steps 2004-2007 (file limit raised: the first try died of "Too many open files"),
#      then synchronized data/forward/backward/optimizer timings for steps 2009-2013. Copies only, no DiLoCo, no saves.
#   B: throughput at micro 32/40/48 with the expandable-segments allocator (micro 40 and 48 ran out of memory without it).
# usage: pause_measure14b.sh <A|B> <worker id>
ME=$1; W=$2; S=2000; R=/opt/keyframe-v12-20261106; cd $R
ulimit -n 524288
CK=runs14/1b/step_000${S}.pt
until [ -s $CK ] && [ -s runs14/1b_outer_state/state_w${W}_s0000${S}.pt ]; do sleep 15; done
sleep 30
pkill -f go14_1b.sh; pkill -9 -f 'python train_text13.py'; sleep 5
echo "PAUSED $(date -u +%H:%M:%S) step$S sha=$(sha256sum $CK | cut -c1-16)"
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor14 OMP_NUM_THREADS=8
. ./v14_1b_mix.env; PY=/opt/omni-tide-20261102/.venv/bin/python
if [ "$ME" = A ]; then
  rm -rf runs14/prof2; mkdir -p runs14/prof2; ln $CK runs14/prof2/ 2>/dev/null || cp $CK runs14/prof2/
  KF_PROFILE_AT=$((S + 4)) KF_TIMING_AT=$((S + 9)) timeout 1500 $PY train_text13.py --reels $R/reels_1b --cfg $R/kf14_A_cfg.json --steps 24000 --micro 32 --accum 8 \
    --lr 1.5e-3 --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 1000 --decay-steps 4800 --mix "$($PY mix13.py $R/reels_1b "$KF_MIX")" --resume \
    --stop-step $((S + 14)) --out runs14/prof2 --no-save > runs14/prof2/profile.log 2>&1
  echo "PROFILE_DONE rc $? $(date -u +%H:%M:%S)"
else
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash bench14.sh "kf14_A_cfg.json:32:- kf14_A_cfg.json:40:- kf14_A_cfg.json:48:-" > runs14/bench_micro2.log 2>&1
  grep BENCH runs14/bench_micro2.log; echo "BENCH_MICRO_DONE $(date -u +%H:%M:%S)"
fi
until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 5; done
setsid nohup bash go14_1b.sh $W > logs/go14_1b_w${W}_r3.log 2>&1 < /dev/null &
echo "RESUMED $(date -u +%H:%M:%S)"
