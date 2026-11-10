#!/bin/bash
# Kernel work in the step-1000 pause (both pods; GPU free). A: GEMM ceiling + expert-GEMM options (kern/gemm17.py).
# B: compile-mode A/B on a 6-layer slice of the real 7B config (bench_moe7b.py), default vs max-autotune.
R=/opt/keyframe-v12-20261106; cd $R; W=$1; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=$R:$R/kern:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1
until grep -q PAUSED runs17/restart1000.log; do sleep 15; done
mkdir -p runs17/pause
if [ $W = 1 ]; then
  $PY kern/gemm17.py --out runs17/pause/gemm17_A.json > runs17/pause/gemm17_A.log 2>&1
else
  TORCHINDUCTOR_CACHE_DIR=$R/.ind_pause_def $PY bench_moe7b.py --cfg kf7b65_cfg.json --shapes 44x1024x4 --micro 16 --layers 6 --steps 10 --out runs17/pause/bench_default.json > runs17/pause/bench_default.log 2>&1
  KF_COMPILE_MODE=max-autotune-no-cudagraphs TORCHINDUCTOR_CACHE_DIR=$R/.ind_pause_mat $PY bench_moe7b.py --cfg kf7b65_cfg.json --shapes 44x1024x4 --micro 16 --layers 6 --steps 10 --out runs17/pause/bench_autotune.json > runs17/pause/bench_autotune.log 2>&1
fi
echo PAUSE_BENCH_DONE
