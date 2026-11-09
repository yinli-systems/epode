#!/bin/bash
# Runs the 7B expert-shape sweep once this pod's E06 mid-training (run_e06mid16x2.sh, incl. pod B's eval watcher and
# final backup) has exited. Pod B: fused SwiGLU kernels on + full-depth memory check. Pod A: fused off, as the control.
POD=$1; R=/opt/keyframe-v12-20261106; cd $R; mkdir -p runs7b
while pgrep -f run_e06mid16x2.sh >/dev/null || pgrep -f train_e06_mid.py >/dev/null || pgrep -f eval_e06.py >/dev/null; do sleep 120; done
sleep 30
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor7b
PY=/opt/omni-tide-20261102/.venv/bin/python
echo "BENCH_START $(date -u +%H:%M) gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
if [ "$POD" = B ]; then
  KF_FUSED_SWIGLU=1 timeout 5400 $PY bench_moe7b.py --cfg kf7b_cfg.json --shapes 44x1024x4,32x1408x4,64x704x6,88x512x8 --micro 8 --full-memory --out runs7b/bench7b_B_fused.json
else
  timeout 5400 $PY bench_moe7b.py --cfg kf7b_cfg.json --shapes 44x1024x4,32x1408x4,64x704x6,88x512x8 --micro 8 --out runs7b/bench7b_A_plain.json
fi
echo "BENCH_END $(date -u +%H:%M) exit=$?"
