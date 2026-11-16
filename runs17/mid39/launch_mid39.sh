#!/bin/bash
# mid39: mid-training of Epode Saga 7B on one worker (pod M), approved.
# Start: vx39 (= va9_35 1/2 + mean of steps 38,000 / 38,500 / 39,000 1/2; avg8 69.75, MMLU 52.26, GSM8K 61.87), weights
# only, fresh optimizers, step 0 (train_text13 --init).
# Schedule as the 1B mid15 and the report (reports/mid39_data.md section 4): LR 3e-4 (Muon), warmup 100, linear decay
# over the remaining 1,400 steps to the schedule floor (a tenth); embedding LR 6e-5 and flat LR 1e-4 at the same ratio to
# the decay run; router bias LR as in pretraining. 1,500 steps x 256 x 4096 = 1.57B tokens.
# Mix: runs7b/mid39cfg/mix_mid39.env from runs17/mid39/mix_mid39.py (mid39 25.6%, replay of the audited decay mix v10d
# 74.4%, no domain above 2 passes). Model flags as the decay run (fused SwiGLU, bf16 residual, perf17, NorMuon opt17=2,
# spike guard 5). Validation BPB every 250 steps; checkpoints every 250 steps for the final soup.
# usage: launch_mid39.sh [steps]     (KF_SMOKE=1: separate out dir, no checkpoints, stops after KF_SMOKE_STEPS)
set -u
R=/opt/keyframe-v12-20261106; cd "$R"
ulimit -n 524288
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 \
       TORCHINDUCTOR_CACHE_DIR=$R/.inductor7b OMP_NUM_THREADS=8
export KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_OPT17=2 KF_PROFILE_AT=0 KF_VAL_EVERY=250 KF_VAL_DOCS=150
PY=/opt/omni-tide-20261102/.venv/bin/python
. $R/runs7b/mid39cfg/mix_mid39.env
M=$R/runs7b/mid39cfg/reels_mid39
STEPS=${1:-1500}; INIT=$R/runs7b/init_mid39/vx39.f16.pt
OUT=runs7b/mid39; X="--save-every 250"
if [ -n "${KF_SMOKE:-}" ]; then OUT=runs7b/mid39_smoke; X="--no-save --stop-step ${KF_SMOKE_STEPS:-220}"; fi
mkdir -p $OUT logs
R0=""; ls $OUT/step_*.pt >/dev/null 2>&1 && R0=--resume
exec $PY train_text13.py --reels $M --cfg $R/kf7b65_cfg.json --steps $STEPS --micro 16 --accum 16 \
  --lr 3e-4 --emb-lr 6e-5 --flat-lr 1e-4 --router-bias-lr 3e-3 --warmup 100 --decay-steps $((STEPS - 100)) $X \
  --worker-id 0 --num-workers 1 --init $INIT $R0 --mix "$($PY mix13.py $M "$KF_MIX")" --out $OUT
