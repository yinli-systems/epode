#!/bin/bash
# mid40 mid-training of Saga 7B on pod M.
# Start: xa11 = mxs 1/2 + an11 1/2 (avg8 70.05, MMLU 53.82, MMLU-Pro 31.72, GSM8K 58.23, HE 31.71), f16 weights, fresh
# optimizer. Same recipe as mid39: 1,500 steps, LR 3e-4 with 100 warmup then linear to the 0.1 floor, emb 6e-5, flat 1e-4,
# router-bias 3e-3; mix runs7b/mid40cfg/mix_mid40.env (runs17/mid40/mix_mid40.py). GPU shared with frame-studio:
# micro 8 x accum 32 (1.05M tokens/step) with --share-gpu. Checkpoints every 250 (1000/1250/1500 for the mean).
set -u
R=/opt/keyframe-v12-20261106; cd "$R"
ulimit -n 524288
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 \
       TORCHINDUCTOR_CACHE_DIR=$R/.inductor7b OMP_NUM_THREADS=8
export KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_OPT17=2 KF_PROFILE_AT=0 KF_VAL_EVERY=250 KF_VAL_DOCS=150
PY=/opt/omni-tide-20261102/.venv/bin/python
. $R/runs7b/mid40cfg/mix_mid40.env
M=$R/runs7b/mid40cfg/reels_mid40
STEPS=1500; INIT=/opt/t18ev/stable3_eval/weights/xa11.f16.pt; MICRO=${KF_MICRO:-8}
OUT=runs7b/mid40; X="--save-every 250"
if [ -n "${KF_SMOKE:-}" ]; then OUT=runs7b/mid40_smoke; X="--no-save --stop-step ${KF_SMOKE_STEPS:-220}"; fi
mkdir -p $OUT logs
R0=""; ls $OUT/step_*.pt >/dev/null 2>&1 && R0=--resume
exec $PY train_text13.py --reels $M --cfg $R/kf7b65_cfg.json --steps $STEPS --micro $MICRO --accum $((256 / MICRO)) \
  --lr 3e-4 --emb-lr 6e-5 --flat-lr 1e-4 --router-bias-lr 3e-3 --warmup 100 --decay-steps $((STEPS - 100)) $X \
  --worker-id 0 --num-workers 1 --init $INIT $R0 --mix "$($PY mix13.py $M "$KF_MIX")" --out $OUT ${KF_EXTRA:---share-gpu} >> logs/mid40.log 2>&1
