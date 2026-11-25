#!/bin/bash
# K stage on the fast trainer (2026-11-25. Why: the K1 run (lc_train, 16k, theta_g 4e6) lost
# GSM8K/MMLU mostly through the theta change (x24q with theta_g 4e6 and no training: GSM8K 65.3 -> 56.3, MMLU 55.4 -> 52.5) and
# broke HumanEval (35 -> 1.8, answers are a bare `pass`). This run: native theta, seq 4096 (long context stays in L3), the
# original authors' trainer and environment (runs/optimized24: 116k tok/s), init from x24q with fresh optimizers, K data plus
# 25% mid41 replay (code/k_mix.py), LR 1e-4 peak (about a quarter of mid41's), 200 warmup, linear decay to 0.
# Resilient: on a crash it resumes from the newest checkpoint (model, both optimizers and data position) up to 3 times.
source /opt/saga_loop/code/env.sh
B=/opt/b300-deepopt-20261120-0830; OUT=$L/runs/kfast; STEPS=${STEPS:-4300}; mkdir -p $OUT
MIX=$(cat $L/code/k_mix.txt)
export PYTHONPATH=$B:$B/kern:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/.inductor PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_OPT17=2 KF_PROFILE_AT=0 KF_VAL_EVERY=250 KF_VAL_DOCS=150 KF_STEP_AUDIT=1
export KF_FP8_MOE=1 KF_FP8_PACK_TUNING_MAP=$B/results/fp8_pack_8_16_24_map.json KF_SPLIT_CE=1 KF_CE_TILE=2048 KF_CE_CHUNK=16384
export KF_QK_FUSED=1 KF_QK_ROUND_NORM=0 KF_QK_ROUND_GRAD=0 KF_ROUTE_TUNE=1 KF_SWIGLU_TUNE=1 KF_FAST_RESUME=1
export KF_MICRO_SCHEDULE=24,24,24,24,24,24,24,24,24,24,16 KF_FP8_BWD_RECOMPUTE=1 KF_FP8_BWD_RECOMPUTE24_REPORT=$B/results/fp8_bwd_recompute24.json
export KF_FP8_BWD_RECOMPUTE24_SHA256=eeba34af89c03b4467d0b559b2ec0f4abe2850afe1ca711199b3fe01cb4550b9
ulimit -n 524288; cd $B
logmd "KFAST start steps=$STEPS lr=1e-4 emb 7.5e-5 flat 3e-5 router_bias 1e-3 warmup 200 decay to 0, init x24q, mix code/k_mix.txt (25% mid41 replay), native theta seq 4096, out $OUT"
for ATT in 0 1 2 3; do
  $PY_TRAIN $B/train_text13_experiment.py --cfg $B/kf7b65_cfg.json --init /opt/t18ev/final27/ckpt/x24q.f16.pt --reels $L/reels_kmix --mix "$MIX" \
    --out $OUT --steps $STEPS --micro 16 --accum 16 --lr 1e-4 --emb-lr 7.5e-5 --router-bias-lr 1e-3 --warmup 200 --decay-steps $((STEPS - 200)) \
    --flat-lr 3e-5 --save-every 1000 --seed 20261125 --resume >> $L/logs/kfast.log 2>&1
  LAST=$(ls $OUT/step_*.pt 2>/dev/null | sort | tail -1)
  grep -q '"event": "done"' $L/logs/kfast.log && break
  [ -n "$LAST" ] && [ "$(basename $LAST)" = "$(printf 'step_%07d.pt' $STEPS)" ] && break
  logmd "KFAST trainer stopped (attempt $ATT), resuming from ${LAST:-scratch}: $(grep -m1 -E 'Error|Traceback' $L/logs/kfast.log | tail -1 | cut -c1-150)"
  sleep 30
done
LAST=$(ls $OUT/step_*.pt 2>/dev/null | sort | tail -1); logmd "KFAST_DONE $LAST"
