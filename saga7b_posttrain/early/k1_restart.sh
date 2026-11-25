#!/bin/bash
# k1_restart.sh FP8_MODE  (''|dense|dense,moe): restart K1 from base x24q under train_guard with micro4/accum4/ckpt0 (same 16-row global batch; was 2/8, 4/4 is +2.6% with the LC_FAST kernels), then the K continuation driver
source /opt/saga_loop/code/env.sh; M=${1:-}
while pgrep -f "fp8_probe.sh" >/dev/null || pgrep -f "lc_train.py" >/dev/null; do sleep 5; done
TOK=$(python3 -c "import json;print(json.load(open('$L/data/pack_k2_16k/meta.json'))['tokens'])"); STEPS=$(( TOK / 262144 )); [ $STEPS -gt 15000 ] && STEPS=15000
mkdir -p $L/runs/k1_know; mv $L/logs/train_k1_know_a0.log $L/logs/train_k1_know_a0.paused.log 2>/dev/null
logmd "K1 restart with FP8 mode='${M:-bf16}' micro=4 accum=4 ckpt=0 steps=$STEPS lr=1.5e-5 LC_FAST=${LC_FAST:-none}"
export LC_FP8=$M
nohup bash $L/code/train_guard.sh k1_know /opt/t18ev/final27/ckpt/x24q.f16.pt $L/data/pack_k2_16k $STEPS 1.5e-5 100 4 4 0 > $L/logs/drv_k1guard.log 2>&1 &
sleep 20; nohup bash $L/code/ev_k_post.sh > $L/logs/drv_kpost.log 2>&1 &
