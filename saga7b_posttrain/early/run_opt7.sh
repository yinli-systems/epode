#!/bin/bash
# Round 7 (2026-11-26): fused wgrad accumulation into fp32 main_grad + fp32 master/AdamW (realistic mixed precision),
# on top of the round-6 flags. Starts after run_opt6.sh.
. /opt/saga_loop/code/te_env.sh; cd /opt/saga_loop/code; LOG=/opt/saga_loop/logs/opt7.log
until grep -q OPT6_DONE /opt/saga_loop/logs/opt6.log 2>/dev/null; do sleep 15; done
PIN="taskset -c 0-85,172-257"
bench() { echo "RUN $*" >> $LOG; env $1 $PIN $V/bin/python train_bench5c.py $2 $3 $4 $5 >> $LOG 2>&1 || { echo "FAIL $*" >> $LOG; return 1; }; }
F="LAYOUT=sbhd FP8DPA=1 CE=te"
bench "ACC=4 MAINGRAD=1"       dense nvfp4 32 8 || bench "ACC=8 MAINGRAD=1" dense nvfp4 32 4
bench "ACC=4 MAINGRAD=1 $F"    dense nvfp4 32 8 || bench "ACC=8 MAINGRAD=1 $F" dense nvfp4 32 4
bench "ACC=8 $F"               dense nvfp4 32 4
# MoE at 12 layers (fp32 master + main_grad for 20B does not fit one GPU): per-layer effect of each flag
M="ACC=8 E=20 FF=5120"
bench "$M"                              moe nvfp4 12 4
bench "$M LAYOUT=sbhd FP8DPA=1 ROUTER=te CE=te"            moe nvfp4 12 4
bench "$M LAYOUT=sbhd FP8DPA=1 ROUTER=te CE=te MAINGRAD=1" moe nvfp4 12 4
echo OPT7_DONE >> $LOG
