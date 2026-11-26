#!/bin/bash
# Rounds 7+8 (2026-11-26), replacing the first run_opt7.sh (its FP8DPA runs cannot work: NVFP4 recipe has no FP8 attention backend).
# Dense: eval-mode (no dropout copies), fused wgrad into fp32 main_grad, fused CE. MoE (12 layers): fused router/CE, eval-mode,
# main_grad + quantised params (no per-micro weight quantisation), shared-norm reuse. Then nsys of the best MoE config.
. /opt/saga_loop/code/te_env.sh; cd /opt/saga_loop/code; LOG=/opt/saga_loop/logs/opt8.log; O=/opt/saga_loop/logs/prof5
until grep -q OPT6_DONE /opt/saga_loop/logs/opt6.log 2>/dev/null; do sleep 15; done
PIN="taskset -c 0-85,172-257"
bench() { echo "RUN $*" >> $LOG; env $1 $PIN $V/bin/python train_bench5d.py $2 $3 $4 $5 >> $LOG 2>&1 || { echo "FAIL $*" >> $LOG; return 1; }; }
$PIN $V/bin/python attn_bench.py >> $LOG 2>&1
bench "ACC=4 EVALMODE=1"                     dense nvfp4 32 8
bench "ACC=4 EVALMODE=1 CE=te"               dense nvfp4 32 8
bench "ACC=4 EVALMODE=1 CE=te MAINGRAD=1"    dense nvfp4 32 8 || bench "ACC=8 EVALMODE=1 CE=te MAINGRAD=1" dense nvfp4 32 4
M="ACC=8 E=20 FF=5120"
bench "$M"                                                      moe nvfp4 12 4
bench "$M ROUTER=te CE=te EVALMODE=1"                           moe nvfp4 12 4
bench "$M ROUTER=te CE=te EVALMODE=1 MAINGRAD=1"                moe nvfp4 12 4
bench "$M ROUTER=te CE=te EVALMODE=1 MAINGRAD=1 QPARAMS=1"      moe nvfp4 12 4
bench "$M ROUTER=te CE=te EVALMODE=1 MAINGRAD=1 QPARAMS=1 SHAREDLN=1" moe nvfp4 12 4
echo "PROF moe12_best" >> $LOG
env $M ROUTER=te CE=te EVALMODE=1 MAINGRAD=1 QPARAMS=1 SHAREDLN=1 PROF=1 $PIN nsys profile -t cuda,nvtx -s none --cpuctxsw none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --kill none -f true --export sqlite -o $O/moe12_best \
    $V/bin/python train_bench5d.py moe nvfp4 12 4 >> $LOG 2>&1 || echo "FAIL prof moe12_best" >> $LOG
NONVTX=1 taskset -c 86-171 $V/bin/python nsys_breakdown.py $O/moe12_best.sqlite moe12_best >> $LOG 2>&1
echo OPT8_DONE >> $LOG
