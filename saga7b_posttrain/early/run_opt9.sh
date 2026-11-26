#!/bin/bash
# Round 9 (2026-11-26): dense separate Q/K/V weights (no GQA split copies); MoE weights stored quantised (no per-micro
# re-quantisation, fixed master-copy bug) + shared-norm reuse; then nsys of the best MoE 12-layer config.
. /opt/saga_loop/code/te_env.sh; cd /opt/saga_loop/code; LOG=/opt/saga_loop/logs/opt9.log; O=/opt/saga_loop/logs/prof5
PIN="taskset -c 0-85,172-257"
bench() { echo "RUN $*" >> $LOG; env $1 $PIN $V/bin/python train_bench5f.py $2 $3 $4 $5 >> $LOG 2>&1 || { echo "FAIL $*" >> $LOG; return 1; }; }
bench "ACC=4 QKVFUSE=0"         dense nvfp4 32 8
bench "ACC=4 QKVFUSE=0 CE=te"   dense nvfp4 32 8
M="ACC=8 E=20 FF=5120"
bench "$M QPARAMS=1"                                   moe nvfp4 12 4
bench "$M QPARAMS=1 SHAREDLN=1"                        moe nvfp4 12 4
bench "$M QPARAMS=1 SHAREDLN=1 QKVFUSE=0 ROUTER=te CE=te" moe nvfp4 12 4
bench "$M MAINGRAD=1 QPARAMS=1 SHAREDLN=1"             moe nvfp4 12 4
echo "PROF moe12_q" >> $LOG
env $M QPARAMS=1 SHAREDLN=1 PROF=1 $PIN nsys profile -t cuda,nvtx -s none --cpuctxsw none --capture-range=cudaProfilerApi \
    --capture-range-end=stop --kill none -f true --export sqlite -o $O/moe12_q $V/bin/python train_bench5f.py moe nvfp4 12 4 >> $LOG 2>&1 \
    || echo "FAIL prof moe12_q" >> $LOG
NONVTX=1 taskset -c 86-171 $V/bin/python nsys_breakdown.py $O/moe12_q.sqlite moe12_q >> $LOG 2>&1
echo OPT9_DONE >> $LOG
