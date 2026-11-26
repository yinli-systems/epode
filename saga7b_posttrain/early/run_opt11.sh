#!/bin/bash
# Round 11 (2026-11-26): rewritten static-capacity MoE routing (bench5h). Resumes the teacher generation at the end.
. /opt/saga_loop/code/te_env.sh; cd /opt/saga_loop/code; LOG=/opt/saga_loop/logs/opt11.log; O=/opt/saga_loop/logs/prof5
PIN="taskset -c 0-85,172-257"
bench() { echo "RUN $*" >> $LOG; env $1 $PIN $V/bin/python train_bench5h.py $2 $3 $4 $5 >> $LOG 2>&1 || { echo "FAIL $*" >> $LOG; return 1; }; }
M="E=20 FF=5120 QPARAMS=1 SHAREDLN=1"
bench "ACC=8 $M CAP=1.0"   moe nvfp4 12 4
bench "ACC=8 $M CAP=1.1"   moe nvfp4 12 4
echo "PROF moe12_cap2" >> $LOG
env ACC=8 $M CAP=1.0 PROF=1 $PIN nsys profile -t cuda,nvtx -s none --cpuctxsw none --capture-range=cudaProfilerApi \
    --capture-range-end=stop --kill none -f true --export sqlite -o $O/moe12_cap2 $V/bin/python train_bench5h.py moe nvfp4 12 4 >> $LOG 2>&1 \
    || echo "FAIL prof moe12_cap2" >> $LOG
NONVTX=1 taskset -c 86-171 $V/bin/python nsys_breakdown.py $O/moe12_cap2.sqlite moe12_cap2 >> $LOG 2>&1
echo OPT11_DONE >> $LOG
cd /opt/saga_loop/distill; cp -p out/gen_A.log out/gen_A.log.prev_$(date -u +%H%M); setsid nohup bash run_gen.sh >> run_gen.log 2>&1 < /dev/null &
echo "GEN_RESUMED $(date -u +%T)" >> $LOG
