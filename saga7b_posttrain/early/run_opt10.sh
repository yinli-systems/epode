#!/bin/bash
# Round 10 (2026-11-26), from the web research: MoE fixed-capacity drop-and-pad routing (static shapes, no per-layer host sync),
# GC off, bigger MoE micro-batch; dense ceiling without RHT and cost of the BF16-last-layers accuracy recipe. Resumes the teacher
# generation at the end (run_gen.sh is resumable).
. /opt/saga_loop/code/te_env.sh; cd /opt/saga_loop/code; LOG=/opt/saga_loop/logs/opt10.log; O=/opt/saga_loop/logs/prof5
PIN="taskset -c 0-85,172-257"
bench() { echo "RUN $*" >> $LOG; env $1 $PIN $V/bin/python train_bench5g.py $2 $3 $4 $5 >> $LOG 2>&1 || { echo "FAIL $*" >> $LOG; return 1; }; }
M="E=20 FF=5120 QPARAMS=1 SHAREDLN=1"
bench "ACC=8 $M GCOFF=1"            moe nvfp4 12 4
bench "ACC=8 $M GCOFF=1 CAP=1.0"    moe nvfp4 12 4
bench "ACC=8 $M GCOFF=1 CAP=1.25"   moe nvfp4 12 4
bench "ACC=4 $M GCOFF=1"            moe nvfp4 12 8
bench "ACC=4 $M GCOFF=1 CAP=1.0"    moe nvfp4 12 8
echo "PROF moe12_cap" >> $LOG
env ACC=8 $M GCOFF=1 CAP=1.0 PROF=1 $PIN nsys profile -t cuda,nvtx -s none --cpuctxsw none --capture-range=cudaProfilerApi \
    --capture-range-end=stop --kill none -f true --export sqlite -o $O/moe12_cap $V/bin/python train_bench5g.py moe nvfp4 12 4 >> $LOG 2>&1 \
    || echo "FAIL prof moe12_cap" >> $LOG
NONVTX=1 taskset -c 86-171 $V/bin/python nsys_breakdown.py $O/moe12_cap.sqlite moe12_cap >> $LOG 2>&1
bench "ACC=4 NORHT=1"               dense nvfp4 32 8
bench "ACC=4 LASTBF16=4"            dense nvfp4 32 8
bench "ACC=4 GCOFF=1 CE=te"         dense nvfp4 32 8
echo OPT10_DONE >> $LOG
cd /opt/saga_loop/distill; cp -p out/gen_A.log out/gen_A.log.prev_$(date -u +%H%M); setsid nohup bash run_gen.sh >> run_gen.log 2>&1 < /dev/null &
echo "GEN_RESUMED $(date -u +%T)" >> $LOG
