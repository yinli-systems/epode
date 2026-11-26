#!/bin/bash
# Full-model timing + Nsight Systems capture of the two fastest configs (2026-11-26). Starts after the MoE width sweep.
. /opt/saga_loop/code/te_env.sh; cd /opt/saga_loop/code; LOG=/opt/saga_loop/logs/prof5.log; O=/opt/saga_loop/logs/prof5
mkdir -p $O; until grep -q MOE_WIDTH_DONE /opt/saga_loop/logs/moe_width.log; do sleep 15; done
PIN="taskset -c 0-85,172-257"
bench() { echo "RUN $*" >> $LOG; env $1 $PIN $V/bin/python train_bench5.py $2 $3 $4 $5 >> $LOG 2>&1 || { echo "FAIL $*" >> $LOG; return 1; }; }
prof() {  # name envs args...
  local n=$1 e=$2; shift 2; echo "PROF $n $e $*" >> $LOG
  env $e PROF=1 $PIN nsys profile -t cuda,nvtx -s none --cpuctxsw none --capture-range=cudaProfilerApi --capture-range-end=stop \
      --kill none -f true --export sqlite -o $O/$n $V/bin/python train_bench5.py "$@" >> $LOG 2>&1 || echo "FAIL prof $n" >> $LOG
  $V/bin/python nsys_breakdown.py $O/$n.sqlite $n >> $LOG 2>&1
}
bench "ACC=4" dense nvfp4 32 8
prof dense_fp4 "ACC=4" dense nvfp4 32 8
MNL=24; bench "ACC=8 E=20 FF=5120" moe nvfp4 24 4 || { MNL=16; bench "ACC=8 E=20 FF=5120" moe nvfp4 16 4; }
prof moe_fp4 "ACC=8 E=20 FF=5120" moe nvfp4 $MNL 4
echo PROF5_DONE >> $LOG
