#!/bin/bash
# MoE expert-width x implementation x precision sweep (2026-11-26). One process per (prec, impl, micro); widths loop inside.
. /opt/saga_loop/code/te_env.sh; cd /opt/saga_loop/code; LOG=/opt/saga_loop/logs/moe_width.log
run() { echo "RUN $*" >> $LOG; taskset -c 0-85,172-257 $V/bin/python moe_layer_bench.py "$@" >> $LOG 2>&1 || echo "FAIL $*" >> $LOG; }
for m in 4 16; do
  for p in nvfp4 fp8 bf16; do
    for impl in old oldc ops fused; do
      [ $p = bf16 ] && [ $impl = fused ] && continue      # CuTe fused MLP needs MXFP8/NVFP4
      run $p $impl $m
    done
  done
done
echo MOE_WIDTH_DONE >> $LOG
