#!/bin/bash
# Dense/MoE optimisations driven by the nsys breakdown (2026-11-26): seq-first layout (no QKV split copies), FP8 attention,
# fused CE, fused router. Starts after run_prof5.sh.
. /opt/saga_loop/code/te_env.sh; cd /opt/saga_loop/code; LOG=/opt/saga_loop/logs/opt6.log; O=/opt/saga_loop/logs/prof5
until grep -q PROF5_DONE /opt/saga_loop/logs/prof5.log; do sleep 15; done
PIN="taskset -c 0-85,172-257"
bench() { echo "RUN $*" >> $LOG; env $1 $PIN $V/bin/python train_bench5b.py $2 $3 $4 $5 >> $LOG 2>&1 || echo "FAIL $*" >> $LOG; }
bench "ACC=4 LAYOUT=sbhd"                 dense nvfp4 32 8
bench "ACC=4 FP8DPA=1"                    dense nvfp4 32 8
bench "ACC=4 LAYOUT=sbhd FP8DPA=1"        dense nvfp4 32 8
bench "ACC=4 LAYOUT=sbhd FP8DPA=1 CE=te"  dense nvfp4 32 8
MNL=$(grep -oE '"kind": "moe", "prec": "nvfp4", "layers": [0-9]+' /opt/saga_loop/logs/prof5.log | head -1 | grep -oE '[0-9]+$'); MNL=${MNL:-16}
bench "ACC=8 E=20 FF=5120 LAYOUT=sbhd"                          moe nvfp4 $MNL 4
bench "ACC=8 E=20 FF=5120 LAYOUT=sbhd FP8DPA=1 ROUTER=te CE=te" moe nvfp4 $MNL 4
bench "ACC=8 E=20 FF=5120 LAYOUT=sbhd FP8DPA=1 ROUTER=te CE=te" moe fp8   $MNL 4
echo OPT6_DONE >> $LOG
