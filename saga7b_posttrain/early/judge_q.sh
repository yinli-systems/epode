#!/bin/bash
source /opt/saga_loop/code/env.sh; cd $L
until grep -q "R2_TEACHER_STUDENT_DONE" /workspace/saga_loop/LOG.md; do sleep 30; done
sleep 120
for N in deep_frontier_v2 r1_lc; do retry $PY_VLLM $L/code/judge.py $N 0.17 > $L/eval/$N/judge2.log 2>&1; python3 $L/code/summ.py $N >> /workspace/saga_loop/LOG.md; done
