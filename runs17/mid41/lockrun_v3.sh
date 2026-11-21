#!/bin/bash
# usage: lockrun_v3.sh <log> <job script> [args]: runs the job under /opt/t18/gpu.lock once no lm-eval / olmo_fast scoring
# (fulleval7b.py, olmo_fast.py) is on the GPU, so serving benchmarks never share the GPU with a scoring run.
LOG=$1; shift
exec 9> /opt/t18/gpu.lock; flock 9
while pgrep -f "fulleval7b.py|olmo_fast.py|eval41_score.sh" > /dev/null; do sleep 60; done
echo "$(date -u +%T) LOCKRUN lock taken: $*"; bash "$@" > $LOG 2>&1; echo "$(date -u +%T) LOCKRUN job rc=$?"
