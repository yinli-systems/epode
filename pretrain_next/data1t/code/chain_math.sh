#!/bin/bash
# after both math filter jobs exit: decontam scan + MinHash signatures (cluster step later, globally over all sources)
cd /opt/pretrain_next/data1t; P=/opt/pretrain_next/data500b
for f in logs/filter_nemotron_cc_math_4plus.pid logs/filter_megamath_web_pro.pid; do while kill -0 $(cat $f) 2>/dev/null; do sleep 60; done; done
echo "$(date -u) filters done"
taskset -c 64-127,192-255 $P/venv/bin/python $P/pipeline/decontam.py scan --index $P/decon/index13.npz --in-root clean --groups math --work decon/scan/math --procs 32
echo "$(date -u) decon done"
taskset -c 64-127,192-255 $P/venv/bin/python $P/pipeline/neardup_join.py sig --clean-root clean --work dedup --groups math --procs 32
echo "$(date -u) sig done"
