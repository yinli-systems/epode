#!/bin/bash
# decon + MinHash sig (priority group order for tranche-0), PROCS workers on CORES, nice 19.
source /opt/fd1t/code/env.sh; CORES=${CORES:-142-155}; P=${PROCS:-14}
while [ ! -f logs/np_stop ]; do
  for G in en_web code zh en_ref math chat; do [ -d clean/$G ] || continue
    nice -n 19 taskset -c $CORES $PY $C/pipeline/decontam.py scan --index decon/master_index13.npz --in-root clean --groups $G --work decon/scan/$G --procs $P --materialize decon/text >> logs/np_decon_$G.log 2>&1
    nice -n 19 taskset -c $CORES $PY $C/pipeline/neardup_join.py sig --clean-root decon/text --work dedup --groups $G --procs $P >> logs/np_sig_$G.log 2>&1
  done; sleep 120
done
