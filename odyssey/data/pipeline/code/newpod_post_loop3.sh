#!/bin/bash
# decon + MinHash sig loop v3 ( 2026-11-30 15:20): groups chat, synth first (small, new), then en_web zh code math en_ref.
# PROCS workers on CORES, nice 19. Stop: touch logs/np3_stop.
cd /opt/fd1t; source /opt/fd1t/code/env.sh; CORES=${CORES:-200-213}; P=${PROCS:-14}
while [ ! -f logs/np3_stop ]; do
  for G in chat synth en_web zh code math en_ref; do [ -d clean/$G ] || continue
    nice -n 19 taskset -c $CORES $PY $C/pipeline/decontam.py scan --index decon/master_index13.npz --in-root clean --groups $G --work decon/scan/$G --procs $P --materialize decon/text >> logs/np_decon_$G.log 2>&1
    nice -n 19 taskset -c $CORES $PY $C/pipeline/neardup_join.py sig --clean-root decon/text --work dedup --groups $G --procs $P >> logs/np_sig_$G.log 2>&1
  done; sleep 60
done
