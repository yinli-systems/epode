#!/bin/bash
# new pod: decon (master_index13, LM_MIN_HITS 20) + MinHash sig for locally filtered clean shards; cores $CORES, nice 19, 4 workers.
source /opt/fd1t/code/env.sh; CORES=${CORES:-168-171}
while [ ! -f logs/np_stop ]; do
  for G in math zh en_ref code en_web chat; do [ -d clean/$G ] || continue
    nice -n 19 taskset -c $CORES $PY $C/pipeline/decontam.py scan --index decon/master_index13.npz --in-root clean --groups $G --work decon/scan/$G --procs 4 --materialize decon/text >> logs/np_decon_$G.log 2>&1
    nice -n 19 taskset -c $CORES $PY $C/pipeline/neardup_join.py sig --clean-root decon/text --work dedup --groups $G --procs 4 >> logs/np_sig_$G.log 2>&1
  done; sleep 600
done
