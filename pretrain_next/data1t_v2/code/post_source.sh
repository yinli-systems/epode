#!/bin/bash
# post_source.sh GROUP : decontam (index13 master, min-hits 1) clean/<G> -> decon/<G> (materialized, .cdone) + MinHash sig of decon/<G>.
source /opt/fd1t/code/env.sh; G=$1; P=${2:-24}; TS="nice -n 19 taskset -c 128-255"
$TS $PY $C/pipeline/decontam.py scan --index decon/master_index13.npz --in-root clean --groups $G --work decon/scan/$G --procs $P --materialize decon/text || exit 1
$TS $PY $C/pipeline/neardup_join.py sig --clean-root decon/text --work dedup --groups $G --procs $P || exit 1
echo "$(date -u +%T) POST_DONE $G"
