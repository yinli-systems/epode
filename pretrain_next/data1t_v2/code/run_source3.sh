#!/bin/bash
# run_source3.sh SRC GROUP [ingest procs] [ingest extra args]: (adds --mode structured for chat/maths QA) ingest (HF -> norm) then filter_docs v1.2 (norm -> clean), CPUs 128-255 only, nice 19.
source /opt/fd1t/code/env.sh; S=$1; G=$2; P=${3:-16}; shift 3
TS="nice -n 19 taskset -c 128-255"; MODE=auto; case $S in numinamath15|omr_concise|tulu3_sft) MODE=structured;; esac
echo "$(date -u +%T) ingest $S"; $TS $PY $C/ingest_hf.py run $S --procs $P "$@" || exit 1
echo "$(date -u +%T) filter $S"; $TS $PY $C/pipeline/filter_docs.py --in norm/$G/$S --out clean/$G/$S --audit audit/$G/$S/filter --procs $P --mode $MODE || exit 1
echo "$(date -u +%T) SOURCE_DONE $S"
