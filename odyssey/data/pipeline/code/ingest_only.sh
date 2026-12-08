#!/bin/bash
# ingest_only.sh SRC PROCS : HF -> norm only (filtering of this source happens on the Epode pod via ship_to_epode.sh). nice 19, cores 128-255.
source /opt/fd1t/code/env.sh; echo "$(date -u +%T) ingest $1"; nice -n 19 taskset -c 128-255 $PY $C/ingest_hf.py run $1 --procs $2 && echo "$(date -u +%T) INGEST_ONLY_DONE $1"
