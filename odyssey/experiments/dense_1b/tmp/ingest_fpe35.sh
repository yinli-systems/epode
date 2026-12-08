#!/bin/bash
cd /opt/fd1t; source code/env.sh
export HF_HOME=/opt/fd1t/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_ENABLE_HF_TRANSFER=0 PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv
L=logs/ingest_fpe35_20261202.log; echo "$(date -u +%T) start" >> $L
nice -n 10 $PY code/ingest_hf.py run finepdfs_edu_en_top35 --procs 8 >> logs/ingest_finepdfs_edu_en_top35.log 2>&1
echo "$(date -u +%T) done rc=$? $(python3 -c "import json;print(json.load(open('norm/en_ref/finepdfs_edu_en_top35/MANIFEST.json'))['totals'])")" >> $L
SRCS="en_ref:finepdfs_edu_en_top35" SLOTS=6 setsid nohup bash code/speedup/edu_filter_lane2_20261202.sh > logs/edu_lane_fpe35.out 2>&1 < /dev/null &
echo "$(date -u +%T) filter lane started" >> $L
