#!/bin/bash
cd /opt/fd1t; source code/env.sh
export HF_HOME=/opt/fd1t/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_ENABLE_HF_TRANSFER=0 PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv
timeout 1800 $PY code/ingest_hf.py list finepdfs_edu_en > /opt/tmp/fpe_list.txt 2>&1; echo "LIST rc=$?" >> /opt/tmp/fpe_list.txt
timeout 1800 $PY code/ingest_hf.py probe finepdfs_edu_en > /opt/tmp/fpe_probe.txt 2>&1; echo "PROBE rc=$?" >> /opt/tmp/fpe_probe.txt
