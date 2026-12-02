#!/bin/bash
# ingest top-tier FinePDFs-Edu (zh first: 9 files; then en: 100 files / 298.7 GB parquet). Output -> norm/<group>/<source>/ (then the normal
# filter -> decon -> sig -> dedup_group -> build_reels path picks them up). Caches on /opt only.
cd /opt/fd1t; source code/env.sh
export HF_HOME=/opt/fd1t/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_ENABLE_HF_TRANSFER=0 PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv
L=logs/ingest_fpe_top_20261202.log
for src in finepdfs_edu_zh_top finepdfs_edu_en_top; do
  echo "$(date -u +%T) start $src" >> $L
  nice -n 10 $PY code/ingest_hf.py run $src --procs 8 >> logs/ingest_$src.log 2>&1
  echo "$(date -u +%T) done $src rc=$? $(python3 -c "import json; m=json.load(open('norm/$(python3 -c "import sys; sys.path.insert(0,'code'); from sources import S; print(S['$src']['group'])")/$src/MANIFEST.json'))['totals']; print(m)" 2>&1 | cut -c1-200)" >> $L
done
