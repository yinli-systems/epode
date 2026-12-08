#!/bin/bash
# finewiki_filter_resume_20261202.sh: the FineWiki launcher was paused
# (killed) so Cosmopedia could use the slots; Cosmopedia filtering is now all launched, ingest of both FineWiki sources is INGEST_DONE.
# Same filter loop as finewiki_ingest_filter_20261202.sh WITHOUT the ingest step: filter every finewiki_en / finewiki_zh norm shard that has
# no .fdone / .tlock, inside the governor slot budget (logs/nf5_maxi). Downstream (post loop, lane C wiki, lane B zh_ref) is automatic.
cd /opt/fd1t; source /opt/fd1t/code/env.sh
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/xdg_cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/datasets \
  TRITON_CACHE_DIR=/opt/triton_cache PIP_CACHE_DIR=/opt/pip_cache UV_CACHE_DIR=/opt/uv_cache VIRTUALENV_OVERRIDE_APP_DATA=/opt/venv_appdata
export FD_FAST_REP=1 FD_FAST_LID=1 FD_EARLY_TRUNC=1 FD_LID_THP=1
CORES=128-167; L=logs/finewiki_20261202.log; say(){ echo "$(date -u +%T) $*" >> $L; }
ninst() { ls -d stage4/*/*/part-* 2>/dev/null | wc -l; }
while true; do
  pend=0
  for gs in zh/finewiki_zh en_ref/finewiki_en; do
    g=${gs%/*}; s=${gs#*/}
    for f in norm/$gs/part-*.jsonl.zst; do
      [ -e "$f" ] || continue; b=$(basename $f)
      [ -f clean/$g/$s/$b.fdone ] || [ -e $f.shipped ] && continue
      [ -d $f.tlock ] && { pend=1; continue; }
      pend=1; MAXI=$(cat logs/nf5_maxi 2>/dev/null || echo 8); [ $(ninst) -ge $MAXI ] && continue
      mkdir $f.tlock 2>/dev/null || continue
      mkdir -p stage4/$g/$s/$b; ln -sf /opt/fd1t/$f stage4/$g/$s/$b/$b
      nohup bash -c "nice -n 19 taskset -c $CORES $PY $C/pipeline/filter_docs.py --in stage4/$g/$s/$b --out clean/$g/$s --audit audit/$g/$s/filter_shards/$b --procs 1 > logs/nf_${b}.log 2>&1; rmdir $f.tlock; rm -rf stage4/$g/$s/$b" > /dev/null 2>&1 < /dev/null &
      say "filter start $f (MAXI $MAXI)"; sleep 3
    done
  done
  if [ $pend = 0 ] && grep -q INGEST_DONE logs/ingest_finewiki_zh.log && grep -q INGEST_DONE logs/ingest_finewiki_en.log; then break; fi
  sleep 30
done
say "finewiki filter resume done: zh $(ls clean/zh/finewiki_zh/*.fdone | wc -l) en $(ls clean/en_ref/finewiki_en/*.fdone | wc -l) shards"
