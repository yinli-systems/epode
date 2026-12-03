#!/bin/bash
# hum_ingest.sh: download + normalise the humanities sources into norm/<group>/<src>/,
# one source at a time, 3 processes, nice 19 on node0 cores 0-21 (training first; the data lane filters the norm parts as they appear).
# FineFineWeb: quality gate tightened to Ultra-FineWeb EN >= 0.4 (~top 18% of the philosophy probe; at the 30% cut, 0.208, book spam and
# self-help blogs still passed), so ~20 GB per domain is fetched (42 files evenly spread with --every) to keep ~3-4 GB of text each.
# Log: /opt/flag_setup/humanities/ingest.log
cd /opt/fd1t; source code/env.sh
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/datasets HF_HUB_OFFLINE=0
L=/opt/flag_setup/humanities/ingest.log; say(){ echo "$(date -u +%T) $*" >> $L; }
sed -i 's/^FFW_UFW_MIN = .*/FFW_UFW_MIN = 0.4          # 12-03: ~top 18% of the philosophy probe (0.208 = top 30% let book spam through)/' code/sources.py
grep -n "^FFW_UFW_MIN" code/sources.py >> $L
run() { local s=$1; shift; say "ingest $s start $*"; nice -n 19 taskset -c 0-21 $PY code/ingest_hf.py run $s --procs 3 "$@" > logs/ingest_$s.log 2>&1 < /dev/null; say "ingest $s rc=$? $(tail -1 logs/ingest_$s.log | cut -c1-80)"; }
for s in zh_law_statutes zh_tcm_pretrain zh_classical_gujilab zh_classical_daizhige pol_law; do run $s; done
for d in philosophy law christianity economics finance history politics sociology psychology public_administration literature; do
  n=$($PY code/ingest_hf.py list ffw_$d 2>/dev/null | tail -1 | awk '{print $1}'); k=$(( n / 42 )); [ $k -lt 1 ] && k=1
  run ffw_$d --every $k --max-files 42
done
say "HUM_INGEST_DONE"
