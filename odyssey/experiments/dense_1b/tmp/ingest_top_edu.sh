#!/bin/bash
# top English edu text. Order: refetch 3 corrupt shards; OpenStax; OER Commons; FineWeb-Edu score-5 (full scan of 2410 files);
# DCLM-Baseline expansion (files 1,5,9,...). Markers are moved aside (never deleted) to let the 3 corrupt HF files be re-normalised.
cd /opt/fd1t; source code/env.sh
export HF_HOME=/opt/fd1t/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_ENABLE_HF_TRANSFER=0 PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv
L=logs/ingest_top_edu_20261202.log; Q=fix_blockers/quarantine_corrupt_20261202/markers; mkdir -p $Q
say() { echo "$(date -u +%T) $*" >> $L; }
for m in norm/en_ref/pes2o/peS2o-0081.json.done norm/en_ref/pes2o/peS2o-0082.json.done norm/en_ref/stackexchange/stackexchange-dolma-0009.json.done \
         norm/en_ref/pes2o/part-peS2o-0081.json-000.jsonl.zst.shipped norm/en_ref/pes2o/part-peS2o-0082.json-001.jsonl.zst.shipped \
         norm/en_ref/stackexchange/part-stackexchange-dolma-0009.json-001.jsonl.zst.shipped \
         clean/en_ref/pes2o/part-peS2o-0081.json-000.jsonl.zst.fdone clean/en_ref/pes2o/part-peS2o-0082.json-001.jsonl.zst.fdone; do
  [ -e $m ] && { mkdir -p $Q/$(dirname $m); mv $m $Q/$(dirname $m)/ && say "moved marker $m -> $Q (refetch corrupt shard)"; }
done
for s in pes2o stackexchange; do say "refetch $s"; nice -n 10 $PY code/ingest_hf.py run $s --procs 2 >> logs/ingest_${s}_refetch.log 2>&1; say "refetch $s rc=$?"; done
say "openstax"; nice -n 10 $PY /opt/fd1t/code/fix_blockers/openstax_ingest.py >> logs/ingest_openstax.log 2>&1; say "openstax rc=$? $(tail -1 logs/ingest_openstax.log)"
say "oercommons"; nice -n 10 $PY code/ingest_hf.py run oercommons --procs 2 >> logs/ingest_oercommons.log 2>&1; say "oercommons rc=$?"
say "fineweb_edu_s5 (2410 files)"; nice -n 10 $PY code/ingest_hf.py run fineweb_edu_s5 --procs 12 >> logs/ingest_fineweb_edu_s5.log 2>&1; say "fineweb_edu_s5 rc=$?"
say "dclm_hq2 (every 4, offset 1)"; nice -n 10 $PY code/ingest_hf.py run dclm_hq2 --procs 12 --every 4 --offset 1 >> logs/ingest_dclm_hq2.log 2>&1; say "dclm_hq2 rc=$?"
for s in fineweb_edu_s5 dclm_hq2 oercommons openstax; do g=$(python3 -c "import json;print(json.load(open('code/accepted_cuts.json'))['$s']['group'])"); say "TOTALS $s $(python3 -c "import json;print(json.load(open('norm/$g/$s/MANIFEST.json'))['totals'])" 2>&1 | cut -c1-200)"; done
say "INGEST_TOP_EDU_DONE"
