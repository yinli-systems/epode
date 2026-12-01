#!/bin/bash
# speedup 2026-12-01 P3 check: 5 nemotron norm shards, filter v1.2 (pipeline/filter_docs.py, as production: FD_FAST_REP=1 FD_FAST_LID=1)
# vs pipeline/filter_docs_spd.py with FD_EARLY_TRUNC=1. Read-only on norm; outputs in /opt/tmp/spd/eq. Compares decompressed md5 + counts.
cd /opt/fd1t; source code/env.sh; export FD_FAST_REP=1 FD_FAST_LID=1; E=${EQ:-/opt/tmp/spd/eq}; mkdir -p $E; CORES=186-199
S=${SHARDS:-$(for s in nemotron_cc_v1_hq nemotron_cc_v2_hq nemotron_cc_v21_hq; do ls norm/en_web/$s/part-*.zst | sed -n "50p;120p"; done | head -5)}
for f in $S; do b=$(basename $f); mkdir -p $E/in/$b; ln -sf /opt/fd1t/$f $E/in/$b/$b
  for v in base et; do
    if [ $v = base ]; then FD=$C/pipeline/filter_docs.py; X=0; else FD=$C/pipeline/filter_docs_spd.py; X=1; fi
    ( s0=$(date +%s); FD_EARLY_TRUNC=$X nice -n 19 taskset -c $CORES $PY $FD --in $E/in/$b --out $E/$v --audit $E/audit_$v/$b --procs 1 > $E/log_${v}_$b.log 2>&1
      echo "$v $b $(( $(date +%s) - s0 ))s" >> $E/times.txt ) &
  done
done
wait
for f in $S; do b=$(basename $f); m1=$(zstd -dc $E/base/$b | md5sum | cut -c1-32); m2=$(zstd -dc $E/et/$b | md5sum | cut -c1-32)
  d1=$($PY -c "import json;print(json.load(open('$E/base/$b.stats.json'))['docs_out'])"); d2=$($PY -c "import json;print(json.load(open('$E/et/$b.stats.json'))['docs_out'])")
  [ "$m1" = "$m2" ] && r=IDENTICAL || r=DIFFERENT; echo "$b base=$m1/$d1 et=$m2/$d2 $r" >> $E/RESULT.txt; done
echo DONE >> $E/RESULT.txt
