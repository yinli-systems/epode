#!/bin/bash
# runs ON Epode (speedup agent 2026-12-01, round 2): filter_docs production flags (FD_FAST_REP=1 FD_FAST_LID=1) vs + FD_EARLY_TRUNC=1 FD_LID_THP=1
# on 20 real shards across en_web / zh / math / code / en_ref (read-only from /opt/fd1t_e/norm). Code: /opt/fd1t_e/spd/code_r2 (round-2 copy).
# Compares decompressed output md5 + docs_out; logs per-shard seconds. 4 at a time on CPUs 210-213, nice 19. Result: $O/RESULT.txt
O=/opt/fd1t_e/spd/vr2; PY=/opt/pretrain_next/data1t/venv/bin/python; FD=/opt/fd1t_e/spd/code_r2/pipeline/filter_docs.py; mkdir -p $O; cd /opt/fd1t_e/norm
L="$(ls en_web/fineweb_edu_s4/part-*.zst | head -3) $(ls zh/fwedu_zh_v21_45/part-*.zst | head -5) $(ls zh/cci4_zh_high/part-*.zst | head -1)
$(ls zh/ultrafineweb_zh/part-*.zst | head -1) $(ls math/nemotron_cc_math_4plus/part-*.zst | head -2) $(ls math/numinamath15/part-*.zst | head -1)
$(ls math/omr_concise/part-*.zst | head -3) $(ls code/stackv2_edu/part-*.zst | head -2) $(ls en_ref/wiki_en/part-*.zst | head -2)"
run() { f=$1; v=$2; g=$(echo $f | cut -d/ -f1); b=$(basename $f); d=$O/in/$g/$b; mkdir -p $d; ln -sf /opt/fd1t_e/norm/$f $d/$b
  if [ $v = base ]; then X="FD_EARLY_TRUNC=0 FD_LID_THP=0"; else X="FD_EARLY_TRUNC=1 FD_LID_THP=1"; fi
  s0=$(date +%s); env FD_FAST_REP=1 FD_FAST_LID=1 $X OMP_NUM_THREADS=1 nice -n 19 taskset -c 210-213 $PY $FD --in $d --out $O/$v/$g --audit $O/audit_$v/$g/$b --procs 1 --mode auto > $O/log_${v}_$b.log 2>&1
  echo "$v $g $b $(( $(date +%s) - s0 ))s" >> $O/times.txt; }
for f in $L; do
  while [ $(jobs -r | wc -l) -ge 4 ]; do sleep 5; done; run $f base & 
  while [ $(jobs -r | wc -l) -ge 4 ]; do sleep 5; done; run $f new &
done; wait
for f in $L; do g=$(echo $f | cut -d/ -f1); b=$(basename $f)
  m1=$(zstd -dc $O/base/$g/$b | md5sum | cut -c1-32); m2=$(zstd -dc $O/new/$g/$b | md5sum | cut -c1-32)
  d1=$($PY -c "import json;print(json.load(open('$O/base/$g/$b.stats.json'))['docs_out'])"); d2=$($PY -c "import json;print(json.load(open('$O/new/$g/$b.stats.json'))['docs_out'])")
  echo "$g $b base=$m1/$d1 new=$m2/$d2 $([ $m1 = $m2 ] && echo IDENTICAL || echo DIFFERENT)" >> $O/RESULT.txt; done
echo DONE >> $O/RESULT.txt
