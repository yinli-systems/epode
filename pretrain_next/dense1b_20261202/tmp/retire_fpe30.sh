#!/bin/bash
# FinePDFs-Edu English threshold 3.0 -> 3.5 + >= 800 tokens. The 3.0 version must leave the pipeline completely before the
# 3.5 version enters (otherwise group dedup would drop the 3.5 docs as duplicates of the 3.0 copies). Nothing is deleted: moved to SUP.
cd /opt/fd1t; SUP=fix_blockers/superseded_finepdfs_edu_en_top30_20261202; mkdir -p $SUP; L=$SUP/MOVED.log; K=/opt/pretrain_next/dense1b_20261202/KILL_LOG.txt
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
touch logs/edu_lane_stop
LP=$(pgrep -f "bash code/speedup/edu_filter_lane_20261202.sh"); [ -n "$LP" ] && { say "stop edu lane PID $LP"; echo "$(date -u +%FT%TZ) edu_filter_lane PID $LP stopped (retire FinePDFs-Edu 3.0)" >> $K; kill $LP; }
for p in $(pgrep -f "filter_docs.py --in stage4/en_ref/finepdfs_edu_en_top/"); do
  say "stop filter PID $p: $(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-160)"; echo "$(date -u +%FT%TZ) filter_docs PID $p (finepdfs_edu_en_top 3.0) stopped" >> $K; kill $p
done
sleep 5
# wait while the post loop is decon/sig-ing en_ref (it reads these files)
while pgrep -f "decontam.py scan .*--groups en_ref|neardup_join.py sig .*--groups en_ref" > /dev/null; do sleep 15; done
python3 - <<'PY'
import json
c = '/opt/fd1t/code/accepted_cuts.json'; a = json.load(open(c))
v = a.pop('finepdfs_edu_en_top', None)
a.setdefault('_superseded_20261202', {})['finepdfs_edu_en_top'] = dict(v or {}, why='threshold raised to mean edu >= 3.5 and >= 800 tokens (finepdfs_edu_en_top35)')
json.dump(a, open(c, 'w'), indent=1, ensure_ascii=False); print('cut retired')
PY
for d in norm/en_ref/finepdfs_edu_en_top clean/en_ref/finepdfs_edu_en_top decon/text/en_ref/finepdfs_edu_en_top stage4/en_ref/finepdfs_edu_en_top audit/en_ref/finepdfs_edu_en_top; do
  [ -e $d ] && { mkdir -p $SUP/$(dirname $d); mv $d $SUP/$(dirname $d)/ && say "moved $d"; }
done
mkdir -p $SUP/dedup/sig $SUP/decon/scan/en_ref
n=0; for f in dedup/sig/en_ref__finepdfs_edu_en_top__*; do [ -e "$f" ] && mv "$f" $SUP/dedup/sig/ && n=$((n+1)); done; say "moved $n sig files"
n=0; for f in decon/scan/en_ref/*finepdfs_edu_en_top__*; do [ -e "$f" ] && mv "$f" $SUP/decon/scan/en_ref/ && n=$((n+1)); done; say "moved $n decon scan files"
say "RETIRE_DONE"
