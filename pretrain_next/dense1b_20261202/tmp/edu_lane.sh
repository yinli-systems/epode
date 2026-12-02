#!/bin/bash
# edu filter lane: filters the new top-tier FinePDFs-Edu sources right away instead of waiting
# behind en_web in nf5. Same filter command/env/claims as nf5 / zh lanes. Instances in stage4/<group>/ (nf5 counts them). Stop: logs/edu_lane_stop
cd /opt/fd1t; source /opt/fd1t/code/env.sh; export FD_FAST_REP=1 FD_FAST_LID=1 FD_EARLY_TRUNC=1 FD_LID_THP=1
CORES=${CORES:-128-167}; SLOTS=${SLOTS:-6}; L=logs/edu_lane.log
ninst() { ls -d stage4/en_ref/finepdfs_edu_en_top/part-* stage4/zh/finepdfs_edu_zh_top/part-* 2>/dev/null | wc -l; }
for gs in zh:finepdfs_edu_zh_top en_ref:finepdfs_edu_en_top; do
  g=${gs%%:*}; src=${gs#*:}
  for f in norm/$g/$src/*.jsonl.zst; do
    [ -f logs/edu_lane_stop ] && exit 0
    b=$(basename $f); [ -f clean/$g/$src/$b.fdone ] && continue
    while [ $(ninst) -ge $SLOTS ]; do sleep 10; [ -f logs/edu_lane_stop ] && exit 0; done
    mkdir $f.tlock 2>/dev/null || continue
    mkdir -p stage4/$g/$src/$b; ln -sf /opt/fd1t/$f stage4/$g/$src/$b/$b
    nohup bash -c "nice -n 19 taskset -c $CORES $PY $C/pipeline/filter_docs.py --in stage4/$g/$src/$b --out clean/$g/$src --audit audit/$g/$src/filter_shards/$b --procs 1 > logs/nf_${b}.log 2>&1; rmdir $f.tlock; rm -rf stage4/$g/$src/$b" > /dev/null 2>&1 &
    echo "$(date -u +%T) start $g/$src $b" >> $L
  done
done
while [ $(ninst) -gt 0 ]; do sleep 30; done; echo "$(date -u +%T) EDU_LANE_DONE" >> $L
