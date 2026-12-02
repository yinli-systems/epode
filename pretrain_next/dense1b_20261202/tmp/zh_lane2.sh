#!/bin/bash
# zh filter lane v2. The two top zh sources were mostly never filtered:
#   fwedu_zh_v21_45 (Fineweb-Edu-Chinese-V2.1, edu score 4-5): 8951 of 9745 shards waiting; cci3_hq (BAAI CCI3-HQ): 558 of 823 waiting.
# Same filter command/env/claims as zh_filter_lane_20261202.sh / nf5 (identical clean output). fwedu_zh shards are tiny (~15 MB), so BATCH of
# them share one filter_docs instance (filter_docs processes every part-*.jsonl.zst in --in and writes a .fdone per shard).
# Instances live in stage4/zh/, so nf5's ninst() counts them. Stop: touch logs/zh_lane2_stop
cd /opt/fd1t; source /opt/fd1t/code/env.sh; export FD_FAST_REP=1 FD_FAST_LID=1 FD_EARLY_TRUNC=1 FD_LID_THP=1
CORES=${CORES:-128-167}; ZH_SLOTS=${ZH_SLOTS:-8}; L=logs/zh_lane2.log
nzh() { ls -d stage4/zh/*/part-* 2>/dev/null | wc -l; }
launch() {   # $1 src, $2 batch name, rest: norm files
  local src=$1 b=$2; shift 2; local d=stage4/zh/$src/$b; mkdir -p $d
  for f in "$@"; do ln -sf /opt/fd1t/$f $d/$(basename $f); done
  local locks=$(printf '%s.tlock ' "$@")
  nohup bash -c "nice -n 19 taskset -c $CORES $PY $C/pipeline/filter_docs.py --in $d --out clean/zh/$src --audit audit/zh/$src/filter_shards/$b --procs 1 > logs/nf_${b}.log 2>&1; rmdir $locks; rm -rf $d" > /dev/null 2>&1 &
  echo "$(date -u +%T) start $src $b ($# shards)" >> $L
}
for src in fwedu_zh_v21_45 cci3_hq; do
  BATCH=1; [ $src = fwedu_zh_v21_45 ] && BATCH=40
  batch=(); n=0
  for f in norm/zh/$src/*.jsonl.zst; do
    [ -f logs/zh_lane2_stop ] && exit 0
    [ -f clean/zh/$src/$(basename $f).fdone ] && continue
    mkdir $f.tlock 2>/dev/null || continue
    batch+=($f)
    if [ ${#batch[@]} -ge $BATCH ]; then
      while [ $(nzh) -ge $ZH_SLOTS ]; do sleep 10; [ -f logs/zh_lane2_stop ] && { rmdir $(printf '%s.tlock ' "${batch[@]}"); exit 0; }; done
      n=$((n+1)); launch $src part-zl2-$(printf %05d $n)-$(basename ${batch[0]} .jsonl.zst) "${batch[@]}"; batch=()
    fi
  done
  if [ ${#batch[@]} -gt 0 ]; then
    while [ $(nzh) -ge $ZH_SLOTS ]; do sleep 10; done
    n=$((n+1)); launch $src part-zl2-$(printf %05d $n)-$(basename ${batch[0]} .jsonl.zst) "${batch[@]}"
  fi
done
while [ $(nzh) -gt 0 ]; do sleep 30; done; echo "$(date -u +%T) ZH_LANE2_DONE" >> $L
