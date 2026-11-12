#!/bin/bash
# Undo stage_v6.sh on a STOPPED pod and start the old supervisor again (run18_v5.sh: outer momentum 0.9, old trainer).
# Worker 0: the checkpoints the new branch wrote (and its start checkpoint) go to runs7b/v6_branch_<stamp>/, the
# checkpoints stage_v6.sh moved to runs7b/abandoned_*/ come back. Nothing is deleted. usage: rollback_v6.sh <worker 0|1>
W=$1; R=/opt/keyframe-v12-20261106; cd $R || exit 1
ps -eo args | grep -E "train_text13\.py|runs17/run18" | grep -v grep | grep -q . && { echo "REFUSED: trainer or supervisor still running (stop_now.sh first)"; exit 1; }
[ -s train_text13.py.pre_v6 ] || { echo "REFUSED: no train_text13.py.pre_v6 (stage_v6.sh never ran here)"; exit 1; }
cp -p train_text13.py.pre_v6 train_text13.py.old && mv train_text13.py.old train_text13.py
if [ "$W" = 0 ]; then
  A=$(ls -d runs7b/abandoned_* 2>/dev/null | tail -1); [ -n "$A" ] || { echo "REFUSED: no runs7b/abandoned_* folder"; exit 1; }
  ST=$(ls $A/step_*.pt | head -1 | sed 's/.*step_0*//; s/\.pt//'); V=runs7b/v6_branch_$(date -u +%Y%m%dT%H%M%S); mkdir -p $V
  for f in runs7b/main/step_*.pt; do s=$((10#$(basename $f .pt | sed 's/step_//'))); [ $s -ge $ST ] && mv $f $V/; done
  mv $A/step_*.pt runs7b/main/
  echo "old branch back: $(ls runs7b/main/*.pt | tr '\n' ' ') | new branch kept in $V: $(ls $V | tr '\n' ' ')"
fi
echo "$(date -u +%FT%T) rollback by hand: run18_v5.sh $W (old branch, outer momentum 0.9)" >> logs/run18.log
ulimit -n 524288; setsid nohup bash runs17/run18_v5.sh $W > /dev/null 2>&1 < /dev/null &
sleep 3; ps -eo pid,args | grep -E "runs17/run18_v5" | grep -v grep | cut -c1-80; echo ROLLBACK_STARTED worker $W
