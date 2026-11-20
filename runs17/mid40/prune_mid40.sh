#!/bin/bash
#: once step 1,000 of mid40 is on disk,
# delete the three intermediate checkpoints that the final mean (1000/1250/1500) does not use. Literal paths only.
R=/opt/keyframe-v12-20261106; cd $R; LOG=/opt/t18/deletions_mid40_20261120.log
until [ -s runs7b/mid40/step_0001000.pt ] && [ ! -e runs7b/mid40/step_0001000.pt.tmp ]; do sleep 60; done
sleep 120
for p in /opt/keyframe-v12-20261106/runs7b/mid40/step_0000250.pt /opt/keyframe-v12-20261106/runs7b/mid40/step_0000500.pt /opt/keyframe-v12-20261106/runs7b/mid40/step_0000750.pt; do
  [ -e "$p" ] && { s=$(du -sh "$p" | cut -f1); rm -f -- "$p" && echo "$(date -u +%FT%T) deleted $s $p" >> $LOG; } || echo "$(date -u +%FT%T) missing $p" >> $LOG
done
echo "$(date -u +%FT%T) PRUNE_DONE $(df -h / | tail -1 | awk '{print $5}')" >> $LOG
