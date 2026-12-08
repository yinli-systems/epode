#!/bin/bash
# After stage 1 (teacher data + mix v1 build): back up to /workspace and stop.
C=/opt/chat17; RC=/opt/keyframe-v12-20261106/runs17/chat
until grep -q STAGE1_DONE $C/logs/stage1.log 2>/dev/null; do sleep 60; done
bash $RC/backup_ws.sh > $C/logs/backup_ws.log 2>&1
echo STAGE1_END_DONE >> $C/logs/backup_ws.log
