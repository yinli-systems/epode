#!/bin/bash
# Stop the stable3 run cleanly before a deadline.
# The trainer only saves every 1,000 steps or at --stop-step, so it is restarted from its newest checkpoint with KF_STOP=<step>
# (no supervisor loop), writes step_<STOP>.pt and exits; that checkpoint is then copied to /workspace and md5-checked.
# usage: stop_before.sh <stop step>
STOP=$1; R=/opt/keyframe-v12-20261106; cd $R; LOG=logs/run_stable3.log
say() { echo "$(date -u +%FT%T) $*" >> $LOG; }
S=$(ps -eo pid,args | awk '/bash runs17\/stable3\/run_stable3.sh/ && !/awk/ {print $1}')
T=$(ps -eo pid,args | awk '/python train_text13.py/ && /runs7b\/stable3/ && !/awk/ {print $1}')
[ -n "$S" ] && kill $S; sleep 1; [ -n "$T" ] && kill $T
for i in $(seq 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ] && break; sleep 2; done
say "restart with stop step $STOP for the 23:00 UTC deadline (stop at 03:00 Dubai)"
KF_STOP=$STOP bash runs17/stable3/launch_stable3.sh; rc=$?
C=$(printf "runs7b/stable3/step_%07d.pt" $STOP)
[ -s $C ] || { say "STOP_FAILED: $C missing after trainer exit rc=$rc"; exit 1; }
B=/workspace/keyframe_v12_20261106/ckpt7b/w1/stable3_step_$(printf %07d $STOP).pt
a=$(md5sum < $C | cut -c1-32); cp $C $B.part && mv $B.part $B; b=$(md5sum < $B | cut -c1-32)
[ "$a" = "$b" ] && echo $a > $B.md5 && say "STOPPED at step $STOP (rc $rc); checkpoint backed up to $B (md5 $a)" || say "BACKUP_MISMATCH $a $b"
