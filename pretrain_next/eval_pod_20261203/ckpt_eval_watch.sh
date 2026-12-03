#!/bin/bash
# ckpt_eval_watch.sh.
# Every 3 min: for the newest complete checkpoint of the 1T run (both rank shards, no .tmp) not evaluated yet:
#   1 export_eval_ckpt.py -> /opt/flag_eval_export/step_NNNNNNN.pt (bf16 weights only, ~31 GB; nice 19, node0 cores 0-21: training first)
#   2 push to the eval pod (jtgsmr57vbgfuz, direct ssh ${POD_IP}:${POD_PORT}) in 16 pieces over 8 streams, re-assemble + md5 check there
#   3 start run_step_eval.sh STEP on the eval pod (detached); record the step in /opt/flag_setup/eval_pushed.txt; delete the local export
# Log: /opt/flag_setup/ckpt_eval_watch.log. Stop: touch /opt/flag_setup/ckpt_eval_watch.stop
set -u; RUN=/opt/pretrain_next/flagship_1t_run; X=/opt/flag_eval_export; L=/opt/flag_setup/ckpt_eval_watch.log; DONE=/opt/flag_setup/eval_pushed.txt
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -c aes128-gcm@openssh.com -p ${POD_PORT}"; H=root@${POD_IP}
PY=/opt/te-venv/bin/python; mkdir -p $X; touch $DONE
say(){ echo "$(date -u +%T) $*" >> $L; }
while [ ! -f /opt/flag_setup/ckpt_eval_watch.stop ]; do
  for s in $(ls $RUN 2>/dev/null | grep -oE '^step_[0-9]{7}' | sort -u | sed 's/step_//' | tail -1); do
    grep -qx $s $DONE && continue
    ls $RUN/step_$s.pt*.tmp > /dev/null 2>&1 && continue
    [ -f $RUN/step_$s.pt.rank0.pt ] && [ -f $RUN/step_$s.pt.rank1.pt ] || continue
    say "step $s: export start"
    nice -n 19 ionice -c3 taskset -c 0-21 $PY /opt/flag_setup/export_eval_ckpt.py $RUN/step_$s.pt $X/step_$s.pt >> $L 2>&1 || { say "step $s: EXPORT_FAIL"; continue; }
    m=$(nice -n 19 md5sum < $X/step_$s.pt | cut -c1-32); P=$X/parts_$s; rm -rf $P; mkdir -p $P; split -n 16 -d -a 2 $X/step_$s.pt $P/piece.
    $K $H "mkdir -p /opt/flag_eval/ckpt/parts_$s" || { say "step $s: eval pod unreachable"; continue; }
    t0=$(date +%s); ls $P > $X/pl_$s; rm -f $X/pl_$s.part.*; split -n r/8 -d $X/pl_$s $X/pl_$s.part.
    for f in $X/pl_$s.part.*; do nice -n 10 rsync --whole-file --inplace --files-from=$f -e "$K" $P/ $H:/opt/flag_eval/ckpt/parts_$s/ >> $L 2>&1 & done; wait
    r=$($K $H "cd /opt/flag_eval/ckpt && cat parts_$s/piece.* > step_$s.pt.tmp && [ \$(md5sum < step_$s.pt.tmp | cut -c1-32) = $m ] && mv step_$s.pt.tmp step_$s.pt && rm -rf parts_$s && echo OK || echo FAIL")
    say "step $s: pushed in $(( $(date +%s) - t0 )) s, md5 $r"
    if [ "$r" = OK ]; then
      $K $H "setsid nohup bash /opt/flag_eval/run_step_eval.sh $((10#$s)) > /dev/null 2>&1 < /dev/null &" && say "step $s: eval started on the eval pod"
      echo $s >> $DONE; rm -rf $P $X/step_$s.pt $X/pl_$s*
    else rm -rf $P; fi
  done
  sleep 180
done
say "watch stopped"
