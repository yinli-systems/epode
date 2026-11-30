#!/bin/bash
# while the new-pod GPUs are paused: ship unscored norm shards of pruned sources to Epode (/opt/fd1t_e/norm_s, <=80 GB inbox), Epode scores them
# (epode_norm_emb_loop.sh), and this loop pulls qs_norm/*.eqs.npy back. Single rsync stream each way. Stop: touch logs/shipnorm.stop
cd /opt/fd1t; K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 -p ${POD_PORT}"; H=root@${POD_IP}
PR=",$(cat code/pruned_sources.txt),"
while [ ! -f logs/shipnorm.stop ]; do
  used=$($K $H "du -sb /opt/fd1t_e/norm_s 2>/dev/null | cut -f1"); used=${used:-0}
  for f in $(ls -t norm/*/*/part-*.jsonl.zst 2>/dev/null | tac); do
    g=$(echo $f | cut -d/ -f2); s=$(echo $f | cut -d/ -f3); b=$(basename $f)
    [[ $PR == *",$s,"* ]] || continue; [ -f qs_norm/${g}__${s}__$b.eqs.npy ] && continue; [ -f $f.toepode ] && continue
    sz=$(stat -c %s $f); [ $((used + sz)) -gt 80000000000 ] && break
    nice -n 19 rsync -R -r --size-only -e "$K" $f $H:/opt/fd1t_e/norm_s_in/ && touch $f.toepode && used=$((used + sz))
  done
  nice -n 19 rsync -r --size-only -e "$K" $H:/opt/fd1t_e/qs_norm/ /opt/fd1t/qs_norm/ > /dev/null 2>&1
  sleep 120
done
