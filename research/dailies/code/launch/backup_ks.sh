#!/bin/bash
# Pull the KS nodes' keyframe data onto node2's network volume (survives KS pod restarts). Re-runnable (rsync).
B=/workspace/keyframe_backup_20261028
declare -A PORT=([n0]=38537 [n1]=19916)
E="ssh -o Compression=no -c aes128-gcm@openssh.com -i /root/.ssh/id_xnode -o ServerAliveInterval=30"
log(){ echo "$(date -u +%FT%TZ) $*" >> $B/backup.log; }
for n in n0 n1; do
  p=${PORT[$n]}; mkdir -p $B/$n
  # file list (relative to /workspace/keyframe), big files split into 6 parallel rsyncs
  ssh -o BatchMode=yes -i /root/.ssh/id_xnode -p $p root@<POD_IP> 'cd /workspace/keyframe && find . -type f ! -path "./hf_cache/*" ! -path "./test_x/*" ! -path "./test_out/*" ! -path "*/__pycache__/*" -printf "%s %p\n"' | sort -rn | awk '{print $2}' > $B/$n.files
  log "$n: $(wc -l < $B/$n.files) files"
  for i in 0 1 2 3 4 5; do awk -v i=$i 'NR%6==i' $B/$n.files > $B/$n.part$i; done
  for i in 0 1 2 3 4 5; do
    ( rsync -rt --inplace --no-perms --no-owner --no-group --files-from=$B/$n.part$i -e "$E -p $p" root@<POD_IP>:/workspace/keyframe/ $B/$n/ && log "$n part$i ok" || log "$n part$i FAILED" ) &
  done
done
wait
log "ALL DONE"
