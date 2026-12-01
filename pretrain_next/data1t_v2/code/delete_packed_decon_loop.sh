#!/bin/bash
# delete_packed_decon_loop.sh (2026-12-01,standing rule: "Yes, delete them" = decon shards that are packed into FINISHED
# reels may be deleted automatically). Hourly: refresh the two safety lists, then run delete_packed_decon.py, which deletes a local
# decon/text shard only if (a) every reel chunk of its domain is finished and no build_reels runs for it, (b) its .cdone exists,
# (c) the /workspace backup (via Epode, sync_ws.sh) holds the same file with the SAME SIZE, (d) it is not one of Epode's own shards
# (pull_epode_loop would re-pull it). .cdone markers stay. Never touches reels, norm, clean, raw. Stop: touch logs/delete_packed_decon.stop
cd /opt/fd1t; L=logs/delete_packed_decon_loop.log
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 -p ${POD_PORT}"; H=root@${POD_IP}
say() { echo "$(date -u +%FT%T) $*" >> $L; }
while [ ! -f logs/delete_packed_decon.stop ]; do
  t0=$(date +%s); $K $H "timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null"; dt=$(( $(date +%s) - t0 ))
  if [ $dt -gt 5 ]; then say "workspace probe slow ${dt}s, skip"; sleep 1800; continue; fi
  $K $H "cd /workspace/flagship_data_1t_20261130 && timeout 1800 find decon/text -name 'part-*.jsonl.zst' -printf '%s %p\n'" > logs/ws_decon_list.tmp 2>/dev/null \
    && [ -s logs/ws_decon_list.tmp ] && mv logs/ws_decon_list.tmp logs/ws_decon_list_20261201.txt || { say "ws list failed"; sleep 1800; continue; }
  $K $H "cd /opt/fd1t_e/decon/text 2>/dev/null && find . -name 'part-*.jsonl.zst' -printf '%s %p\n'" > logs/ep_decon_list.tmp 2>/dev/null \
    && mv logs/ep_decon_list.tmp logs/epode_decon_list_20261201.txt
  say "lists: ws $(wc -l < logs/ws_decon_list_20261201.txt) epode $(wc -l < logs/epode_decon_list_20261201.txt); free $(df -BG --output=avail /opt | tail -1)"
  nice -n 19 ionice -c3 /opt/fd1t/venv/bin/python code/delete_packed_decon.py >> $L 2>&1
  say "after: free $(df -BG --output=avail /opt | tail -1)"
  sleep 3600
done
say stopped
