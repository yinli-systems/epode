#!/bin/bash
# sync_ws.sh: loop on the NEW pod; push finished outputs /opt/fd1t/{clean,decon,dedup,scored,final,manifests,code,audit} -> Epode:/workspace/flagship_data_1t_20261130/
# single rsync stream (one /workspace writer on Epode), probe Epode /workspace first, back off if slow. Never touches the new pod's /workspace.
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 -p ${POD_PORT}"
H=root@${POD_IP}; D=/workspace/flagship_data_1t_20261130
cd /opt/fd1t
while true; do
  t0=$(date +%s); $K $H "timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null" ; dt=$(( $(date +%s) - t0 ))
  if [ $dt -gt 5 ]; then echo "$(date -u +%T) probe slow ${dt}s, backoff"; sleep 600; continue; fi
  for d in code clean audit decon dedup scored final manifests; do
    [ -d $d ] || continue
    # only finished shards: shards with a .fdone (clean) or any file not ending in .tmp
    timeout 7200 rsync -r --size-only --no-perms --no-owner --no-group --inplace --exclude 'master_index13*' --exclude '*.tmp' --exclude '*.tmp.npz' --exclude '.ssh' -e "$K" $d $H:$D/ >> logs/sync_ws.rsync.log 2>&1 \
      && echo "$(date -u +%T) synced $d" || echo "$(date -u +%T) FAIL $d"
  done
  [ -f logs/sync_ws.stop ] && break; sleep 900
done
