#!/bin/bash
# sync_ws2.sh (2026-12-01): second backup stream from the NEW pod to the persistent network volume, through the Epode pod (whose
# /workspace mount of the same volume 782feb17... works; the new pod's own /workspace client is hung). Complements sync_ws.sh (which
# pushes /opt/fd1t/{code,clean,audit,decon,dedup,scored,final,manifests}) with what it does not cover:
#   1) Saga post-training artefacts -> /workspace/saga_backup_20261201/opt/...  (code, DeepSeek/teacher distillation data, eval code,
#      frozen requests and results, release + trained models in HF layout; native *.pt training states are skipped: rebuildable)
#   2) finished training reels (chunks with CHUNK.json only; a chunk still being written is skipped) + heldout + mix files
#      -> /workspace/flagship_data_1t_20261130/reels_s1/
# One rsync at a time (so at most 2 /workspace writers on Epode together with sync_ws.sh); probes Epode /workspace first and backs off
# if slow. Never touches the new pod's /workspace. Stop: touch /opt/fd1t/logs/sync_ws2.stop
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 -p ${POD_PORT}"
H=root@${POD_IP}; L=/opt/fd1t/logs/sync_ws2.log
R=(rsync -r --size-only --no-perms --no-owner --no-group --inplace --exclude='*.tmp' --exclude='.ssh' --exclude='*.pt')
cd /opt/fd1t
say() { echo "$(date -u +%T) $*" >> $L; }
while [ ! -f /opt/fd1t/logs/sync_ws2.stop ]; do
  t0=$(date +%s); $K $H "timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null"; dt=$(( $(date +%s) - t0 ))
  if [ $dt -gt 5 ]; then say "probe slow ${dt}s, backoff"; sleep 600; continue; fi
  SRC="/opt/saga_math/code /opt/saga_math/code_local /opt/saga_math/distill /opt/saga_math/data /opt/saga_math/init/Saga-7B-Instruct_mix07
       /opt/saga_coder/code /opt/saga_coder/distill /opt/saga_coder/data /opt/epode_ev2/code /opt/epode_ev2/requests /opt/epode_ev2/results
       /opt/epode_data2/code $(ls -d /opt/epode_data2/sft_*.jsonl /opt/epode_data2/pairs_*_saga.jsonl /opt/epode_data2/pairs_*_saga_mix.jsonl 2>/dev/null)
       $(ls -d /opt/saga_math/runs/*/hf /opt/saga_coder/runs/*/hf 2>/dev/null | grep -v aborted)"
  timeout 14400 "${R[@]}" -R $SRC -e "$K" $H:/workspace/saga_backup_20261201/ >> /opt/fd1t/logs/sync_ws2.rsync.log 2>&1 && say "synced saga artefacts" || say "FAIL saga artefacts"
  cd /opt/fd1t/reels_s1
  for c in $(ls -d *_c[0-9]* 2>/dev/null); do
    [ -f $c/CHUNK.json ] || continue
    timeout 14400 "${R[@]}" $c -e "$K" $H:/workspace/flagship_data_1t_20261130/reels_s1/ >> /opt/fd1t/logs/sync_ws2.rsync.log 2>&1 && say "synced reels $c" || say "FAIL reels $c"
  done
  timeout 3600 "${R[@]}" heldout _used MIX_s1.txt MANIFEST_1TB_PROGRESS.json -e "$K" $H:/workspace/flagship_data_1t_20261130/reels_s1/ >> /opt/fd1t/logs/sync_ws2.rsync.log 2>&1 && say "synced reels meta" || say "FAIL reels meta"
  cd /opt/fd1t; sleep 1800
done
say stopped
