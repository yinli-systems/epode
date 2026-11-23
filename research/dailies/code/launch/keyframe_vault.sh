#!/bin/bash
# keyframe_vault: mirror every node's Keyframe data + checkpoints onto node2's RunPod network volume (persists across
# pod restarts/termination). Additive only: nothing is ever deleted because a source vanished; checkpoints keep the
# newest 2 per prefix. Big binaries compare by size (the volume cannot set mtimes), small files are re-copied.
V=/workspace/keyframe_vault
EVERY=${EVERY:-900}
mkdir -p $V/n0 $V/n1 $V/n2
log(){ echo "$(date -u +%FT%TZ) $*" >> $V/vault.log; }
R="retry rsync -rt --inplace --no-perms --no-owner --no-group"
retry(){ # KS sshd drops bursts of new connections (MaxStartups): retry with backoff
  for a in 1 2 3 4 5 6 7 8; do "$@" && return 0; rc=$?; [ $rc -eq 23 ] && return 0; log "rsync rc=$rc try $a: ${*: -1}"; sleep $((a*30)); done
  log "gave up after 8 tries: ${*: -1}"; return 1; }
EXCL=(--exclude hf_cache/ --exclude test_x/ --exclude test_out/ --exclude __pycache__/ --exclude "*_splice/" --exclude "*.tmp" --exclude "*.part" --exclude "*.bin.tmp" --exclude ab_reel/ --exclude ".nfs*")
remote(){ # node port
  local n=$1 p=$2 E="ssh -o Compression=no -c aes128-gcm@openssh.com -i /root/.ssh/id_xnode -o ServerAliveInterval=30 -p $p"
  $R --size-only "${EXCL[@]}" --include "*/" --include "*.bin" --include "*.npz" --include "*.pt" --exclude "*" -e "$E" root@<POD_IP>:/workspace/keyframe/ $V/$n/ 2>&1 | grep -v "failed to set times" | tail -2
  $R --max-size=200M "${EXCL[@]}" --exclude "*.bin" --exclude "*.npz" --exclude "*.pt" -e "$E" root@<POD_IP>:/workspace/keyframe/ $V/$n/ 2>&1 | grep -v "failed to set times" | tail -2
}
local_n2(){
  $R --size-only "${EXCL[@]}" --include "*/" --include "*.bin" --include "*.npz" --include "*.pt" --exclude "*" /root/keyframe/ $V/n2/ 2>&1 | grep -v "failed to set times" | tail -2
  $R --max-size=200M "${EXCL[@]}" --exclude "*.bin" --exclude "*.npz" --exclude "*.pt" --exclude ".venv/" /root/keyframe/ $V/n2/ 2>&1 | grep -v "failed to set times" | tail -2
}
prune(){ # keep newest 2 checkpoints per prefix (outer_r, wN_r) in the vault's run dirs
  for d in $V/n*/runs/*/; do
    for pre in $(ls $d 2>/dev/null | grep -oE '^(outer|w[0-9]+)_r' | sort -u); do
      ls $d | grep -E "^${pre}[0-9]+\.pt$" | sort | head -n -2 | while read f; do rm -f "$d/$f"; done
    done
  done
}
while true; do
  t0=$(date +%s)
  remote n0 38537 & remote n1 19916 & local_n2 & wait
  prune
  log "sync ok in $(( $(date +%s)-t0 ))s; vault $(du -sh $V | cut -f1)"
  sleep $(( EVERY - ($(date +%s)-t0) > 60 ? EVERY - ($(date +%s)-t0) : 60 ))
done
