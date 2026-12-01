#!/bin/bash
# ckpt_retain_offload.sh OUT_DIR - checkpoint retention + offload for the 1T run (2026-12-01). Start it together with the launch.
#  complete checkpoint = PAIR shards step_NNNNNNN.pt.rank0.pt + .rank1.pt (or a single step_NNNNNNN.pt), no .tmp left, sizes unchanged over
#                        2 consecutive checks 120 s apart (the trainer writes <file>.tmp then os.replace, so a final name means a finished shard).
#  offload: every new complete checkpoint -> Epode:/workspace/flagship_1t_ckpt/<run>/ (rsync over the xfer key; probe /workspace first, start only
#           while < 2 other rsync writers to Epode:/workspace run); verified by same-size stat on Epode; recorded in <OUT>/.offloaded.
#           On /workspace the newest 2 verified checkpoints are kept; older ones there are removed only after a newer one is verified.
#  local:   keep the newest KEEP complete checkpoints (KEEP = 2 if /opt free >= 550 GB else 1; env KEEP overrides). An older local checkpoint is
#           removed only when a newer one is complete AND (with KEEP=1) the older or the newest one is already verified on /workspace.
# Log: /opt/fd1t/fix_blockers/logs/ckpt_retain.log. Stop: touch <OUT>/.ckpt_retain.stop. Never touches the trainer process.
OUT=${1:?usage: ckpt_retain_offload.sh OUT_DIR}; RUN=$(basename $OUT)
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 -p ${POD_PORT}"; H=root@${POD_IP}
D=/workspace/flagship_1t_ckpt/$RUN; L=/opt/fd1t/fix_blockers/logs/ckpt_retain.log; OFF=$OUT/.offloaded; touch $OFF
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
others() { ps -eo args | grep -E '^rsync .*157\.157\.221\.177:/workspace' | grep -v flagship_1t_ckpt | wc -l; }
files_of() { local s=$1; ls $OUT/step_${s}.pt $OUT/step_${s}.pt.rank*.pt 2>/dev/null | grep -v '\.tmp$'; }
complete_steps() {   # steps whose files are final and size-stable
  for s in $(ls $OUT 2>/dev/null | grep -oE '^step_[0-9]{7}' | sort -u | sed 's/step_//'); do
    ls $OUT/step_${s}.pt*.tmp > /dev/null 2>&1 && continue
    if ls $OUT/step_${s}.pt.rank*.pt > /dev/null 2>&1; then [ -f $OUT/step_${s}.pt.rank0.pt ] && [ -f $OUT/step_${s}.pt.rank1.pt ] || continue; fi
    [ -n "$(files_of $s)" ] || continue
    a=$(files_of $s | xargs stat -c %s | paste -sd+); sleep 0; b=$(cat $OUT/.size_$s 2>/dev/null); echo "$a" > $OUT/.size_$s
    [ "$a" = "$b" ] && echo $s
  done
}
while [ ! -f $OUT/.ckpt_retain.stop ]; do
  done_steps=$(complete_steps); newest=$(echo "$done_steps" | tail -1)
  # 1. offload the newest complete checkpoint not yet offloaded
  if [ -n "$newest" ] && ! grep -qx $newest $OFF; then
    t0=$(date +%s); $K $H "timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null"; dt=$(( $(date +%s) - t0 ))
    if [ $dt -le 5 ] && [ "$(others)" -lt ${OTHERS_MAX:-2} ]; then
      say "OFFLOAD step $newest start ($(files_of $newest | xargs du -cb | tail -1 | cut -f1) bytes)"
      $K $H "mkdir -p $D" && timeout 21600 nice -n 19 ionice -c3 rsync --size-only --inplace --no-perms --no-owner --no-group -e "$K" $(files_of $newest) $H:$D/ >> $L 2>&1
      ok=1; for f in $(files_of $newest); do r=$($K $H "stat -c %s $D/$(basename $f)" 2>/dev/null); [ "$r" = "$(stat -c %s $f)" ] || ok=0; done
      if [ $ok = 1 ]; then echo $newest >> $OFF; say "OFFLOAD step $newest VERIFIED"
        # keep the newest 2 verified on /workspace
        for old in $(sort -u $OFF | head -n -2); do $K $H "rm -f $D/step_${old}.pt $D/step_${old}.pt.rank*.pt" && say "WS_PRUNE step $old"; done
      else say "OFFLOAD step $newest SIZE_MISMATCH (will retry)"; fi
    else say "offload waits (probe ${dt}s, other writers $(others))"; fi
  fi
  # 2. local retention
  free=$(df -BG --output=avail /opt | tail -1 | tr -d ' G'); keep=${KEEP:-$([ $free -ge 550 ] && echo 2 || echo 1)}
  n=$(echo "$done_steps" | grep -c .)
  if [ $n -gt $keep ]; then
    for s in $(echo "$done_steps" | head -n $((n - keep))); do
      # never drop the last offloaded-or-newer safety copy: an old checkpoint may go if the newest is complete and offloaded, or keep >= 2
      if grep -qx $s $OFF || grep -qx $newest $OFF || [ $keep -ge 2 ]; then   # newest is complete (main's rule) and one of the two is on /workspace
        for f in $(files_of $s); do sz=$(stat -c %s $f); rm -f $f && say "LOCAL_PRUNE $f $sz (newest complete: $newest, keep $keep, free ${free}G)"; done
        rm -f $OUT/.size_$s
      fi
    done
  fi
  sleep ${INTERVAL:-120}
done
say "stopped"
