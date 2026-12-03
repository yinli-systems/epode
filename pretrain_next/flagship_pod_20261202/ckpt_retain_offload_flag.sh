#!/bin/bash
# ckpt_retain_offload_flag.sh OUT_DIR (flagship pod; 2026-12-02 21:00Z) = ckpt_retain_offload.sh adapted to this pod. Same retention rules;
# offload differs: through the gateway this pod gets ~9 MB/s (a ~100+ GB checkpoint would take longer than the 1000-step save interval), so
# it writes to its own /workspace mount (same volume) while HOLDING ONE OF THE TWO WRITER SLOTS (12-03: /opt/ws_slot.sh on THIS pod; before: on rr, via an ssh
# session that keeps the flock until we release it) -> the 2-writer rule stays global. Health probe first; verified by size on /workspace.
#  offload: newest complete checkpoint -> /workspace/flagship_1t_ckpt/<run>/; newest 2 verified kept there (older removed after a newer verifies)
#  local:   keep newest KEEP (2 if /opt free >= 550 GB else 1); an older one goes only when the newest is complete and one of them is offloaded
OUT=${1:?usage: ckpt_retain_offload_flag.sh OUT_DIR}; RUN=$(basename $OUT)
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 -p <PORT>"; H=root@${POD_IP}
D=/workspace/flagship_1t_ckpt/$RUN; L=/opt/flag_setup/ckpt_retain.log; OFF=$OUT/.offloaded; mkdir -p $OUT; touch $OFF
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
files_of() { ls $OUT/step_${1}.pt $OUT/step_${1}.pt.rank*.pt 2>/dev/null | grep -v '\.tmp$'; }
complete_steps() {
  for s in $(ls $OUT 2>/dev/null | grep -oE '^step_[0-9]{7}' | sort -u | sed 's/step_//'); do
    ls $OUT/step_${s}.pt*.tmp > /dev/null 2>&1 && continue
    if ls $OUT/step_${s}.pt.rank*.pt > /dev/null 2>&1; then [ -f $OUT/step_${s}.pt.rank0.pt ] && [ -f $OUT/step_${s}.pt.rank1.pt ] || continue; fi
    [ -n "$(files_of $s)" ] || continue
    a=$(files_of $s | xargs stat -c %s | paste -sd+); b=$(cat $OUT/.size_$s 2>/dev/null); echo "$a" > $OUT/.size_$s
    [ "$a" = "$b" ] && echo $s
  done
}
while [ ! -f $OUT/.ckpt_retain.stop ]; do
  done_steps=$(complete_steps); newest=$(echo "$done_steps" | tail -1)
  if [ -n "$newest" ] && ! grep -qx $newest $OFF; then
    t0=$(date +%s); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null; pr=$?; dt=$(( $(date +%s) - t0 ))
    if [ $pr = 0 ] && [ $dt -le 5 ]; then
      coproc SLOT { /opt/ws_slot.sh bash -c "echo GOT; read x" 2>/dev/null; }   # 12-03: local slots (rr gateway shut down)
      got=""; read -t 7200 -u ${SLOT[0]} got
      if [ "$got" = GOT ]; then
        say "OFFLOAD step $newest start (writer slot held; $(files_of $newest | xargs du -cb | tail -1 | cut -f1) bytes)"
        mkdir -p $D && timeout 21600 nice -n 19 ionice -c3 rsync --size-only --inplace --no-perms --no-owner --no-group $(files_of $newest) $D/ >> $L 2>&1
        ok=1; for f in $(files_of $newest); do [ "$(stat -c %s $D/$(basename $f) 2>/dev/null)" = "$(stat -c %s $f)" ] || ok=0; done
        echo done >&${SLOT[1]}; exec {SLOT[1]}>&-; wait $SLOT_PID 2>/dev/null
        if [ $ok = 1 ]; then echo $newest >> $OFF; say "OFFLOAD step $newest VERIFIED"
          for old in $(sort -u $OFF | head -n -2); do rm -f $D/step_${old}.pt $D/step_${old}.pt.rank*.pt && say "WS_PRUNE step $old"; done
        else say "OFFLOAD step $newest SIZE_MISMATCH (will retry)"; fi
      else say "offload waits: no gateway slot ($got)"; kill $SLOT_PID 2>/dev/null; fi
    else say "offload waits: /workspace probe rc=$pr ${dt}s"; fi
  fi
  free=$(df -BG --output=avail /opt | tail -1 | tr -d ' G'); keep=${KEEP:-$([ $free -ge 550 ] && echo 2 || echo 1)}
  n=$(echo "$done_steps" | grep -c .)
  if [ $n -gt $keep ]; then
    for s in $(echo "$done_steps" | head -n $((n - keep))); do
      if grep -qx $s $OFF || grep -qx $newest $OFF || [ $keep -ge 2 ]; then
        for f in $(files_of $s); do sz=$(stat -c %s $f); rm -f $f && say "LOCAL_PRUNE $f $sz (newest complete: $newest, keep $keep, free ${free}G)"; done
        rm -f $OUT/.size_$s
      fi
    done
  fi
  sleep ${INTERVAL:-120}
done
say "stopped"
