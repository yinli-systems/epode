#!/bin/bash
# Disk guard for pod M (2026-11-25, 20:55 UTC). Another session's job (/opt/saga_chat_2b_20261125, selection graph index) grows its
# directory by tens of GB per hour and /opt free space fell from 210 GB to 177 GB in 40 minutes; at that rate the KFAST2 step-3000
# save (42.4 GB) would fail overnight. That job is not ours and is left alone. Instead, only while /opt has less than TH GB free,
# this script relocates cold files of our own pipeline, one at a time, to /workspace (1 PB geesefs): copy, md5 read back from
# /workspace (retried, geesefs is eventually consistent), then the local file is atomically replaced by a symlink to the verified
# copy, so every path keeps working and no data is deleted. Files open in any process or named on a command line are skipped.
# Order: copies that already exist on /workspace with an md5 first, then the abandoned K1 checkpoint, the old HF exports, the old
# run checkpoints (newest chat model rft0 last). KFAST2's own checkpoints are handled by k_ckpt_offload.sh; final / soup, x24q,
# training data, the teacher model and anything outside /opt/saga_loop are never touched.
source /opt/saga_loop/code/env.sh
TH=${TH:-110}; W=/workspace/saga_loop/offload; R=$L/runs; H=$L/hfx; K=/workspace/k1eval_1125
free_gb() { df -BG --output=avail /opt | tail -1 | tr -dc 0-9; }
busy() { pgrep -f "$1" > /dev/null && return 0; ls -l /proc/[0-9]*/fd 2>/dev/null | grep -qF "$1"; }
move_link() {   # local_file  workspace_file  [known_md5]
  local F=$1 D=$2 KM=$3 LM RM t
  [ -L "$F" ] || [ ! -f "$F" ] && return 0
  busy "$F" && { logmd "DISK_GUARD skip $F (in use)"; return 1; }
  LM=$(nice -n 19 ionice -c3 md5sum "$F" | cut -c1-32)
  [ -n "$KM" ] && [ "$KM" != "$LM" ] && { logmd "DISK_GUARD skip $F (local md5 $LM differs from recorded $KM)"; return 1; }
  mkdir -p "$(dirname "$D")"
  for t in 1 2 3 4 5; do
    RM=$([ -s "$D" ] && nice -n 19 ionice -c3 md5sum "$D" | cut -c1-32)
    [ "$RM" = "$LM" ] && break
    nice -n 19 ionice -c3 cp "$F" "$D.part" && mv "$D.part" "$D" && sync "$D"; sleep 60   # sync = fsync: geesefs write-back
    RM=$(nice -n 19 ionice -c3 md5sum "$D" 2>/dev/null | cut -c1-32); [ "$RM" = "$LM" ] && break; sleep 240
  done
  [ "$RM" = "$LM" ] || { logmd "DISK_GUARD FAILED to verify $D for $F, local copy kept"; return 1; }
  echo "$LM" > "$D.md5"
  busy "$F" && { logmd "DISK_GUARD skip $F (opened during copy)"; return 1; }
  ln -s "$D" "$F.guardlnk" && mv -T "$F.guardlnk" "$F"
  logmd "DISK_GUARD moved $F -> $D (md5 $LM verified), symlink left in place; /opt free $(free_gb)G"
}
C=()
for S in 002000 004000 008000; do C+=("$R/k1_know/step_$S.pt|$K/step_$S.pt|$(cat $K/step_$S.md5 2>/dev/null)"); done
C+=("$R/kfast2_eval/kfast2_1000.f16.pt|$K/kfast2_1000.pt|$(cat $K/kfast2_1000.md5 2>/dev/null)")
for S in 006000 010000; do C+=("$R/k1_know/step_$S.pt|$W/runs/k1_know/step_$S.pt|"); done
# 21:20: on request the HF exports that can be re-exported from runs/<name>/step_*.pt were
# deleted; hfx/deep_frontier_v2 has no source checkpoint, so it is only relocated.
for f in $H/deep_frontier_v2/model-*.safetensors; do [ -f "$f" ] && C+=("$f|$W/hfx/deep_frontier_v2/$(basename $f)|"); done
OLD="r1_lc r23_sft m1 r4_dpo r5_sft r6_dpo r7_lc r10_cpt32 r11_chat m2 l2_64k r12_fix r13_fix r16_sem rft0"
for N in $OLD; do for f in $R/$N/step_*.pt; do [ -f "$f" ] && C+=("$f|$W/runs/$N/$(basename $f)|"); done; done
logmd "DISK_GUARD started: threshold ${TH}G, ${#C[@]} candidate files, /opt free $(free_gb)G"
i=0
while true; do
  if [ "$(free_gb)" -lt "$TH" ] && [ $i -lt ${#C[@]} ]; then
    IFS='|' read -r F D KM <<< "${C[$i]}"; move_link "$F" "$D" "$KM"; i=$((i + 1)); continue
  fi
  [ $i -ge ${#C[@]} ] && [ "$(free_gb)" -lt "$TH" ] && { logmd "DISK_GUARD out of candidates, /opt free $(free_gb)G"; sleep 1800; continue; }
  sleep 120
done
