#!/bin/bash
# Offload of old, weaker checkpoints from pod M (2026-11-25 21:50 UTC. The standing
# rule (keep7b.py): never delete the only copy. So each listed file is copied to /workspace/saga_loop/old_ckpt/<same path>,
# its md5 is read back from /workspace and compared, and only then the local file is removed and replaced by a symlink to the
# copy (paths keep working). A file whose md5 does not match after 5 tries is kept locally. Files open in a process or named on
# a command line are skipped. usage: k_offload_old.sh LISTFILE   (one absolute local path per line)
source /opt/saga_loop/code/env.sh
W=/workspace/saga_loop/old_ckpt
busy() { pgrep -f "$1" > /dev/null && return 0; ls -l /proc/[0-9]*/fd 2>/dev/null | grep -qF "$1"; }
while read -r F; do
  [ -z "$F" ] && continue
  [ -L "$F" ] || [ ! -f "$F" ] && continue
  busy "$F" && { logmd "OFFLOAD_OLD skip $F (in use)"; continue; }
  D=$W$F; mkdir -p "$(dirname "$D")"
  LM=$(nice -n 19 ionice -c3 md5sum "$F" | cut -c1-32); RM=
  for t in 1 2 3 4 5; do
    # sync FILE = fsync: geesefs caches writes, so the copy must be uploaded before the local file may go
    nice -n 19 ionice -c3 cp "$F" "$D.part" && mv "$D.part" "$D" && sync "$D"; sleep 10
    RM=$(nice -n 19 ionice -c3 md5sum "$D" 2>/dev/null | cut -c1-32); [ "$RM" = "$LM" ] && break; sleep 120
  done
  if [ "$RM" != "$LM" ]; then logmd "OFFLOAD_OLD FAILED $F (md5 $RM vs $LM), local copy kept"; continue; fi
  echo "$LM" > "$D.md5"
  busy "$F" && { logmd "OFFLOAD_OLD skip $F (opened during copy)"; continue; }
  ln -s "$D" "$F.offlnk" && mv -T "$F.offlnk" "$F"
  logmd "OFFLOAD_OLD $F -> $D (md5 $LM verified), local copy removed; /opt free $(df -BG --output=avail /opt | tail -1 | tr -dc 0-9)G"
done < "$1"
logmd "OFFLOAD_OLD list $1 finished"
