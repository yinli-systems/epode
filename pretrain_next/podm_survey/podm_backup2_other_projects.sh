#!/bin/bash
# Second backup: other projects on pod M -> /workspace. Waits for the first backup to finish.
# /opt/anatomy (everything except uv-cache, a package download cache) and every /opt/frame-studio* directory. Sources are not modified.
set -u
while pgrep -f "^bash podm_backup_to_workspace.sh" >/dev/null; do sleep 20; done
DST=/workspace/podm_backup_20261129/other_projects; L=/workspace/podm_backup_20261129/_backup_logs; mkdir -p $DST $L
LIST=/opt/podm_backup/items2.txt; : > $LIST
for d in /opt/anatomy/models/* ; do echo "$d|$DST/opt_anatomy/models/$(basename $d)" >> $LIST; done
for d in /opt/anatomy/*; do b=$(basename $d); [ "$b" = models ] || [ "$b" = uv-cache ] || echo "$d|$DST/opt_anatomy/$b" >> $LIST; done
for d in /opt/frame-studio/* /opt/frame-studio/.[!.]*; do [ -e "$d" ] && echo "$d|$DST/opt_frame-studio/$(basename $d)" >> $LIST; done
for d in /opt/frame-studio-*; do echo "$d|$DST/$(basename $d)" >> $LIST; done
echo "ITEMS2 $(wc -l < $LIST)  $(date -u +%FT%TZ)"
copy(){ s=${1%%|*}; t=${1#*|}; mkdir -p "$(dirname "$t")"
  if [ -d "$s" ] && [ ! -L "$s" ]; then rsync -rl --inplace --no-owner --no-group --no-perms "$s/" "$t/"; else rsync -l --inplace --no-owner --no-group --no-perms "$s" "$t"; fi
  a=$(find "$s" -type f | wc -l)/$(du -sb --apparent-size "$s" | cut -f1); b=$(find "$t" -type f | wc -l)/$(du -sb --apparent-size "$t" | cut -f1)
  [ "$a" = "$b" ] && echo "OK $s $a $(date -u +%T)" || echo "MISMATCH $s src=$a dst=$b"; }
export -f copy
xargs -a $LIST -d '\n' -P 6 -I{} bash -c 'copy "$@"' _ {} > $L/result2.txt 2>$L/errors2.txt
echo "OK $(grep -c ^OK $L/result2.txt) MISMATCH $(grep -c ^MISMATCH $L/result2.txt)  $(date -u +%FT%TZ)"
grep -q ^MISMATCH $L/result2.txt && echo BACKUP2_HAS_MISMATCH || echo BACKUP2_DONE
