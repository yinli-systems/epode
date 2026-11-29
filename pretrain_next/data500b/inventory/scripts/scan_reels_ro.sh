#!/bin/bash
# READ-ONLY scan of reel directories. Usage (via ssh stdin): bash -s -- POD DIR [DIR...] < scan_reels_ro.sh
# One TSV row per entry (domain) of each DIR:
# pod dir domain kind realpath exists nfiles nbroken bytes tokens(=bytes/2, uint16) newest_mtime
# kind: realdir | symlink->dir | symlink->BROKEN | file
# Counts *.u16 following symlinks (find -L); broken links inside a domain dir are counted separately.
POD=$1; shift
for R in "$@"; do
  [ -d "$R" ] || { printf '%s\t%s\t-\t-\t-\tMISSING_DIR\t0\t0\t0\t0\t-\n' "$POD" "$R"; continue; }
  for d in "$R"/*; do
    name=$(basename "$d")
    if [ -L "$d" ]; then
      tgt=$(readlink "$d")
      if [ -d "$d" ]; then kind="symlink->dir"; ex=yes; else kind="symlink->BROKEN"; ex=no; fi
    elif [ -d "$d" ]; then kind=realdir; tgt=$d; ex=yes
    else kind=file; tgt=$d; ex=yes; fi
    if [ "$ex" = yes ] && [ -d "$d" ]; then
      read n b m < <(find -L "$d" -maxdepth 2 -name '*.u16' -type f -printf '%s %T@\n' 2>/dev/null | awk '{n++;b+=$1;if($2>m)m=$2} END{printf "%d %d %d\n", n+0,b+0,m+0}')
      nb=$(find "$d" -maxdepth 2 -xtype l 2>/dev/null | wc -l)
      # sample first broken link target (for remapping analysis)
      bt=""; [ "$nb" -gt 0 ] && bt=$(find "$d" -maxdepth 2 -xtype l -print -quit 2>/dev/null | xargs -r readlink)
      [ -n "$bt" ] && tgt="$tgt|firstbroken:$bt"
    else n=0; b=0; m=0; nb=0
      if [ "$kind" = file ]; then b=$(stat -c %s "$d"); fi
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$POD" "$R" "$name" "$kind" "$tgt" "$ex" "$n" "$nb" "$b" "$((b/2))" "$m"
  done
done
