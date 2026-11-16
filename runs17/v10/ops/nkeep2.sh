#!/bin/bash
# N must-keep set -> /workspace/n_keep_20261115/tar/, one tar per directory (that directory's own
# files only), because geesefs costs ~5 s per small file. Each tar's md5 is taken while writing and again by reading it
# back; every source file's md5 goes to MANIFEST_md5.txt. New files only; nothing is renamed, overwritten or deleted.
D=/workspace/n_keep_20261115; T=$D/tar; L=/opt/t18/nkeep2; mkdir -p $L $T; cd /opt
R="keyframe-v12-20261106/runs7b/stable_35500 data17 data19 data20 data22 data23 data26 data27 data28 data30 data36"
log() { echo "$(date -u +%T) NKEEP2 $*" >> $L/log; }
find $R -type f -printf '%h\n' | sort -u > $L/dirs.txt
echo keyframe-v12-20261106/runs7b/main/step_0039000.pt > $L/single.txt
log "units: $(wc -l < $L/dirs.txt) directories + 1 file"
# per-file manifest from the local disk (fast), in the background
( find $R keyframe-v12-20261106/runs7b/main/step_0039000.pt -type f -print0 | xargs -0 -P 32 -n 200 md5sum > $L/manifest.txt; log "manifest $(wc -l < $L/manifest.txt) files" ) &
unit() { d=$1; n=$(echo "$d" | sed 's#/#__#g').tar
  grep -qxF "$n" $L/ok_names 2>/dev/null && return
  if [ -f "/opt/$d" ]; then tar -cf - -C /opt "$d"; else find "$d" -maxdepth 1 -type f -print0 | sort -z | tar -cf - --null --no-recursion -T -; fi \
    | tee >(md5sum | cut -c1-32 > $L/w_$n.md5) > "$T/$n" || { echo "BAD write $n" >> $L/bad; return; }
  sleep 1; a=$(cat $L/w_$n.md5); b=$(md5sum < "$T/$n" | cut -c1-32)
  if [ "$a" = "$b" ]; then echo "$a $(stat -c %s "$T/$n") $n $d" >> $L/ok; echo "$n" >> $L/ok_names; else echo "BAD md5 $n $a $b" >> $L/bad; fi; }
export -f unit log; export T L
cat $L/single.txt $L/dirs.txt | nice -n 10 xargs -P 6 -I{} bash -c 'unit "{}"'
wait
k=$(wc -l < $L/ok); n=$(( $(wc -l < $L/dirs.txt) + 1 )); b=$(cat $L/bad 2>/dev/null | wc -l)
cp $L/manifest.txt $D/MANIFEST_md5.txt; cp $L/ok $D/TAR_MD5_VERIFIED.txt
printf 'N must-keep set, copied %s.\ntar/: one tar per source directory (its own files), paths relative to /opt. Restore: tar -xf <tar> -C /opt\nTAR_MD5_VERIFIED.txt: md5 at write and at read-back matched. MANIFEST_md5.txt: md5 of every source file on N.\nloose/: an earlier per-file copy that was stopped (too slow); partial.\n' "$(date -u +%F)" > $D/README.txt
log "done: $k of $n units verified, $b bad"
