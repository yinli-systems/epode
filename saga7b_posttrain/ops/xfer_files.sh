#!/bin/bash
# Priority copy of the model checkpoints, v2. v1 lost most chunks: the new pod's sshd drops connections opened in a burst
# (MaxStartups) and its wait ran in a pipe subshell. Here: connections opened 0.4 s apart, every chunk's exit code checked and
# retried, sha256 of every file compared after all chunks are really done; mtime copied only when the hash matches (so a later
# rsync quick check never hides a bad copy). The bin rsyncs are paused meanwhile.
X=/opt/saga_loop/xfer; LG=/opt/saga_loop/logs/xfer_newpod.log; J=$X/files_$$; mkdir -p $J; rm -f $J/*
DST=root@<POD_IP>; SSH="ssh -i /root/.ssh/xfer_newpod -p <PORT> -c aes128-gcm@openssh.com -o ServerAliveInterval=30 -o ConnectTimeout=30"
say() { echo "$(date -u +%T) $*" >> $LG; }
L=("$@")   # src:dst pairs from the command line
RS=()
say "files: paused ${#RS[@]} rsyncs; ${#L[@]} files"
BS=$((1<<20)); JOBS=()
for e in "${L[@]}"; do
  s=${e%%:*}; d=${e#*:}; S=$(stat -c %s $s); N=4; [ $S -gt 20000000000 ] && N=16; CB=$(( S / N / BS + 1 ))
  $SSH $DST "mkdir -p $(dirname $d); [ \"\$(stat -c %s $d 2>/dev/null)\" = $S ] || truncate -s $S $d"; sleep 0.4
  for k in $(seq 0 $((N-1))); do JOBS+=("$s|$d|$((k*CB))|$CB"); done
done
run_job() {   # src|dst|skip_MB|count_MB ; writes rc to $J/<id>.rc
  IFS='|' read s d sk ct <<< "$1"; id=$(echo "$1" | md5sum | cut -c1-12)
  dd if=$s bs=$BS skip=$sk count=$ct 2>/dev/null | $SSH $DST "dd of=$d bs=$BS seek=$sk conv=notrunc 2>/dev/null"
  r=("${PIPESTATUS[@]}"); echo "${r[0]} ${r[1]}" > $J/$id.rc
}
for try in 1 2 3; do
  PIDS=()
  for j in "${JOBS[@]}"; do run_job "$j" & PIDS+=($!); sleep 0.4; done
  for p in "${PIDS[@]}"; do wait $p; done
  FAIL=()
  for j in "${JOBS[@]}"; do id=$(echo "$j" | md5sum | cut -c1-12); [ "$(cat $J/$id.rc 2>/dev/null)" = "0 0" ] || FAIL+=("$j"); done
  say "files try $try: ${#JOBS[@]} chunks, ${#FAIL[@]} failed"
  [ ${#FAIL[@]} -eq 0 ] && break; JOBS=("${FAIL[@]}"); sleep 10
done
# verify every file, both sides in parallel (no pipe subshells)
: > $X/files_sha_$$.log; PIDS=()
for e in "${L[@]}"; do
  ( s=${e%%:*}; d=${e#*:}; a=$(sha256sum $s | cut -c1-64); b=$($SSH $DST "sha256sum $d" | cut -c1-64)
    if [ "$a" = "$b" ]; then $SSH $DST "touch -d @$(stat -c %Y $s) $d"; echo "OK $d" >> $X/files_sha_$$.log; else echo "BAD $d $a $b" >> $X/files_sha_$$.log; fi ) &
  PIDS+=($!); sleep 0.4
done
for p in "${PIDS[@]}"; do wait $p; done
[ ${#RS[@]} -gt 0 ] && kill -CONT "${RS[@]}"
say "files sha256: $(grep -c ^OK $X/files_sha_$$.log) OK, $(grep -c ^BAD $X/files_sha_$$.log) BAD; rsyncs resumed"
say FILES_DONE
