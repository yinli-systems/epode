#!/bin/bash
# Priority copy of the model checkpoints, v2. v1 lost most chunks: the new pod's sshd drops connections opened in a burst
# (MaxStartups) and its wait ran in a pipe subshell. Here: connections opened 0.4 s apart, every chunk's exit code checked and
# retried, sha256 of every file compared after all chunks are really done; mtime copied only when the hash matches (so a later
# rsync quick check never hides a bad copy). The bin rsyncs are paused meanwhile.
X=/opt/saga_loop/xfer; LG=/opt/saga_loop/logs/xfer_newpod.log; J=$X/ckpt2; mkdir -p $J; rm -f $J/*
DST=root@<POD_IP>; SSH="ssh -i /root/.ssh/xfer_newpod -p <PORT> -c aes128-gcm@openssh.com -o ServerAliveInterval=30 -o ConnectTimeout=30"
say() { echo "$(date -u +%T) $*" >> $LG; }
mapfile -t L <<'EOF'
/opt/saga_loop/ckpt/x24q_tokfix_end.f16.pt:/opt/saga_loop/ckpt/x24q_tokfix_end.f16.pt
/opt/t18ev/final27/ckpt/x24q.f16.pt:/opt/t18ev/final27/ckpt/x24q.f16.pt
/opt/saga_chat/runs/chat2_x24q/step_000111.pt:/opt/saga_chat/runs/chat2_x24q/step_000111.pt
/opt/saga_chat/runs/chat5_x24q/step_000111.pt:/opt/saga_chat/runs/chat5_x24q/step_000111.pt
/opt/saga_chat/runs/coder2_x24q/step_000170.pt:/opt/saga_chat/runs/coder2_x24q/step_000170.pt
/opt/saga_chat/runs/coder4d_x24q/step_000034.pt:/opt/saga_chat/runs/coder4d_x24q/step_000034.pt
/opt/saga_chat/runs/dpo3m_x24q/step_000090.pt:/opt/saga_chat/runs/dpo3m_x24q/step_000090.pt
/opt/saga_chat/runs/sft5_x24q/step_000638.pt:/opt/saga_chat/runs/sft5_x24q/step_000638.pt
/opt/saga_chat/runs/tf_x24q_F3/step_000180.pt:/opt/saga_chat/runs/tf_x24q_F3/step_000180.pt
/dev/shm/runs/coder4_x24q/step_000086.pt:/opt/saga_chat/runs/coder4_x24q/step_000086.pt
/dev/shm/runs/pp_s1/step_000250.pt:/opt/saga_chat/runs/pp_s1/step_000250.pt
/dev/shm/runs/pp_s2/step_000300.pt:/opt/saga_chat/runs/pp_s2/step_000300.pt
/opt/saga_loop/dl/qwen38_flash_next_nvfp4/model-fp8-mtp-ple.safetensors:/opt/saga_loop/dl/qwen38_flash_next_nvfp4/model-fp8-mtp-ple.safetensors
EOF
mapfile -t RS < <(pgrep -f "^rsync -a --files-from=$X/bin_"); [ ${#RS[@]} -gt 0 ] && kill -STOP "${RS[@]}"
say "ckpt v2: paused ${#RS[@]} rsyncs; ${#L[@]} files"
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
  say "ckpt v2 try $try: ${#JOBS[@]} chunks, ${#FAIL[@]} failed"
  [ ${#FAIL[@]} -eq 0 ] && break; JOBS=("${FAIL[@]}"); sleep 10
done
# verify every file, both sides in parallel (no pipe subshells)
: > $X/ckpt_sha2.log; PIDS=()
for e in "${L[@]}"; do
  ( s=${e%%:*}; d=${e#*:}; a=$(sha256sum $s | cut -c1-64); b=$($SSH $DST "sha256sum $d" | cut -c1-64)
    if [ "$a" = "$b" ]; then $SSH $DST "touch -d @$(stat -c %Y $s) $d"; echo "OK $d" >> $X/ckpt_sha2.log; else echo "BAD $d $a $b" >> $X/ckpt_sha2.log; fi ) &
  PIDS+=($!); sleep 0.4
done
for p in "${PIDS[@]}"; do wait $p; done
for r in coder4_x24q pp_s1 pp_s2; do rsync -a -e "$SSH" /dev/shm/runs/$r/log.jsonl $DST:/opt/saga_chat/runs/$r/ 2>/dev/null; done
[ ${#RS[@]} -gt 0 ] && kill -CONT "${RS[@]}"
say "ckpt v2 sha256: $(grep -c ^OK $X/ckpt_sha2.log) OK, $(grep -c ^BAD $X/ckpt_sha2.log) BAD; rsyncs resumed"
say CKPT2_DONE
