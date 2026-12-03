#!/bin/bash
# push_venv_to_eval.sh (FLAGSHIP pod; 2026-12-03 01:10Z): the eval pod reads /workspace at only a few MB/s, but this pod reaches it at
# ~190 MB/s with 8 ssh streams. Push the md5-listed venv_omnitide.tar.zst (torch + transformers + lm-eval) in 16 pieces, re-assemble and
# md5-check it on the eval pod. Log: /opt/flag_setup/push_venv_to_eval.log
set -u; S=/opt/restore_stage; L=/opt/flag_setup/push_venv_to_eval.log; P=/opt/tmp/venv_parts
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -c aes128-gcm@openssh.com -p ${POD_PORT}"; H=root@${POD_IP}
rm -rf $P; mkdir -p $P; split -n 16 -d -a 2 $S/venv_omnitide.tar.zst $P/piece.
$K $H "mkdir -p /opt/eval_setup/venv_parts"
t0=$(date +%s); ls $P > /opt/tmp/vp.list; rm -f /opt/tmp/vp.part.*; split -n r/8 -d /opt/tmp/vp.list /opt/tmp/vp.part.
for f in /opt/tmp/vp.part.*; do nice -n 10 rsync --whole-file --inplace --files-from=$f -e "$K" $P/ $H:/opt/eval_setup/venv_parts/ >> $L 2>&1 & done; wait
m=$(cut -c1-32 $S/venv_omnitide.tar.zst.md5)
r=$($K $H "cd /opt/eval_setup && cat venv_parts/piece.* > venv_omnitide.tar.zst && [ \$(md5sum < venv_omnitide.tar.zst | cut -c1-32) = $m ] && rm -rf venv_parts && zstd -dc venv_omnitide.tar.zst | tar -xpf - -C / && echo VENV_OK || echo VENV_FAIL")
echo "$(date -u +%T) pushed in $(( $(date +%s) - t0 )) s: $r" >> $L; rm -rf $P
