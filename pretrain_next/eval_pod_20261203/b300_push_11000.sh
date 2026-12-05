#!/bin/bash
# b300_push_11000.sh:
# copy the eval stack to the 1x B300 peer-eval pod (${POD_IP}:41296) and export + push the step-11000 checkpoint there.
# Runs at nice 19 / idle IO on cores 0-21 (training first), same as ckpt_eval_watch.sh. Log /opt/flag_setup/b300_push.log
set -u; L=/opt/flag_setup/b300_push.log; say(){ echo "$(date -u +%T) $*" >> $L; }
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -c aes128-gcm@openssh.com"
P="$K -p <PORT> root@${POD_IP}"; E="$K -p ${POD_PORT} root@${POD_IP}"
T="nice -n 19 ionice -c3 taskset -c 0-21"
S=0011000; X=/opt/flag_eval_export_b300; mkdir -p $X
say "start"
# 1 eval venv (8.1 GB) + tokenizer
( $T tar -C / -cf - opt/omni-tide-20261102/.venv opt/keyframe-v12-20261106/tok17/bpe65536_r1.json | $P "tar -C / -xf - && echo VENV_OK" >> $L 2>&1; say "venv done" ) &
# 2 eval code from the eval pod (scripts, model ports, config, task sizes)
( $E "cd /opt/flag_eval && tar -cf - *.py model model_np2 full_C.json task_sizes.json" | $P "mkdir -p /opt/flag_eval && tar -C /opt/flag_eval -xf - && echo CODE_OK" >> $L 2>&1; say "code done" ) &
# 3 checkpoint: export (bf16 weights) then 16 pieces over 8 streams, re-assembled + md5 checked on the B300 pod
$T /opt/te-venv/bin/python /opt/flag_setup/export_eval_ckpt.py /opt/pretrain_next/flagship_1t_run/step_$S.pt $X/step_$S.pt >> $L 2>&1 || { say EXPORT_FAIL; exit 1; }
m=$($T md5sum < $X/step_$S.pt | cut -c1-32); PD=$X/parts; rm -rf $PD; mkdir -p $PD; $T split -n 16 -d -a 2 $X/step_$S.pt $PD/piece.
$P "mkdir -p /opt/flag_eval/ckpt/parts_$S"; t0=$(date +%s)
ls $PD > $X/pl; rm -f $X/pl.part.*; split -n r/8 -d $X/pl $X/pl.part.
for f in $X/pl.part.*; do $T rsync --whole-file --inplace --files-from=$f -e "$K -p <PORT>" $PD/ root@${POD_IP}:/opt/flag_eval/ckpt/parts_$S/ >> $L 2>&1 & done; wait
r=$($P "cd /opt/flag_eval/ckpt && cat parts_$S/piece.* > step_$S.pt.tmp && [ \$(md5sum < step_$S.pt.tmp | cut -c1-32) = $m ] && mv step_$S.pt.tmp step_$S.pt && rm -rf parts_$S && echo OK || echo FAIL")
say "ckpt pushed in $(( $(date +%s) - t0 )) s, md5 $r"
[ "$r" = OK ] && rm -rf $PD $X/step_$S.pt $X/pl*
wait; say "ALL_DONE"
