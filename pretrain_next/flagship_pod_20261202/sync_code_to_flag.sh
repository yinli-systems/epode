#!/bin/bash
# sync_code_to_flag.sh (runs on the DATA pod x0e863sm2w0ern; 2026-12-02 ~18:10Z): overlay the latest training code on the flagship pod
# after its stack restore (the /workspace tars are from 12-01; launch scripts, make_mix, gate_v3_champ_120.json etc. changed since).
# Pod-to-pod over the xfer key (~10 MB/s). Big data dirs are excluded (dense1b runs/reels, evalsci models, rebuild_owner, deps come from tars).
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -c aes128-gcm@openssh.com -p ${POD_PORT}"
H=root@${POD_IP}; L=/opt/pretrain_next/checks/sync_code_to_flag.log; say(){ echo "$(date -u +%T) $*" >> $L; }
until $K $H 'grep -q "restore_stack done" /opt/flag_setup/restore.log'; do sleep 30; done
say "flag stack restored; overlaying code"
RS=(nice -n 10 rsync -rlt --no-perms --no-owner --no-group -e "$K")
"${RS[@]}" --exclude=dense1b_20261202 --exclude=evalsci --exclude=rebuild_owner --exclude=deps --exclude='*.pt' /opt/pretrain_next/ $H:/opt/pretrain_next/ >> $L 2>&1; say "pretrain_next rc=$?"
"${RS[@]}" --exclude=dense1b_20261202/runs --exclude=dense1b_20261202/reels* --exclude=dense1b_20261202/eval_ckpts --exclude='*.pt' \
   --include='dense1b_20261202/***' --exclude='*' /opt/pretrain_next/ $H:/opt/pretrain_next/ >> $L 2>&1; say "dense1b scripts rc=$?"
$K $H 'mkdir -p /opt/fd1t /opt/fd1t_audit_20261201'
"${RS[@]}" --exclude='logs/' --exclude='__pycache__/' /opt/fd1t/code/ $H:/opt/fd1t/code/ >> $L 2>&1; say "fd1t/code rc=$?"
"${RS[@]}" /opt/fd1t/tok/ $H:/opt/fd1t/tok/ >> $L 2>&1; say "fd1t/tok rc=$?"
"${RS[@]}" /opt/fd1t_audit_20261201/code/ $H:/opt/fd1t_audit_20261201/code/ >> $L 2>&1; say "audit code rc=$?"
$K $H 'ls -la /opt/pretrain_next/extreme_tp_20261129/results/gate_v3_champ_120.json /opt/fd1t/code/fix_blockers/launch_1t/launch_extreme_v3_prod.1T.sh /opt/fd1t/tok/bpe65536_r1.json' >> $L 2>&1
say "SYNC_CODE_DONE"
