#!/bin/bash
# runs ON the new pod (speedup agent 2026-12-01): copy the new pod's exact pipeline code + decon index to Epode /opt/fd1t_e/spd, print md5s both sides.
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 -p ${POD_PORT}"; H=root@${POD_IP}
S="scp -q -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -P ${POD_PORT}"; D=/opt/fd1t_e/spd/code
cd /opt/fd1t/code
$K $H "mkdir -p $D/pipeline/lib /opt/fd1t_e/spd/logs /opt/fd1t_e/spd/inbox /opt/fd1t_e/spd/done /opt/fd1t_e/spd/claim"
$S pipeline/filter_docs.py $H:$D/pipeline/filter_docs.py
$S pipeline/decontam.py pipeline/neardup_join.py $H:$D/pipeline/
$S pipeline/lib/quality_next.py pipeline/lib/normlib.py pipeline/lib/neardup_minhash.py $H:$D/pipeline/lib/
$S speedup/epode_spd_worker.py speedup/epode_spd_start.sh $H:$D/
[ "$($K $H "md5sum /opt/fd1t_e/spd/master_index13.npz 2>/dev/null | cut -c1-32")" = "$(md5sum /opt/fd1t/decon/master_index13.npz | cut -c1-32)" ] || nice -n 19 $S /opt/fd1t/decon/master_index13.npz $H:/opt/fd1t_e/spd/master_index13.npz
$K $H "ln -sfn /opt/pretrain_next/data1t_v2/code/pipeline/models $D/pipeline/models"
echo "== new pod"; md5sum pipeline/filter_docs.py pipeline/decontam.py pipeline/neardup_join.py pipeline/lib/quality_next.py pipeline/lib/normlib.py pipeline/models/lid218.bin /opt/fd1t/decon/master_index13.npz speedup/epode_spd_worker.py | cut -c1-32
echo "== epode"; $K $H "cd $D; md5sum pipeline/filter_docs.py pipeline/decontam.py pipeline/neardup_join.py pipeline/lib/quality_next.py pipeline/lib/normlib.py pipeline/models/lid218.bin /opt/fd1t_e/spd/master_index13.npz epode_spd_worker.py | cut -c1-32"
