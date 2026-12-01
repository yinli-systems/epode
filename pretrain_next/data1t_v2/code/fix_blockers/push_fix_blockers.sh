#!/bin/bash
# push_fix_blockers.sh FILE... : copy local fix_blockers files to new pod /opt/fd1t/code/fix_blockers/ via Epode (/opt/xfer_push).
cd "$(dirname "$0")"; P=../../../tools/p_new2.sh
scp -q -P ${POD_PORT} -o StrictHostKeyChecking=no "$@" root@${POD_IP}:/opt/xfer_push/ || exit 1
L=""; for f in "$@"; do L="$L root@${POD_IP}:/opt/xfer_push/$(basename $f)"; done
$P "mkdir -p /opt/fd1t/code/fix_blockers; scp -q -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -P ${POD_PORT} $L /opt/fd1t/code/fix_blockers/ && cd /opt/fd1t/code/fix_blockers && md5sum $(for f in "$@"; do printf '%s ' $(basename $f); done)"
