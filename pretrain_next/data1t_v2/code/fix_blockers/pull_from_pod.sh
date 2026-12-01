#!/bin/bash
# pull_from_pod.sh REMOTE_PATH LOCAL_DIR : new pod -> Epode /opt/xfer_push -> local (small files only).
P=$(dirname "$0")/../../../tools/p_new2.sh; b=$(basename "$1")
$P "scp -q -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -P ${POD_PORT} $1 root@${POD_IP}:/opt/xfer_push/pull_$b && echo sent"
scp -q -P ${POD_PORT} -o StrictHostKeyChecking=no root@${POD_IP}:/opt/xfer_push/pull_$b "$2/$b" && ls -la "$2/$b"
