#!/bin/bash
# klrun.sh TAG PSTOP "OVERRIDES": launch a prof run on the kl pod fully detached (ssh returns at once)
ssh -o ConnectTimeout=15 -p ${POD_PORT} -i $HOME/.ssh/id_ed25519 root@${POD_IP} "cd /opt/kl && (TAG=$1 PSTOP=$2 OVERRIDES='$3' setsid nohup bash run_kl.sh prof > prof_launch$1.out 2>&1 < /dev/null &) ; echo launched $1" < /dev/null
