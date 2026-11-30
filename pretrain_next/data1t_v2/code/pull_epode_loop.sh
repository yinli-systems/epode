#!/bin/bash
# hourly: pull Epode's decon/text (+.cdone) and MinHash signatures into the new pod (single rsync stream each)
cd /opt/fd1t; K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o BatchMode=yes -o StrictHostKeyChecking=no -p ${POD_PORT}"; H=root@${POD_IP}
while [ ! -f logs/pull_epode.stop ]; do
  nice -n 19 rsync -r --size-only -e "$K" --include '*/' --include 'part-*.jsonl.zst' --include '*.cdone' --exclude '*' $H:/opt/fd1t_e/decon/text/ /opt/fd1t/decon/text/
  nice -n 19 rsync -r --size-only -e "$K" $H:/opt/fd1t_e/dedup/sig/ /opt/fd1t/dedup/sig/
  echo "$(date -u +%T) pulled"; sleep 3600
done
