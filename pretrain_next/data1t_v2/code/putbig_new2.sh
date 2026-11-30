#!/bin/bash
# putbig_new2.sh LOCAL REMOTE : stream a file (gzip+base64, 76-char lines) through the RunPod proxy PTY stdin.
T=$(mktemp); gzip -c "$1" | base64 -b 76 > $T 2>/dev/null || gzip -c "$1" | base64 -w 76 > $T; N=$(wc -l < $T)
{ printf 'stty -echo; mkdir -p %s; head -n %d | base64 -d | gunzip > %s; echo __B__; wc -c %s; echo __E__; exit\n' "$(dirname $2)" $N "$2" "$2"; sleep 2; cat $T; } | \
  ssh -tt -o StrictHostKeyChecking=no ${POD_ID}@ssh.runpod.io -i $HOME/.ssh/id_ed25519 2>/dev/null | tr -d '\r' | awk '/__E__$/{f=0} f{print} /__B__$/{f=1}'
rm $T
