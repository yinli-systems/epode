#!/bin/bash
# push local data1t_v2/code to new pod /opt/fd1t/code via the RunPod proxy (base64 in chunks; proxy has no scp).
cd "$(dirname "$0")"
T=$(mktemp); COPYFILE_DISABLE=1 tar czf $T --exclude __pycache__ --exclude '*.bin' . ; B=$(base64 < $T | tr -d '\n'); rm $T
P=../../tools/p_new2.sh
$P 'mkdir -p /opt/fd1t/code; rm -f /tmp/fd1t_code.b64'
for ((i=0;i<${#B};i+=3000)); do $P "printf %s '${B:$i:3000}' >> /tmp/fd1t_code.b64" ; done
$P 'base64 -d /tmp/fd1t_code.b64 | tar xzf - -C /opt/fd1t/code && echo PUSHED $(ls /opt/fd1t/code | wc -l)'
