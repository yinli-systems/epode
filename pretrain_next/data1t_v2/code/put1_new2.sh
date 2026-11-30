#!/bin/bash
# put1_new2.sh LOCAL_FILE REMOTE_PATH : copy one small file to the new pod through the RunPod proxy (gzip+base64, 3000-char chunks)
P=$(dirname "$0")/../../tools/p_new2.sh; B=$(gzip -c "$1" | base64 | tr -d '\n'); $P "rm -f /tmp/put1.b64"
for ((i=0;i<${#B};i+=3000)); do $P "printf %s '${B:$i:3000}' >> /tmp/put1.b64"; done
$P "mkdir -p $(dirname $2); base64 -d /tmp/put1.b64 | gunzip > $2 && wc -c $2"
