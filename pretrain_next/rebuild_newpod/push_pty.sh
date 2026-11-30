#!/bin/bash
# push a local file to the new pod over the RunPod ssh PTY (heredoc of base64 lines; /workspace reads on the new pod can hang).
# usage: push_pty.sh LOCAL REMOTE
L=$1; R=$2
{ printf 'stty -echo; mkdir -p %s; base64 -d > %s <<'"'"'B64EOF'"'"'\n' "$(dirname $R)" "$R"; base64 -b 76 < "$L"; printf '\nB64EOF\necho __BEGIN__; md5sum %s; echo __END__; exit\n' "$R"; } | \
  ssh -tt -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30 ${POD_ID}@ssh.runpod.io -i $HOME/.ssh/id_ed25519 2>/dev/null | \
  tr -d '\r' | awk '/__END__$/{f=0} f{print} /__BEGIN__$/{f=1}'
md5 -q "$L"
