#!/bin/bash
# Runs on the operator's machine (needs an ssh agent holding the pod key): every 2 minutes, sends each pod's newly exported
# model file (/opt/t18/xw/<N|M>_<step>.f16.pt without a sent_ marker) straight to the other pod (xw_send.sh over a
# forwarded agent: no key is ever stored on a pod), then writes the sent_ marker on the source.
# usage: N_HOST=.. N_PORT=.. M_HOST=.. M_PORT=.. [XW=/opt/t18/xw6] xw_relay_local.sh
XW=${XW:-/opt/t18/xw}
O="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $HOME/.ssh/id_ed25519"
while true; do
  for side in N M; do
    if [ $side = N ]; then H=$N_HOST; P=$N_PORT; TH=$M_HOST; TP=$M_PORT; else H=$M_HOST; P=$M_PORT; TH=$N_HOST; TP=$N_PORT; fi
    for f in $(ssh $O -p $P root@$H "cd $XW 2>/dev/null && for f in ${side}_*.f16.pt; do [ -s \$f ] || continue; s=\${f#*_}; s=\${s%%.*}; [ -e sent_${side}_\$s ] || echo \$f; done" 2>/dev/null); do
      s=${f#*_}; s=${s%%.*}
      r=$(ssh -A $O -p $P root@$H "bash /opt/t18/xw_send.sh $f $TH $TP 8 $XW" 2>&1 | tail -1)
      echo "$(date -u +%FT%T) $side $f: $r"
      case "$r" in *XW_SEND_OK*|*"already has it"*) ssh $O -p $P root@$H "touch $XW/sent_${side}_$s" ;; esac
    done
  done
  sleep 120
done
