#!/bin/bash
# rp2.sh SCRIPT [TARDIR]: optionally upload TARDIR -> /opt/saga_loop/code, then run SCRIPT on pod; unique temp names per call
S="$1"; D="$2"; T=$$_$RANDOM
{
  echo "stty -echo; export PS1=; rm -f /tmp/_q$T.b64 /tmp/_t$T.b64"
  base64 < "$S" | fold -w 700 | sed "s#^#echo #; s#\$# >> /tmp/_q$T.b64#"
  if [ -n "$D" ]; then tar czf - -C "$D" . | base64 | fold -w 700 | sed "s#^#echo #; s#\$# >> /tmp/_t$T.b64#"
    echo "mkdir -p /opt/saga_loop/code && base64 -d /tmp/_t$T.b64 | tar xzf - -C /opt/saga_loop/code && chmod +x /opt/saga_loop/code/*.sh"; fi
  echo "base64 -d /tmp/_q$T.b64 > /tmp/_q$T.sh; echo __BEGIN__; bash /tmp/_q$T.sh 2>&1; echo __END__; rm -f /tmp/_q$T.*; exit"
} | ssh -tt -o ConnectTimeout=20 -o ServerAliveInterval=30 <POD>@<RUNPOD_PROXY> -i ~/.ssh/id_ed25519 2>&1 | tr -d '\r' | sed 's/\x1b\[[0-9;?]*[a-zA-Z]//g' | awk '/^__END__/{p=0} p{print} /^__BEGIN__/{p=1}'
