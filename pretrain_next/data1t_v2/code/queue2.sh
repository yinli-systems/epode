#!/bin/bash
# wave 2: started one by one when fewer than 7 sources are running (CPU budget cores 64-255).
cd /opt/fd1t
Q="fineweb_edu_s4_old:en_web:20 pes2o:en_ref:8 libretexts:en_ref:4 pressbooks:en_ref:4 opc_anneal_algo:code:4 opc_anneal_snippet:code:4 opc_anneal_qa:code:6 ultrafineweb_en_l1hq:en_web:20"
for q in $Q; do IFS=: read S G P <<< "$q"
  while [ $(pgrep -fc "run_source.sh") -ge 7 ]; do sleep 60; done
  echo "$(date -u +%T) start $S"; nohup setsid bash code/run_source.sh $S $G $P > logs/src_$S.log 2>&1 < /dev/null &
  sleep 30
done
