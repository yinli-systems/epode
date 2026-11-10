#!/bin/bash
# Keeps this pod's relay (relay18.py) running for the whole 7B run: run18.sh starts the relay only when it (re)starts
# the trainer, so a relay that died in between would silently end the exchange. Checks every 30 s.
# usage: relay_keep18.sh <worker>        log: logs/relay_keep18.log
R=/opt/keyframe-v12-20261106; cd $R; W=$1; ROOT=${KF18_ROOT:-/opt/outer18}; STORE=${KF18_STORE:-/workspace/keyframe_v12_20261106/outer18}; mkdir -p logs
while true; do
  if ! pgrep -f "[r]elay18.py --root $ROOT " >/dev/null; then
    nohup nice -n 15 python3 relay18.py --root $ROOT --store $STORE --me $W --run $R/runs7b/main >> logs/relay18.log 2>&1 < /dev/null &
    echo "$(date -u +%FT%T) relay was not running: started" >> logs/relay_keep18.log
  fi
  sleep 30
done
