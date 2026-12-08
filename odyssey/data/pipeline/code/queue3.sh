#!/bin/bash
# wave 3: mid/anneal + long-doc sources
cd /opt/fd1t
Q="numinamath15:math:4 omr_concise:math:12 tulu3_sft:chat:4 gutenberg:en_ref:6 arxiv_papers:en_ref:6 doab:en_ref:4"
for q in $Q; do IFS=: read S G P <<< "$q"
  while [ $(pgrep -fc "run_source") -ge 9 ]; do sleep 60; done
  echo "$(date -u +%T) start $S"; nohup setsid bash code/run_source2.sh $S $G $P > logs/src_$S.log 2>&1 < /dev/null &
  sleep 30
done
