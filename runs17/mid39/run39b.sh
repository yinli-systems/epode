#!/bin/bash
# after run39a: rebuild the passage-based reading sets with passage-only decon (race_m39b, drop_m39b, coqa_m39b, squad_m39b)
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
while pgrep -f run39a.sh > /dev/null; do sleep 30; done
for s in race_m39b drop_m39b coqa_m39b squad_m39b; do nice -n 19 $PY b3_m39.py $s >> m39/b3b.log 2>&1; echo "$s rc=$?"; done
echo RUN39B_DONE
