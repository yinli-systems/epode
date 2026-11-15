#!/bin/bash
# block 4 (maths, train splits) after run39b
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
while pgrep -f run39b.sh > /dev/null || pgrep -f run39a.sh > /dev/null; do sleep 30; done
for s in math gsm; do nice -n 19 $PY b4_m39.py $s >> m39/b4.log 2>&1; echo "$s rc=$?"; done
echo RUN39C_DONE
