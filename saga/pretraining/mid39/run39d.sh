#!/bin/bash
# boolq_m39b (blind-verified labels) after the other CPU queues
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
while pgrep -f 'run39[abc].sh' > /dev/null; do sleep 30; done
nice -n 19 $PY b3_m39.py boolq_m39b >> m39/b3b.log 2>&1; echo "boolq_m39b rc=$?"
nice -n 19 $PY b2_m39.py >> m39/b2b.log 2>&1; echo "csmc_m39b rc=$?"
echo RUN39D_DONE
