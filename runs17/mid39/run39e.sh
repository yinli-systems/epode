#!/bin/bash
# csmc_m39b (blind-verified gold labels) after run39d
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
while pgrep -f 'run39[abcd].sh' > /dev/null; do sleep 30; done
nice -n 19 $PY b2_m39.py >> m39/b2b.log 2>&1; echo "csmc_m39b rc=$?"
echo RUN39E_DONE
