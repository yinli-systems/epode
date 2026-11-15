#!/bin/bash
# prose block; waits for the spec39c / b5 CPU chain of run39k
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
while pgrep -f 'spec39c.py|b5_m39.py' >/dev/null; do sleep 60; done
nice -n 19 $PY prose39.py howto 150000 >> m39/prose39.log 2>&1; echo "howto_m39 rc=$?"
nice -n 19 $PY prose39.py fwedu 4 >> m39/prose39.log 2>&1; echo "fwedu4b_m39 rc=$?"
echo RUN39P_DONE
