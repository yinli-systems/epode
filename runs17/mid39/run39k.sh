#!/bin/bash
# replaces run39j's openr1 15000 step (budget); CPU chain runs now, the API judge waits for judge39 drop to finish
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
( nice -n 19 $PY spec39c.py 60000 >> m39/spec39c.log 2>&1; echo "spec39c rc=$?"
  B5_GMIN=0.9 B5_SUF=d nice -n 19 $PY b5_m39.py 0,1,2,3,4 >> m39/b5d.log 2>&1; echo "code_m39d rc=$?" ) &
while kill -0 506881 2>/dev/null; do sleep 30; done
nice -n 19 $PY judge39b.py omr 8000 >> m39/judge39b.log 2>&1; echo "omr_m39j rc=$?"
wait; echo RUN39K_DONE
