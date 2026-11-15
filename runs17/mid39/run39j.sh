#!/bin/bash
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
nice -n 19 $PY judge39.py drop >> m39/judge39.log 2>&1; echo "drop_m39c rc=$?"
nice -n 19 $PY judge39.py openr1 15000 >> m39/judge39.log 2>&1; echo "openr1_m39 rc=$?"
echo RUN39J_DONE
