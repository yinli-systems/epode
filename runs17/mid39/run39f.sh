#!/bin/bash
# replaces the waiting runners run39b..e (they waited on the slow code build for no reason): reading sets with passage-only
# decon, maths, blind-verified BoolQ and commonsense, one after another, now
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
for s in race_m39b drop_m39b coqa_m39b squad_m39b; do nice -n 19 $PY b3_m39.py $s >> m39/b3b.log 2>&1; echo "$s rc=$?"; done
for s in math gsm; do nice -n 19 $PY b4_m39.py $s >> m39/b4.log 2>&1; echo "$s rc=$?"; done
nice -n 19 $PY b3_m39.py boolq_m39b >> m39/b3b.log 2>&1; echo "boolq_m39b rc=$?"
nice -n 19 $PY b2_m39.py >> m39/b2b.log 2>&1; echo "csmc_m39b rc=$?"
echo RUN39F_DONE
