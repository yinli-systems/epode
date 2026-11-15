#!/bin/bash
# mid39 builds that need no API: blocks 3, 2, 5 (CPU only, nice 19, 16 processes); one log per block
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
nice -n 19 $PY b3_m39.py all > m39/b3.log 2>&1; echo "B3 rc=$?"
nice -n 19 $PY b2_m39.py > m39/b2.log 2>&1; echo "B2 rc=$?"
nice -n 19 $PY b5_m39.py 0,1,2,3,4 > m39/b5.log 2>&1; echo "B5 rc=$?"
echo RUN39A_DONE
