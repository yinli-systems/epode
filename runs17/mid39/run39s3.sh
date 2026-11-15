#!/bin/bash
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
while pgrep -f run39s2.sh > /dev/null; do sleep 30; done
nice -n 19 $PY spec39.py specb 200000 >> m39/spec.log 2>&1; echo "specb rc=$?"
echo RUN39S3_DONE
