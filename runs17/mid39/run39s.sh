#!/bin/bash
# new knowledge sources: Specialized-v1.1 (5 configs, 60k rows each), TextbookReasoning (150k rows)
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
nice -n 19 $PY spec39.py spec 60000 >> m39/spec.log 2>&1; echo "spec rc=$?"
nice -n 19 $PY spec39.py tbr 150000 >> m39/spec.log 2>&1; echo "tbr rc=$?"
echo RUN39S_DONE
