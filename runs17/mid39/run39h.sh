#!/bin/bash
# v2 rebuilds after run39f: math_m39b (numbers-aware decon), code_doc_m39c / code_mbpp_m39c (literal asserts, no Markdown,
# GPT pass >= 30%, HumanEval look-alikes dropped)
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python; export M39_PROCS=16
while pgrep -f run39f.sh > /dev/null; do sleep 30; done
nice -n 19 $PY b4_m39.py math >> m39/b4.log 2>&1; echo "math_m39b rc=$?"
nice -n 19 $PY b5_m39.py 0,1,2,3,4 >> m39/b5c.log 2>&1; echo "code_m39c rc=$?"
echo RUN39H_DONE
