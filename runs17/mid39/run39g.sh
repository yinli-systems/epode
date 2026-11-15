#!/bin/bash
# block 1 chain: regenerate the short world_religions term list, then passages -> gen -> zhgen -> verify -> build
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python
$PY -c "import json;p='/opt/t18/weak/m39/gen/terms.json';T=json.load(open(p));T.pop('mmlu:world_religions',None);json.dump(T,open(p,'w'))"
for st in terms passages gen zhgen verify build; do nice -n 10 $PY gen39.py $st >> m39/gen39.log 2>&1; echo "$st rc=$?"; done
echo RUN39G_DONE
