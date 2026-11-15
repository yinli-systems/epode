#!/bin/bash
# block 1 chain v2: per-subject passages, English subtopics, gen (passage + knowledge mode), zhgen, verify, build
cd /opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python
[ -f m39/gen/gen_en.jsonl ] && mv m39/gen/gen_en.jsonl m39/gen/gen_en_v1_unused.jsonl
for st in passages topics_en gen zhgen verify build; do nice -n 10 $PY gen39.py $st >> m39/gen39.log 2>&1; echo "$st rc=$?"; done
echo RUN39G2_DONE
