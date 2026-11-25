#!/bin/bash
# R18 (copy of r18_driver.sh, 2026-11-25): the style part starts as soon as R17 is done, beside the resident R15 (UTIL 0.40 fits
# next to R15 0.55, and R15 is already loaded so the memory profiles do not collide); the hard-math thinking part waits for R15
# and then gets the whole GPU (UTIL 0.85): voice/cosplay/tone/over-refusal/system-rule/persona/stop data + hard (olympiad/AMC/AoPS) math distillation; after R17 data
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
waitmark R17_DATA
while pgrep -f "saga_loop/code/ev|lc_train.py|r1[4]_[a-z]*\.py|r17_[a-z]*\.py" >/dev/null; do sleep 30; done
logmd "R18_GEN_START (cosplay/tone/over-refusal/system-rule persistence/persona/stop + hard math)"
[ -s $L/data/big/r18_style.jsonl ] || UTIL=0.40 retry $PY_VLLM $L/code/r18_style.py $L/data/big/r18_style.jsonl > $L/logs/r18_style.log 2>&1
logmd "R18_DATA $(grep R18_DATA $L/logs/r18_style.log | tail -1 | cut -c1-300)"
python3 -c "
import json
S={'nm_olympiads','nm_synthetic_amc','nm_aops_forum','nm_amc_aime','nm_math'}
with open('$L/data/big/math_hard.jsonl','w') as f:
    for l in open('$L/data/big/math_big.jsonl'):
        if json.loads(l)['src'] in S: f.write(l)"
sed "s#/opt/saga_loop/data/big/math_big.jsonl#/opt/saga_loop/data/big/math_hard.jsonl#; s#R15_REASON#R18_MATHHARD#g" $L/code/r15_reason.py > $L/code/r18_mathhard.py
while pgrep -f "r15_reason.py" >/dev/null; do sleep 30; done
[ -s $L/data/big/r18_mathhard.jsonl ] || UTIL=0.85 retry $PY_VLLM $L/code/r18_mathhard.py $L/data/big/r18_mathhard.jsonl 16000 > $L/logs/r18_mathhard.log 2>&1
logmd "R18_MATHHARD $(grep R18_MATHHARD $L/logs/r18_mathhard.log | tail -1 | cut -c1-300)"
logmd "R18_GEN_DONE"
