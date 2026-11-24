#!/bin/bash
# R19 long-context task data (64k-128k): book QA, multi-doc QA (zh/en), very long multi-session memory, book summary; + convert LongMagpie
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
waitmark R18_GEN_DONE
while pgrep -f "saga_loop/code/ev|lc_train.py|r1[4-8]_[a-z]*\.py" >/dev/null; do sleep 30; done
logmd "R19_GEN_START (128k tasks: whole-book QA, multi-doc QA zh/en, long multi-session memory, book summaries)"
python3 - <<'PY'
import json, random
R = random.Random(1); n = 0
with open('/opt/saga_loop/data/big/longmagpie.jsonl', 'w') as g:
    for l in open('/opt/saga_loop/dl/long/caskcsg__LongMagpie_multidoc_longcontext_dataset/LongMagpie_multidoc_longcontext_dataset.jsonl'):
        r = json.loads(l)
        if isinstance(r, list) and len(r) >= 2 and len(r[0].get('content', '')) > 40000 and R.random() < 0.25:
            g.write(json.dumps(dict(src='longmagpie', messages=r), ensure_ascii=False) + '\n'); n += 1
        if n >= 20000: break
print('MAGPIE', n)
PY
[ -s $L/data/big/r19_long.jsonl ] || UTIL=0.42 retry $PY_VLLM $L/code/r19_long.py $L/data/big/r19_long.jsonl > $L/logs/r19_long.log 2>&1
logmd "R19_DATA $(grep R19_DATA $L/logs/r19_long.log | tail -1 | cut -c1-300)"
logmd "R19_DONE"
