#!/bin/bash
# after the full life29 build: decon30 test13 refilter into stage30, repack, 120 random final docs for the audit
W=/opt/t18/weak; PY=/opt/omni-tide-20261102/.venv/bin/python
until grep -q LIFE29_RUN_DONE $W/life29_full.log 2>/dev/null; do sleep 60; done
cd $W; export KF19_ROOT=$W/kf KF19_TOK=/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json TOKENIZERS_PARALLELISM=false
nice -n 10 $PY refilter30.py life29 $W/stage30 "$W/life29/full/r*/out/w0/life29/part_*.u16" "$W/life29/full/r*/out/w1/life29/part_*.u16" > $W/refilter_life29.log 2>&1
$PY pack30.py > $W/pack30.log 2>&1
$PY - <<'PY' > $W/life29_final_samples.log 2>&1
import glob, random, json, numpy as np
from tokenizers import Tokenizer
tk = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); rng = random.Random(29)
ps = sorted(glob.glob('/opt/t18/weak/stage30/w*/life29/part_*.u16')); out = []
for p in rng.sample(ps, min(6, len(ps))):
    a = np.fromfile(p, dtype=np.uint16); cut = np.where(a == 0)[0]
    for i in rng.sample(range(len(cut) - 1), 20):
        if cut[i + 1] > cut[i] + 1: out.append(tk.decode(a[cut[i] + 1:cut[i + 1]].tolist()))
with open('/opt/t18/weak/life29_final_samples.jsonl', 'w') as f:
    for t in out: f.write(json.dumps({'text': t}, ensure_ascii=False) + '\n')
print('samples', len(out))
PY
echo LIFE_FINAL_DONE >> $W/life29_final.log
