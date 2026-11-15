"""positive control of decon39: per test set, 200 items (question + full text) planted in filler, through finalize's own check;
negative control: train-split questions of SQuAD, BoolQ, RACE, GSM8K (should be low)."""
import os, sys, json, random, collections
sys.path.insert(0, '/opt/t18/weak')
import m39lib as L
L._init(); D = L._D; R = random.Random(1)
fill = 'People in the town often talk about the weather and their plans for the weekend with friends and family. '
by = collections.defaultdict(list)
for i, (s, q, f) in enumerate(D.it): by[s].append(i)
low = []
for s, ix in sorted(by.items()):
    sm = R.sample(ix, min(200, len(ix))); hq = hf = 0
    for i in sm:
        _, q, f = D.it[i]
        hq += L._chk((fill + q + ' ' + fill, [q]))[0] >= 0          # as a QA item (question known)
        hf += L._chk((fill + f + ' ' + fill, []))[0] >= 0           # as plain text (13-gram only)
    r1, r2 = 100 * hq / len(sm), 100 * hf / len(sm)
    print(f'POS {s:26s} n={len(sm):3d} question-level {r1:5.1f}%  text-only 13-gram {r2:5.1f}%', flush=True)
    if r1 < 95: low.append((s, r1))
os.environ.update(HF_HOME='/opt/hf17', HF_DATASETS_OFFLINE='1', HF_HUB_OFFLINE='1')
from decon39 import ld
for name, rows, fq in (('squad train', ld('rajpurkar/squad', split='train'), lambda r: r['question']), ('boolq train', ld('google/boolq', split='train'), lambda r: r['question']),
                       ('gsm8k train', ld('openai/gsm8k', 'main', split='train'), lambda r: r['question'])):
    qs = [fq(r) for r in list(rows)[:1000]]
    print(f'NEG {name}: flagged {100 * sum(L._chk((q, [q]))[0] >= 0 for q in qs) / len(qs):.2f}%', flush=True)
print('LOW', low)
