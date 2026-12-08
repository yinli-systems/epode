# Which MBPP / MBPP+ problems are in the mid39/mid41 training set code_mbpp_orig_m39 (decoded text, 2026-11-21).
# Positive control: the same matcher run on text built from MBPP test problems must find them.
import glob, json, re, numpy as np, datasets
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
ids = np.concatenate([np.fromfile(f, dtype=np.uint16) for f in sorted(glob.glob('/opt/ev/olmo/mbppdata/*.u16'))])
docs = [d for d in tok.decode(ids.tolist(), skip_special_tokens=False).split('<|eot|>') if d.strip()]
print('tokens', len(ids), 'docs', len(docs)); print('sample doc:', repr(docs[0][:300]))
norm = lambda s: re.sub(r'\s+', ' ', s.lower()).strip()
text = norm(' '.join(docs))
mb = {s: datasets.load_dataset('google-research-datasets/mbpp', 'full', split=s) for s in ('train', 'validation', 'test', 'prompt')}
plus = datasets.load_dataset('evalplus/mbppplus', split='test')
def found(prob, hay):
    t = norm(prob['text'] if 'text' in prob else prob['prompt'])
    a = norm(prob['test_list'][0]) if prob.get('test_list') else ''
    return (len(t) > 25 and t in hay) or (len(a) > 25 and a in hay)
for s, d in mb.items():
    print('MBPP %-10s %3d problems, found in training text: %d' % (s, len(d), sum(found(r, text) for r in d)))
pt = [found(r, text) for r in plus]
pid = [r['task_id'] for r in plus]
print('MBPP+ 378: found %d (from MBPP test split %d, from other splits %d)' % (sum(pt), sum(f for f, i in zip(pt, pid) if 11 <= i <= 510), sum(f for f, i in zip(pt, pid) if not 11 <= i <= 510)))
ctl = norm(' '.join(r['text'] + ' ' + r['code'] + ' ' + ' '.join(r['test_list']) for r in list(mb['test'])[:50]))
print('positive control: first 50 MBPP test problems written into a text -> found', sum(found(r, ctl) for r in list(mb['test'])[:50]), 'of 50')
json.dump(dict(found_plus_task_ids=[i for f, i in zip(pt, pid) if f]), open('/opt/ev/olmo/mbpp_overlap.json', 'w'))
