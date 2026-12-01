#!/usr/bin/env python3
"""Build the FROZEN main eval set (main_v1): fixed snapshot of code / quality English web / maths / Chinese
sampled from /opt/fd1t/reels_s1/heldout_v1 (13-gram decontaminated vs 120 bench sets; excluded from all training reels).
Run once. Never regenerate: the md5s in manifest.json are the identity of the set. Refuses to overwrite."""
import json, hashlib, random, os, sys
SRC = '/opt/fd1t/reels_s1/heldout_v1'; OUT = sys.argv[1]; SEED = 20261201
PLAN = [  # slice, source file, n docs, lang, domain, headline group
    ('code',       'code.jsonl',     400, 'python', 'code',     'code'),
    ('web_fwedu',  'fwedu4.jsonl',   200, 'en',     'web',      'en'),
    ('web_nemohq', 'nemohq.jsonl',   200, 'en',     'web',      'en'),
    ('web_dclm',   'dclm.jsonl',     200, 'en',     'web',      'en'),
    ('math_web',   'math_web.jsonl', 400, 'en',     'math',     'math'),
    ('zh_web',     'zh.jsonl',       400, 'zh',     'zh_web',   'zh')]
if os.path.exists(f'{OUT}/manifest.json'): sys.exit('main_v1 already built: frozen, refusing to overwrite')
os.makedirs(f'{OUT}/lm', exist_ok=True)
man = {'name': 'main_v1', 'seed': SEED, 'source': SRC, 'frozen': True,
       'headline': 'main_bpb = mean over groups {code,en,math,zh} of group BPB; group = mean of its slices',
       'groups': {}, 'slices': {}}
for sl, fn, n, lang, dom, grp in PLAN:
    docs = [json.loads(l) for l in open(f'{SRC}/{fn}')]
    docs = [d if isinstance(d, str) else d.get('text', '') for d in docs]
    docs = sorted(set(d for d in docs if 500 <= len(d.encode()) <= 60000))   # sorted = order-independent of source
    rnd = random.Random(f'{SEED}-{sl}'); pick = rnd.sample(docs, n)
    p = f'{OUT}/lm/{sl}.b4k.jsonl'
    with open(p, 'w') as f:
        for t in pick: f.write(json.dumps({'text': t, 'lang': lang, 'domain': dom}, ensure_ascii=False) + '\n')
    md5 = hashlib.md5(open(p, 'rb').read()).hexdigest()
    man['slices'][sl] = {'file': f'lm/{sl}.b4k.jsonl', 'n': n, 'src': fn, 'pool': len(docs), 'lang': lang,
                         'domain': dom, 'group': grp, 'bytes': sum(len(t.encode()) for t in pick), 'md5': md5}
    man['groups'].setdefault(grp, []).append(sl); print(sl, n, len(docs), md5)
json.dump(man, open(f'{OUT}/manifest.json', 'w'), indent=1, ensure_ascii=False)
