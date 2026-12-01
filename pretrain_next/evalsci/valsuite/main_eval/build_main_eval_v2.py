#!/usr/bin/env python3
"""main_v2: FROZEN main eval set, quality-filtered, 4 headline groups x (typical + premium) slices.
Source /opt/fd1t/reels_s1/heldout_v1 (master_index13 decon vs 120 bench sets, excluded from all training reels).
Run once; refuses to overwrite. usage: build_main_eval_v2.py OUT_DIR"""
import json, hashlib, random, os, re, sys, collections
SRC = '/opt/fd1t/reels_s1/heldout_v1'; OUT = sys.argv[1]; SEED = 20261202
BOILER = re.compile(r'(Posts:|Joined:|Email us|discount|Click here|cookie|All rights reserved|Copyright ©|Name: ___|'
                    r'Subscribe|Sign up|Log in|\[br\]|Add to cart|Read more|Share this|Advertisement|点击|免责声明|版权所有|广告)', re.I)
CODEEND = re.compile(r'[;{}):,\]]\s*$')
def lines(t): return [l for l in t.split('\n') if l.strip()]
def rep_ratio(L): return 1 - len(set(L)) / max(1, len(L))
def cjk(t): return sum('一' <= c <= '鿿' for c in t) / max(1, len(t))
def ok_common(t, lo=800, hi=60000):
    b = len(t.encode());  L = lines(t)
    if not (lo <= b <= hi) or len(L) < 3: return False
    if rep_ratio(L) > 0.15: return False
    if len(BOILER.findall(t)) > 1: return False
    if sum(c == '�' for c in t): return False
    return True
def ok_code(t):  # code: braces/blank-ish lines repeat legitimately and licence headers are fine
    b = len(t.encode()); L = [l.strip() for l in lines(t) if len(l.strip()) > 8]
    return 800 <= b <= 60000 and len(L) >= 10 and rep_ratio(L) < 0.3 and '\ufffd' not in t and max(map(len, t.split('\n'))) < 400
def prose(t):  # few very short lines, mostly letters
    L = lines(t); short = sum(len(l) < 25 for l in L) / len(L)
    return short < 0.35
def is_src(t):  # real source file, not a markdown rewrite
    L = lines(t)
    if re.match(r'\s*#+ [A-Z][^\n]*\n\n[A-Z]', t): return False   # markdown title + prose = a rewrite, not a file
    if '```' in t: return False
    codey = sum(bool(CODEEND.search(l)) or l.startswith(('    ', '\t')) for l in L) / len(L)
    return codey > 0.35
CAP = 5000   # bytes: every model (2048-token ctx, any tokenizer) scores the identical, untruncated text
def trim(t):
    b = t.encode()
    if len(b) <= CAP: return t
    c = b[:CAP].decode('utf-8', 'ignore'); k = c.rfind('\n')
    return c[:k] if k >= 1500 else c
def is_doc(t): return t.count('```') >= 2 and prose('\n'.join(l for l in t.split('\n') if not l.startswith(' ')))
F = {  # slice: (file, n, lang, domain, group, filter)
    'code_src':   ('code_src.jsonl', 700, 'python', 'code',  'code', lambda t: ok_code(t) and is_src(t)),
    'code_doc':   ('code.jsonl',     500, 'python', 'code',  'code', lambda t: ok_common(t) and is_doc(t)),
    'web_fwedu':  ('fwedu4.jsonl',   300, 'en', 'web',   'en', lambda t: ok_common(t) and prose(t)),
    'web_nemohq': ('nemohq.jsonl',   300, 'en', 'web',   'en', lambda t: ok_common(t) and prose(t)),
    'web_dclm':   ('dclm.jsonl',     300, 'en', 'web',   'en', lambda t: ok_common(t) and prose(t)),
    'en_wiki':    ('wiki.jsonl',     300, 'en', 'ref',   'en', lambda t: ok_common(t) and prose(t)),
    'en_sci':     ('sci.jsonl',      300, 'en', 'sci',   'en', lambda t: ok_common(t, 2000, 120000)),
    'math_web':   ('math_web.jsonl', 600, 'en', 'math',  'math', lambda t: ok_common(t) and ('$' in t or '\\(' in t) and 'Forum' not in t[:300]),
    'math_syn':   ('math_syn.jsonl', 400, 'en', 'math',  'math', lambda t: ok_common(t)),
    'zh_web':     ('zh.jsonl',       700, 'zh', 'zh_web', 'zh', lambda t: ok_common(t, 600) and cjk(t) > 0.5 and prose(t)),
    'zh_ref':     ('zh_ref.jsonl',   300, 'zh', 'zh_ref', 'zh', lambda t: ok_common(t, 600) and cjk(t) > 0.4),
}
if os.path.exists(f'{OUT}/manifest.json'): sys.exit('main_v2 already built: frozen, refusing to overwrite')
os.makedirs(f'{OUT}/lm', exist_ok=True); cache = {}; used = set()
man = {'name': 'main_v2', 'seed': SEED, 'source': SRC, 'frozen': True,
       'cap_bytes': CAP, 'score_with': '--blocks lm --max-len 2048 (no doc is truncated by any tokenizer >=2.5 B/token)',
       'headline': 'main_bpb = mean over {code,en,math,zh} of group BPB; group BPB = mean of its slice BPBs (byte-weighted within slice)',
       'groups': {}, 'slices': {}}
for sl, (fn, n, lang, dom, grp, flt) in F.items():
    if fn not in cache:
        d = os.environ.get('DRAFT_RAW_HELDOUT') if fn == 'code_src.jsonl' else None   # drafts only: uncleaned reels_s1/heldout
        cache[fn] = sorted(set(x if isinstance(x, str) else x.get('text', '') for x in map(json.loads, open(f'{d or SRC}/{fn}'))))
    pool = [t for t in cache[fn] if flt(t) and hashlib.md5(t.encode()).digest() not in used]
    if len(pool) < n: print('WARN', sl, 'pool', len(pool), '<', n); n = len(pool)
    pick = random.Random(f'{SEED}-{sl}').sample(pool, n)
    used.update(hashlib.md5(t.encode()).digest() for t in pick); pick = [trim(t) for t in pick]
    p = f'{OUT}/lm/{sl}.b4k.jsonl'
    with open(p, 'w') as f:
        for t in pick: f.write(json.dumps({'text': t, 'lang': lang, 'domain': dom}, ensure_ascii=False) + '\n')
    md5 = hashlib.md5(open(p, 'rb').read()).hexdigest()
    man['slices'][sl] = {'file': f'lm/{sl}.b4k.jsonl', 'n': n, 'src': fn, 'pool_raw': len(cache[fn]), 'pool_kept': len(pool),
                         'group': grp, 'lang': lang, 'domain': dom, 'bytes': sum(len(t.encode()) for t in pick), 'md5': md5}
    man['groups'].setdefault(grp, []).append(sl); print(sl, n, len(cache[fn]), len(pool), md5, flush=True)
json.dump(man, open(f'{OUT}/manifest.json', 'w'), indent=1, ensure_ascii=False)
