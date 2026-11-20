#!/usr/bin/env python3
"""data41: new sources for the long mid-training of Saga 7B (plan 2026-11-20, reports/improve_plan_1120.md).
Raw files: /workspace/kf_data41/raw (dl41.py). Every set goes through m39lib.finalize: exact dedup, decon39 = question-level
match (incl. rephrases with the same numbers) against 283,909 scored test items (gsm8k_test, gsm_plus, gsm_symbolic,
math_test, mmlu, mmlu_pro, arc, piqa, ...) on the problem text, plus 13-gram overlap on the decoded document; tokenization
(bpe65536); two halves; out /opt/data41/out/w{0,1}/<set>.
  tgsm41    Dolmino tinyGSM-MIND: GSM-style problems as worked dialogues (problem = first turn, used for the q check)
  tulum41   Dolmino tulu_math: persona word problems with full solutions (problem = 'prompt')
  metam41   Dolmino metamath-owmfilter: MetaMath GSM / MATH rewrites (problem = first paragraph)
  mc2m41    Dolmino mathcoder2-synthmath: expository college-level maths text (prose)
  cosmo41   Cosmopedia stanford / khanacademy / openstax textbook units, young-children / middle-school versions dropped
usage: build41.py <set>
"""
import glob, gzip, json, os, re, sys, collections
sys.path.insert(0, '/opt/t18/weak')
import m39lib
m39lib.OUT = '/opt/data41/out'
RAW = "/opt/data41/raw"; RAWC = "/workspace/kf_data41/raw"
name = sys.argv[1]
BAD = re.compile(r'<think>|</think>|<\|im_|<\|end|^\s*(User|Assistant|System)\s*:', re.M)
c = collections.Counter(); docs = []


def jl(pat):
    for f in sorted(glob.glob(pat, recursive=True)):
        op = gzip.open if f.endswith('.gz') else open
        with op(f, 'rt', encoding='utf-8') as h:
            for l in h:
                if l.strip():
                    yield json.loads(l)


def add(text, qs=(), sols=None, lo=200, hi=40000):
    c['in'] += 1
    t = (text or '').strip()
    if not lo <= len(t) <= hi: c['drop_len'] += 1; return
    if BAD.search(t): c['drop_markup'] += 1; return
    d = {'text': t, 'qs': [q for q in qs if q and len(q.split()) >= 6]}
    if sols: d['sols'] = sols
    docs.append(d)


if name == 'tgsm41':
    for r in jl(f'{RAW}/dolmino-mix-1124/data/math/tinyGSM-MIND/**/*.jsonl*'):
        t = r['text'].strip(); first = re.split(r'\n\s*\n', t, maxsplit=2)[0][:700]
        add(t, [re.sub(r'^\s*(Student|Teacher|Person|User)\s*\w*\s*:\s*', '', first)], sols=[t])
elif name == 'tulum41':
    for r in jl(f'{RAW}/dolmino-mix-1124/data/math/tulu_math/**/*.jsonl*'):
        add(r['text'], [r.get('prompt', '')[:1500]], sols=[r['text']])
elif name == 'metam41':
    for r in jl(f'{RAW}/dolmino-mix-1124/data/math/metamath-owmfilter/**/*.jsonl*'):
        t = r['text'].strip(); add(t, [t.split('\n', 1)[0][:1500]], sols=[t], lo=80)
elif name == 'mc2m41':
    for r in jl(f'{RAW}/dolmino-mix-1124/data/math/mathcoder2-synthmath/**/*.jsonl*'):
        add(r['text'], hi=60000)
elif name == 'cosmo41':
    import pyarrow.parquet as pq
    KEEP = {'college_students', 'college_studnets', 'high_school_studnets', 'high_school_students', 'researchers', 'general'}
    for sub in ('stanford', 'khanacademy', 'openstax'):
        for f in sorted(glob.glob(f'{RAWC}/cosmopedia/data/{sub}/*.parquet')):
            for r in pq.read_table(f, columns=['text', 'audience']).to_pylist():
                if r['audience'] not in KEEP: c[f'drop_audience_{sub}'] += 1; continue
                add(r['text'], hi=60000)
else:
    raise SystemExit(f'unknown set {name}')
print('BUILD41_FILTER', name, json.dumps(dict(c)), 'kept', len(docs), flush=True)
st = m39lib.finalize(name, docs, prose=name in ('mc2m41', 'cosmo41'), ng_on_qs=name in ('metam41',))
print('BUILD41_DONE', name, st.get('w0_tokens'), st.get('w1_tokens'), 'decon', st.get('decon_removed'), flush=True)
