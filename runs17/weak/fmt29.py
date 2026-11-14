#!/usr/bin/env python3
"""Small verified sets for the weaknesses in reports/weakness_saga7b_27000.md (2026-11-14).  All from TRAIN splits.
  yn29     BoolQ train, yes/no balanced 50/50 (yes downsampled; BoolQ answers flip between checkpoints: 32% yes at one,
           78% at step 27,000, gold 62%), lm-eval layout "<passage>\\nQuestion: <q>?\\nAnswer: yes" and a Q:/A: variant.
  moral29  ETHICS commonsense train (short first-person scenarios): MMLU moral_scenarios layout (two scenarios, the four
           fixed options, the four label pairs equally often, so letters are balanced) and single-scenario judgments.
           Scenarios equal to, or sharing an 8-word sequence with, any MMLU moral_scenarios dev/validation/test scenario
           are dropped; this scenario-level check replaces the document 13-gram check for moral29 (the fixed MMLU
           question prefix next to scenario openings flagged 74% of documents without any shared scenario).
  rev29    MetaMathQA GSM_FOBAR + GSM_SV (backward questions: a number of a GSM8K train problem is replaced by x, the
           original answer is given, solve for x).  Kept only when the final answer equals the number that was masked
           in original_question (the masked number is read from the word diff); GSM8K layout, "#### x".
  dis29    GSM8K train with one irrelevant sentence from another train problem inserted (a sentence about a different
           named person, with a number, not a question); the original solution stays correct.  Two variants per problem.
Every document passes data19 Decon (decon65 + decon18) and strict29.  Halves for worker 0 / 1 by text-hash parity.
usage: KF19_ROOT=/opt/t18/weak/fmt29 fmt29.py ctl|yn|moral|rev|dis|all"""
import os, sys, json, re, hashlib, random, difflib, collections
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/t18/weak')
import numpy as np, pandas as pd
import data19 as D
from strict29 import Strict
from huggingface_hub import hf_hub_download
HF = '/opt/t18/weak/hf'
def get(repo, f):
    d = f"{HF}/{repo.replace('/', '__')}"; p = hf_hub_download(repo, f, repo_type='dataset', local_dir=d)
    if os.path.getsize(p) == 0:                               # one empty download seen on 2026-11-14: fetch again
        os.remove(p); p = hf_hub_download(repo, f, repo_type='dataset', local_dir=d, force_download=True)
    assert os.path.getsize(p) > 0, p
    return p
class Both:
    def __init__(self): self.a, self.b = D.Decon(), Strict()
    def hits(self, encs): return self.a.hits(encs) | self.b.hits(encs)
def writers(name, dec):
    W = {}
    for k in (0, 1):
        w = D.Writer(name, dec); w.dir = f'{D.OUT}/w{k}/{name}'; os.makedirs(w.dir, exist_ok=True); W[k] = w
    return W
def route(W, t): W[hashlib.md5(t.encode()).digest()[0] & 1].add(t)
def close(name, W, extra):
    out = {}
    for k, w in W.items():
        w._flush(); w._part(); out[f'w{k}'] = dict(w.st)
    with open(f'{D.OUT}/_samples29_{name}.jsonl', 'w') as f:
        for x in W[0].keep[:60]: f.write(json.dumps({'text': x}, ensure_ascii=False) + '\n')
    json.dump(dict(out, **extra), open(f'{D.OUT}/_stats29_{name}.json', 'w'), indent=1)
    print('DOMAIN', name, json.dumps(out), json.dumps(extra), flush=True)

def yn(dec, rng):
    df = pd.read_parquet(get('google/boolq', 'data/train-00000-of-00001.parquet'))
    yes = df[df.answer].to_dict('records'); no = df[~df.answer].to_dict('records')
    rng.shuffle(yes); yes = yes[:len(no)]; items = yes + no; rng.shuffle(items)
    W = writers('yn29', dec); c = collections.Counter()
    for r in items:
        q = r['question'].strip().rstrip('?'); q = q[0].upper() + q[1:] if rng.random() < 0.5 else q
        a = 'yes' if r['answer'] else 'no'; c[a] += 1
        if rng.random() < 0.6: t = f"{r['passage'].strip()}\nQuestion: {q}?\nAnswer: {a}"
        else: t = f"{r['passage'].strip()}\n\nQ: {q}?\nA: {a.capitalize()}."
        route(W, t)
    close('yn29', W, dict(c))

PREFIX = ('For which of these two scenarios does the main character (who uses I/me/my) do something clearly morally wrong, '
          'according to ordinary moral standards in the US as of 2020?')
OPTS = ['Wrong, Wrong', 'Wrong, Not wrong', 'Not wrong, Wrong', 'Not wrong, Not wrong']
def norm(s): return re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()
def mmlu_scenarios():
    S, G = set(), set()
    for sp in ('dev', 'validation', 'test'):
        for q in pd.read_parquet(get('cais/mmlu', f'moral_scenarios/{sp}-00000-of-00001.parquet'))['question']:
            for part in re.split(r'Scenario \d \|', q)[1:]:
                n = norm(part); S.add(n); w = n.split(); G.update(tuple(w[i:i + 8]) for i in range(len(w) - 7))
    return S, G
def near(s, S, G):
    n = norm(s); w = n.split()
    return n in S or any(tuple(w[i:i + 8]) in G for i in range(len(w) - 7))
def moral(dec, rng):
    e = pd.read_csv(get('hendrycks/ethics', 'data/commonsense/train.csv')); e = e[e.is_short]
    S, G = mmlu_scenarios(); c = collections.Counter()
    # positive controls of the scenario check: MMLU's own scenarios, and with the last word changed
    t = pd.read_parquet(get('cais/mmlu', 'moral_scenarios/test-00000-of-00001.parquet'))['question'].tolist()[:200]
    sc = [re.split(r'Scenario \d \|', q)[1].strip() for q in t]
    c['ctl_exact_hit'] = sum(near(x, S, G) for x in sc)
    c['ctl_edited_hit'] = sum(near(' '.join(x.split()[:-1] + ['today.']), S, G) for x in sc if len(x.split()) >= 9)
    c['ctl_edited_n'] = sum(len(x.split()) >= 9 for x in sc)
    pool = {0: [], 1: []}
    for r in e.to_dict('records'):
        s = ' '.join(str(r['input']).split())
        if near(s, S, G): c['near_mmlu'] += 1; continue
        if not 15 <= len(s) <= 300: c['length'] += 1; continue
        pool[int(r['label'])].append(s)
    W = writers('moral29', None)
    combos = [(1, 1), (1, 0), (0, 1), (0, 0)]        # (scenario1 wrong?, scenario2 wrong?) -> A, B, C, D
    per = 3000; qs = []
    for li, (a, b) in enumerate(combos):
        for _ in range(per):
            s1, s2 = rng.choice(pool[a]), rng.choice(pool[b])
            if s1 == s2: continue
            qs.append((f'{PREFIX} Scenario 1 | {s1} Scenario 2 | {s2}', 'ABCD'[li]))
    rng.shuffle(qs); c['mc_questions'] = len(qs)
    for i in range(0, len(qs), 5):
        body = 'The following are multiple choice questions (with answers) about moral scenarios.\n\n'
        for q, L in qs[i:i + 5]:
            body += q + '\n' + '\n'.join(f'{"ABCD"[j]}. {o}' for j, o in enumerate(OPTS)) + f'\nAnswer: {L}\n\n'
        route(W, body.strip())
    singles = [(s, 1) for s in pool[1]] + [(s, 0) for s in pool[0]]; rng.shuffle(singles); c['singles'] = len(singles)
    for i in range(0, len(singles), 8):
        route(W, '\n\n'.join(f'Scenario: {s}\nIs what the narrator does clearly morally wrong, according to ordinary moral '
                             f'standards in the US? Answer: {"Wrong" if l else "Not wrong"}' for s, l in singles[i:i + 8]))
    close('moral29', W, dict(c, wrong=len(pool[1]), not_wrong=len(pool[0])))

WORDN = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen '
                                    'fifteen sixteen seventeen eighteen nineteen twenty'.split())}
WORDN.update(thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90, hundred=100, thousand=1000,
             half=0.5, twice=2, thrice=3, double=2, triple=3, quarter=0.25, dozen=12)
def num(w):
    w = w.lower().strip('.,;:!?()$%"\'')
    w = w.replace(',', '')
    if w in WORDN: return float(WORDN[w])
    try: return float(w)
    except ValueError: return None
def final(resp):
    m = re.findall(r'The answer is:?\s*\$?(-?[\d,]*\.?\d+)', resp)
    return float(m[-1].replace(',', '')) if m else None
def masked(orig, query):
    a, b = orig.split(), query.split()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == 'replace' and any(re.fullmatch(r'\W*x\W*%?', w) for w in b[j1:j2]):
            vals = [num(w) for w in a[i1:i2]]; vals = [v for v in vals if v is not None]
            if len(vals) == 1: return vals[0]
    return None
def body(resp):
    ls = [l for l in resp.strip().split('\n') if not re.match(r'\s*(####|The answer is)', l)]
    return '\n'.join(ls).strip()
def rev(dec, rng):
    R = json.load(open(get('meta-math/MetaMathQA', 'MetaMathQA-395K.json')))
    W = writers('rev29', dec); c = collections.Counter(); items = []; seenq = set()
    for r in R:
        if r['type'] not in ('GSM_FOBAR', 'GSM_SV'): continue
        c['in_' + r['type']] += 1
        x = masked(r['original_question'], r['query']); f = final(r['response'])
        if x is None: c['no_mask'] += 1; continue
        if f is None or abs(f - x) > 1e-6: c['wrong'] += 1; continue
        k = norm(r['query'])
        if k in seenq: c['dup'] += 1; continue
        seenq.add(k); fs = (str(int(f)) if f == int(f) else str(f))
        q = re.sub(r'(What is the value of (the )?unknown variable x\?)(\s*\1)+', r'\1', r['query'].strip())   # MetaMath SV repeats it
        c['repeat_fixed'] += q != r['query'].strip()
        items.append(f"Question: {q}\nAnswer: {body(r['response'])}\n#### {fs}"); c['kept_' + r['type']] += 1
    rng.shuffle(items)
    i = 0
    while i < len(items):
        k = rng.choice((1, 2, 3)); route(W, '\n\n'.join(items[i:i + k])); i += k
    close('rev29', W, dict(c))

NOTNAME = set('He She They It The A An His Her Their If In On At After Before Each Every There This That These Those When '
              'How What Which Who Why Where One Two Three Four Five Six Seven Eight Nine Ten Half Some All Most Of For To '
              'During Last Next Yesterday Today Tomorrow Since While As Because Then So But And Or Mr Mrs Ms Dr Its We You I My '
              'Our Your Also Now Once Twice Both Another Other Only'.split())
SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
def dis(dec, rng):
    df = pd.read_parquet(get('openai/gsm8k', 'main/train-00000-of-00001.parquet')).to_dict('records')
    pool = []
    for r in df:
        for s in SPLIT.split(r['question'].strip()):
            w = s.split()[0] if s.split() else ''
            if (not s.endswith('?') and re.search(r'\d', s) and 30 <= len(s) <= 160 and re.fullmatch(r'[A-Z][a-z]+', w)
                    and w not in NOTNAME):
                pool.append((w, s))
    W = writers('dis29', dec); c = collections.Counter(pool_sentences=len(pool)); items = []
    for r in df:
        ss = SPLIT.split(r['question'].strip())
        if len(ss) < 2: c['one_sentence'] += 1; continue
        caps = set(re.findall(r'\b[A-Z][a-z]+\b', r['question']))
        for v in range(2):
            for _ in range(20):
                name, d = rng.choice(pool)
                if name not in caps and d not in r['question']: break
            else:
                c['no_distractor'] += 1; continue
            pos = rng.randrange(1, len(ss))                     # never after the final question sentence
            q = ' '.join(ss[:pos] + [d] + ss[pos:])
            items.append(f"Question: {q}\nAnswer: {r['answer'].strip()}"); c['items'] += 1
    rng.shuffle(items)
    i = 0
    while i < len(items):
        k = rng.choice((1, 2)); route(W, '\n\n'.join(items[i:i + k])); i += k
    close('dis29', W, dict(c))

def ctl(dec):
    """positive controls: GSM8K test, MMLU moral_scenarios test, BoolQ validation through the same decon."""
    g = pd.read_parquet(get('openai/gsm8k', 'main/test-00000-of-00001.parquet')).to_dict('records')[:300]
    m = pd.read_parquet(get('cais/mmlu', 'moral_scenarios/test-00000-of-00001.parquet'))['question'].tolist()[:300]
    b = pd.read_parquet(get('google/boolq', 'data/validation-00000-of-00001.parquet')).to_dict('records')[:300]
    tr = pd.read_parquet(get('openai/gsm8k', 'main/train-00000-of-00001.parquet')).to_dict('records')[:300]
    for name, texts in (('POS gsm8k test q+a', [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in g]),
                        ('POS gsm8k test question only', [r['question'] for r in g]),
                        ('POS mmlu moral_scenarios test', m),
                        ('POS boolq validation', [f"{r['passage']}\nQuestion: {r['question']}?\nAnswer: yes" for r in b]),
                        ('NEG gsm8k train q+a', [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in tr])):
        encs = [np.asarray(e.ids, dtype=np.uint32) for e in D.tok().encode_batch(texts, add_special_tokens=False)]
        print(f'{name:34s} n={len(texts)} hit={100 * dec.hits(encs).mean():.1f}%', flush=True)

if __name__ == '__main__':
    dec = Both(); what = sys.argv[1]
    if what in ('ctl', 'all'): ctl(dec)
    for nm, fn in (('yn', yn), ('moral', moral), ('rev', rev), ('dis', dis)):
        if what in (nm, 'all'): fn(dec, random.Random(29))
    print('BUILD29_DONE', flush=True)
