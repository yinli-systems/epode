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
  long29   OpenMathInstruct-2 GSM-style rows (augmented_gsm8k / gsm8k), files 0-7: one solution per problem whose \\boxed
           answer equals expected_answer, with >= 5 written computations "a op b = c" that ALL re-compute correctly
           (GSM-Symbolic P2 errors at 768 tokens: plan 60%, arithmetic 24%); no self-correcting text ("Wait", "however
           the problem actually stated", "does not equal"); 600-3,000 chars; GSM8K layout "#### x".
           Extra decon: >= 2 shared 13-grams with any GSM-Symbolic (main / P1 / P2) or GSM-Plus question.
  dis29    GSM8K train with one irrelevant sentence from another train problem inserted (a sentence about a different
           named person, with a number, not a question); the original solution stays correct.  Two variants per problem.
Every document passes data19 Decon (decon65 + decon18) and strict29.  Halves for worker 0 / 1 by text-hash parity.
usage: KF19_ROOT=/opt/t18/weak/fmt29 fmt29.py ctl|yn|moral|rev|dis|all"""
import os, sys, json, re, hashlib, random, difflib, collections, glob
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/t18/weak')
import numpy as np, pandas as pd
import data19 as D
from strict29 import Strict
from huggingface_hub import hf_hub_download
HF = '/opt/t18/weak/hf'
def get(repo, f):
    import time
    d = f"{HF}/{repo.replace('/', '__')}"
    for k in range(20):                                       # HF 429 / HEAD failures while other downloads run: wait
        try: p = hf_hub_download(repo, f, repo_type='dataset', local_dir=d); break
        except Exception as e: print('RETRY', f, repr(e)[:100], flush=True); time.sleep(min(120, 20 * (k + 1)))
    else: raise SystemExit(f'download failed {f}')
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

def _val(e):
    e = re.sub(r'(?<=\d)\s*x\s*(?=[\d(])', '*', e.strip())
    if not e or re.search(r'[a-z]', e) or not re.search(r'\d', e): return None
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); return float(eval(e, {'__builtins__': {}}))
    except Exception: return None
def arith(sol):
    """(number of written computations, number that do not re-compute).  Each side of every '=' is evaluated as a whole
    expression, so chains like '60 + 60 + 100 + 48 = 120 + 100 + 48 = 268' are checked step by step."""
    tot = bad = 0
    for line in re.split(r'[\n]|(?<=[a-z])\.\s|(?<=\d)\.\s+', sol):
        line = line.replace('×', '*').replace('÷', '/').replace('$', '').replace(',', '').replace('\\times', '*').replace('\\cdot', '*')
        parts = line.split('=')
        for j in range(len(parts) - 1):
            lhs = re.findall(r'[\d.()+\-*/ x]+$', parts[j]); rhs = re.match(r'\s*([\d.()+\-*/ x]+)', parts[j + 1])
            if not (lhs and rhs) or not re.search(r'\d\s*[-+*/x]\s*\(?\d', lhs[0]): continue
            r = rhs.group(1).rstrip(' .x')
            v, w = _val(lhs[0]), _val(r)
            if v is None or w is None: continue
            tot += 1
            if abs(v - w) > 0.011 * max(1, abs(w)) and abs(round(v) - w) > 0.5: bad += 1
    return tot, bad
SELFCORR = re.compile(r"(?i)\b(wait\b|however,? the problem|actually stated|let me re|let's re-?(check|evaluate|read)|i made a mistake|"
                      r"mistake in (my|the) (calculation|reasoning)|re-?evaluate|does not (equal|match)|doesn't (equal|match)|"
                      r"that's not (right|correct)|this is incorrect)")
class HeldIdx:
    """>= 2 shared 13-grams with any GSM-Symbolic / GSM-Plus question (soup6 768-token sample files hold the docs)."""
    def __init__(self):
        qs = []
        for f in glob.glob('/opt/t18/heldmath/ours_soup6_768/*.samples.jsonl'):
            if 'gsm8k_768' in f: continue
            for l in open(f):
                d = json.loads(l); doc = d['doc'] if isinstance(d['doc'], dict) else json.loads(d['doc'])
                for k in ('question', 'seed_question', 'original_question'):
                    if doc.get(k): qs.append(doc[k])
        qs = sorted(set(qs))
        per = [np.unique(D.ngram_hashes(np.asarray(e.ids, dtype=np.uint64))) for e in D.tok().encode_batch(qs, add_special_tokens=False)]
        full = np.concatenate(per); own = np.repeat(np.arange(len(per), dtype=np.int32), [len(x) for x in per])
        o = np.argsort(full, kind='stable'); full, own = full[o], own[o]
        u, first, cnt = np.unique(full, return_index=True, return_counts=True)
        self.idx, self.own, self.n = u[cnt <= 20], own[first][cnt <= 20], len(qs)
        self.qs = qs
    def hits(self, encs):
        hit = np.zeros(len(encs), dtype=bool); hs = [np.unique(D.ngram_hashes(x)) for x in encs]
        if not sum(len(h) for h in hs): return hit
        allh = np.concatenate(hs); owner = np.repeat(np.arange(len(encs)), [len(h) for h in hs])
        pos = np.minimum(np.searchsorted(self.idx, allh), len(self.idx) - 1); bad = self.idx[pos] == allh
        if bad.any():
            key, cnt = np.unique(owner[bad].astype(np.int64) * (1 << 32) + self.own[pos[bad]].astype(np.int64), return_counts=True)
            hit[np.unique((key >> 32)[cnt >= 2])] = True
        return hit
def numeq(a, b):
    try: return abs(float(str(a).replace(',', '')) - float(str(b).replace(',', ''))) < 1e-6
    except ValueError: return str(a).strip() == str(b).strip()
def long(dec, rng):
    import pyarrow.parquet as pq
    held = HeldIdx(); c = collections.Counter(held_questions=held.n)
    encs = [np.asarray(e.ids, dtype=np.uint32) for e in D.tok().encode_batch(held.qs[:300], add_special_tokens=False)]
    c['ctl_held_hit_pct'] = round(100 * float(held.hits(encs).mean()), 1)
    class Both2:
        def hits(self, e): return dec.hits(e) | held.hits(e)
    W = writers('long29', Both2()); seen = set(); items = []
    for i in range(8):
        f = get('nvidia/OpenMathInstruct-2', f'data/train-{i:05d}-of-00032.parquet')
        for b in pq.ParquetFile(f).iter_batches(batch_size=100000, columns=['problem', 'generated_solution', 'expected_answer', 'problem_source']):
            for r in b.to_pylist():
                if r['problem_source'] not in ('augmented_gsm8k', 'gsm8k'): continue
                c['rows'] += 1; k = norm(r['problem'])
                if k in seen: c['dup_problem'] += 1; continue
                sol = r['generated_solution']; bx = re.findall(r'\\boxed\{([^{}]*)\}', sol)
                if not bx or not numeq(bx[-1], r['expected_answer']): c['answer_mismatch'] += 1; continue
                if not 600 <= len(sol) + len(r['problem']) <= 3000: c['length'] += 1; continue
                if SELFCORR.search(sol): c['self_correction'] += 1; continue
                tot, bad = arith(sol)
                if bad: c['arith_error'] += 1; continue
                if tot < 5: c['few_steps'] += 1; continue
                seen.add(k); ans = r['expected_answer'].strip()
                body = re.sub(r'\\boxed\{([^{}]*)\}', r'\1', sol).strip()
                items.append(f"Question: {r['problem'].strip()}\nAnswer: {body}\n#### {ans}"); c['kept'] += 1
        print('LONG file', i, json.dumps(c), flush=True)
    rng.shuffle(items)
    for t in items: route(W, t)
    close('long29', W, dict(c))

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
    for nm, fn in (('yn', yn), ('moral', moral), ('rev', rev), ('dis', dis), ('long', long)):
        if what in (nm, 'all'): fn(dec, random.Random(29))
    print('BUILD29_DONE', flush=True)
