"""math36: overlap check of competition-maths training data against every maths test set we score (2026-11-15).
Test problems (+ reference solutions where the set has them): MATH test 5,000 (= minerva_math), GSM8K test, GSM-Symbolic
main/P1/P2, GSM-Plus, MGSM (if downloadable), AQuA test, MathQA test, AIME 2025/2026, HMMT Feb 2025/2026 + Nov 2025,
HLE (Math category), BBEH, AGIEval SAT-math / AQuA-rat / MATH / gaokao maths (if downloadable); informational: AIME 2022-24.
A training document is flagged when its PROBLEM part (text between "Problem:" and "Solution:", else the first 1,500
chars) matches a test problem at question level:
  exact   normalized words (lower-case [a-z0-9]+ runs, so LaTeX commands become words on both sides) are equal
  rare5   it shares >= max(2, 40%) of the test problem's rare 5-word sequences (rare = in <= 10 problems of that set)
or the whole document shares >= 2 valid 13-token windows with one test problem+solution (decon36 window rule: >= 3
word tokens per window; windows owned by > 20 items dropped), or decon36 general (test30 + strict29) fires.
usage: math36.py items | ctl | scan <name> <file> ... | write"""
import os, sys, re, json, glob, random, hashlib, collections, numpy as np
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/t18/weak')
import data19 as D
from decon36 import Decon36, hashes, TOK, enc
W = '/opt/t18/weak/math36'; os.makedirs(W, exist_ok=True)
def norm(s): return ' '.join(re.findall(r'[a-z0-9]+|[\u4e00-\u9fff\u3040-\u30ff]', s.lower()))   # CJK characters are tokens too
def g5(s):
    w = norm(s).split(); return {tuple(w[i:i + 5]) for i in range(len(w) - 4)}
def ld(*a, **k):
    import datasets
    for off in ('1', '0'):
        os.environ['HF_DATASETS_OFFLINE'] = os.environ['HF_HUB_OFFLINE'] = off
        try: return datasets.load_dataset(*a, **k)
        except Exception as e: err = repr(e)[:160]
    print('MISSING', a, k, err, flush=True); return None
def F(r, *keys):
    for k in keys:
        if r.get(k): return str(r[k])
    return ''
def items():
    out = []; c = collections.Counter()
    def add(s, q, sol=''):
        if q and q.strip(): out.append((s, q.strip(), (sol or '').strip())); c[s] += 1
    for cfg in ('algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus'):
        d = ld('EleutherAI/hendrycks_math', cfg, split='test')
        for r in (d or []): add('math_test', r['problem'], r['solution'])
    d = ld('openai/gsm8k', 'main', split='test')
    for r in (d or []): add('gsm8k_test', r['question'], r['answer'])
    for cfg in ('main', 'p1', 'p2'):
        d = ld('apple/GSM-Symbolic', cfg, split='test')
        for r in (d or []): add('gsm_symbolic', r['question'], r.get('answer', ''))
    d = ld('qintongli/GSM-Plus', split='test')
    for r in (d or []): add('gsm_plus', r['question'], r.get('solution', ''))
    for lang in ('en', 'zh', 'es', 'fr', 'de', 'ru', 'ja', 'th', 'sw', 'bn', 'te'):
        d = ld('juletxara/mgsm', lang, split='test')
        for r in (d or []): add('mgsm', r['question'], '')
    d = ld('deepmind/aqua_rat', 'raw', split='test')
    for r in (d or []): add('aqua_test', r['question'] + ' ' + ' '.join(r['options']), r['rationale'])
    d = ld('allenai/math_qa', split='test', trust_remote_code=True)
    for r in (d or []): add('mathqa_test', F(r, 'Problem', 'problem') + ' ' + F(r, 'options'), F(r, 'Rationale', 'rationale'))
    for nm in ('aime_2025', 'aime_2026', 'hmmt_feb_2025', 'hmmt_feb_2026', 'hmmt_nov_2025'):
        d = ld(f'MathArena/{nm}', split='train')
        for r in (d or []): add(nm.split('_')[0] + '_' + nm.split('_', 1)[1], F(r, 'problem', 'question'), F(r, 'solution', 'answer'))
    d = ld('AI-MO/aimo-validation-aime', split='train')                       # informational (not scored): AIME 2022-2024
    for r in (d or []): add('info_aime_2022_2024', F(r, 'problem'), F(r, 'solution'))
    d = ld('cais/hle', split='test')
    for r in (d or []):
        if 'math' in F(r, 'category').lower() and not F(r, 'image'): add('hle_math', r['question'], F(r, 'rationale'))
    d = ld('BBEH/bbeh', split='train')
    for r in (d or []): add('bbeh', F(r, 'input', 'question'), '')
    for nm, s in (('hails/agieval-sat-math', 'agieval_sat_math'), ('hails/agieval-aqua-rat', 'agieval_aqua_rat'), ('hails/agieval-math', 'agieval_math'),
                  ('hails/agieval-gaokao-mathqa', 'agieval_gaokao_mathqa'), ('hails/agieval-gaokao-mathcloze', 'agieval_gaokao_mathcloze')):
        d = ld(nm, split='test')
        for r in (d or []): add(s, F(r, 'query', 'question'), '')
    json.dump(out, open(f'{W}/items.json', 'w'), ensure_ascii=False)
    print('ITEMS', json.dumps(c), flush=True)
class Q:
    def __init__(self):
        self.it = json.load(open(f'{W}/items.json')); self.sets = [s for s, _, _ in self.it]
        self.qn = collections.defaultdict(list)
        for i, (s, q, _) in enumerate(self.it):
            if len(norm(q).split()) >= 6: self.qn[norm(q)].append(i)
        cnt = collections.defaultdict(collections.Counter); gs = []
        for s, q, _ in self.it: g = g5(q); gs.append(g); cnt[s].update(g)
        self.rare = {}; self.nrare = []
        for i, (s, g) in enumerate(zip(self.sets, gs)):
            r = [x for x in g if cnt[s][x] <= 10]; self.nrare.append(len(r))
            for x in r: self.rare.setdefault(x, []).append(i)
        per = [hashes(np.asarray(e.ids, dtype=np.uint64)) for e in TOK.encode_batch([q + '\n' + sol for _, q, sol in self.it], add_special_tokens=False)]
        full = np.concatenate(per); own = np.repeat(np.arange(len(per), dtype=np.int64), [len(x) for x in per])
        o = np.argsort(full, kind='stable'); full, own = full[o], own[o]
        u, first, n = np.unique(full, return_index=True, return_counts=True); k = n <= 20
        self.idx, self.own = u[k], own[first][k]
    def qmatch(self, problem):
        n = norm(problem)
        if n in self.qn and len(n.split()) >= 6: return self.qn[n][0], 'exact'
        c = collections.Counter(i for x in g5(problem) if x in self.rare for i in self.rare[x])
        best = [(v, i) for i, v in c.items() if v >= max(2, -(-2 * self.nrare[i] // 5))]
        return (max(best)[1], 'rare5') if best else (-1, None)
    def t13(self, ids):
        h = hashes(np.asarray(ids, dtype=np.uint64))
        if not len(h): return -1
        pos = np.minimum(np.searchsorted(self.idx, h), len(self.idx) - 1); bad = self.idx[pos] == h
        if not bad.any(): return -1
        v, n = np.unique(self.own[pos[bad]], return_counts=True); v = v[n >= 2]
        return int(v[0]) if len(v) else -1
NUM = re.compile(r'\d+(?:\.\d+)?')
def confirm(test_q, train_p):
    """same problem, not just the same template: the test problem's numbers (multiset) are >= 70% present in the training
    problem, or, when the test problem has fewer than 2 numbers, >= 60% of its words in order (difflib) are present"""
    import difflib
    tn = collections.Counter(NUM.findall(test_q)); pn = collections.Counter(NUM.findall(train_p))
    if sum(tn.values()) >= 2:
        return sum((tn & pn).values()) >= 0.7 * sum(tn.values())
    a, b = norm(test_q).split(), norm(train_p).split()
    if not a: return False
    m = sum(x.size for x in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return m >= 0.6 * len(a)
ASY = re.compile(r'(?s)\[asy\].*?\[/asy\]')
def tier_of(test_q, train_p):
    """symmetric word-sequence similarity with [asy] drawing code removed (the shared Asymptote preamble and LaTeX
    subscripts made unrelated problems look alike): dup = >= 85% of the test problem's words in order and >= 60% of the
    training problem's, and every number of the test problem present; variant = >= 70% / >= 50% (same template, other
    numbers); else no match"""
    import difflib
    tq, tp = ASY.sub(' ', test_q), ASY.sub(' ', train_p)
    a, b = norm(tq).split(), norm(tp).split()
    if len(a) < 4 or not b: return None
    m = sum(x.size for x in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    st, sp = m / len(a), m / len(b)
    tn = collections.Counter(NUM.findall(tq)); pn = collections.Counter(NUM.findall(tp))
    if st >= 0.85 and sp >= 0.6 and not (tn - pn): return 'dup'
    if st >= 0.7 and sp >= 0.5: return 'variant'
    return None
def split(t):
    m = re.search(r'(?s)Problem:\s*(.*?)\n\s*Solution:\s*(.*)', t)
    return (m.group(1), m.group(2)) if m else (t[:1500], '')
_Q = _G = None
def init():
    global _Q, _G
    _Q = Q(); _G = Decon36(commonsense=True, questions=False)
def check(ids):
    t = TOK.decode(ids.tolist()); p, sol = split(t)
    i, how = _Q.qmatch(p)
    if i < 0:
        j = _Q.t13(ids)
        if j >= 0: i, how = j, 'ngram13'
    if i >= 0:
        tier = tier_of(_Q.it[i][1], p)
        if how == 'exact': tier = 'dup'
        i, how = (i, tier + ':' + how) if tier else (-1, None)
    gen = bool(_G.hits([ids.astype(np.uint32)])[0])
    nsol = len(TOK.encode(sol, add_special_tokens=False).ids) if sol else 0
    return i, how, gen, nsol, t
def ctl():
    init(); it = _Q.it; rng = random.Random(36); c = collections.defaultdict(collections.Counter)
    by = collections.defaultdict(list)
    for k, (s, q, sol) in enumerate(it): by[s].append(k)
    for s, ks in sorted(by.items()):
        for k in rng.sample(ks, min(300, len(ks))):
            _, q, sol = it[k]
            doc = f"Problem: {q}\nSolution: {sol or 'The answer is 7.'}"
            i, how, gen, _, _ = check(np.asarray(TOK.encode(doc, add_special_tokens=False).ids, dtype=np.uint16))
            c[s]['n'] += 1; c[s]['hit'] += i >= 0
            w = q.split()                                                   # one word in the middle changed, new solution text
            if len(w) >= 12:
                w[len(w) // 2] = 'banana'; i2, _, _, _, _ = check(np.asarray(TOK.encode(f"Problem: {' '.join(w)}\nSolution: We compute it directly and get 7.", add_special_tokens=False).ids, dtype=np.uint16))
                c[s]['n_edit'] += 1; c[s]['hit_edit'] += i2 >= 0
        print(f"POS {s:26s} n={c[s]['n']:4d} caught {100*c[s]['hit']/max(1,c[s]['n']):5.1f}%   one word changed + other solution {100*c[s]['hit_edit']/max(1,c[s]['n_edit']):5.1f}% (n={c[s]['n_edit']})", flush=True)
    neg = collections.Counter(); ex = []
    for cfg in ('algebra', 'number_theory', 'prealgebra', 'geometry'):
        import datasets
        d = ld('EleutherAI/hendrycks_math', cfg, split='train')
        for r in list(d)[:250]:
            i, how, _, _, _ = check(np.asarray(TOK.encode(f"Problem: {r['problem']}\nSolution: {r['solution']}", add_special_tokens=False).ids, dtype=np.uint16))
            neg['n'] += 1; neg['hit'] += i >= 0
            if i >= 0 and len(ex) < 3: ex.append((r['problem'][:160], it[i][0], it[i][1][:160], how))
    print(f"NEG MATH train problems flagged {100*neg['hit']/neg['n']:.2f}% of {neg['n']} (MATH train/test hold some true near-duplicates)", flush=True)
    for e in ex: print('   NEGEX', e, flush=True)
def docs(path):
    a = np.fromfile(path, dtype=np.uint16); z = np.flatnonzero(a == 0)
    if not len(z) or z[0] != 0: z = np.concatenate([[-1], z])
    if z[-1] != len(a) - 1: z = np.concatenate([z, [len(a)]])
    return [a[s + 1:e] for s, e in zip(z[:-1], z[1:]) if e - s > 1]
def _work(ch):
    return [check(x)[:4] for x in ch]
def scan(name, path):
    from multiprocessing import Pool
    Ds = docs(path); chunks = [Ds[i:i + 2000] for i in range(0, len(Ds), 2000)]
    with Pool(32, initializer=init) as P: R = [r for part in P.imap(_work, chunks) for r in part]
    init(); it = _Q.it
    c = collections.Counter(); bys = collections.Counter(); how = collections.Counter(); ex = []
    flags = np.zeros(len(Ds), dtype=np.int8)                         # 1 test overlap, 2 bare answer, 3 general decon
    for k, (i, hw, gen, nsol) in enumerate(R):
        if i >= 0: flags[k] = 1; bys[it[i][0] + ' ' + hw.split(':')[0]] += 1; how[hw] += 1
        elif gen: flags[k] = 3; c['general_decon36'] += 1
        elif nsol < 40: flags[k] = 2
        if nsol < 40: c['bare_answer_lt40tok'] += 1
        if i >= 0 and len(ex) < 400: ex.append((k, i, hw))
    np.save(f'{W}/{name}_flags.npy', flags)
    random.Random(5).shuffle(ex); E = []
    for k, i, hw in ex[:5]:
        p, s = split(TOK.decode(Ds[k].tolist())); E.append({'how': hw, 'test_set': it[i][0], 'test_problem': it[i][1][:300], 'train_problem': p[:300], 'train_solution': s[:200]})
    r = {'name': name, 'docs': len(Ds), 'tokens': int(sum(len(x) for x in Ds)), 'flagged_test_overlap': int((flags == 1).sum()),
         'flagged_by_benchmark': dict(bys.most_common()), 'match_kind': dict(how), 'general_decon36': c['general_decon36'],
         'bare_answer_lt40tok': c['bare_answer_lt40tok'], 'bare_answer_pct': round(100 * c['bare_answer_lt40tok'] / max(1, len(Ds)), 2), 'examples': E}
    json.dump(r, open(f'{W}/{name}_report.json', 'w'), ensure_ascii=False, indent=1); print('SCAN', json.dumps(r, ensure_ascii=False), flush=True)
def write():
    """cleaned per-worker halves: drop test overlap, general decon hits and bare answers; split by decoded-text hash parity"""
    S = '/workspace/kf_data36'; outs = {0: [], 1: []}; c = collections.Counter()
    for name in ('B_omi2', 'B_openr1'):
        Ds = docs(f'/workspace/kf_data36/in/math15_sol/{name}.u16'); fl = np.load(f'{W}/{name}_flags.npy')
        for x, f in zip(Ds, fl):
            if f: c[f'{name}_drop_{int(f)}'] += 1; continue
            w = hashlib.md5(TOK.decode(x.tolist()).encode()).digest()[0] & 1; outs[w].append(x); c[f'{name}_keep'] += 1
    for w in (0, 1):
        od = f'{S}/w{w}/math15_sol_f36'; os.makedirs(od, exist_ok=True)
        arr = np.concatenate(sum([[np.zeros(1, np.uint16), x] for x in outs[w]], []) + [np.zeros(1, np.uint16)]); arr.tofile(f'{od}/part_0000.u16')
        c[f'w{w}_docs'] = len(outs[w]); c[f'w{w}_tokens'] = int(sum(len(x) for x in outs[w]))
        json.dump(dict(c), open(f'{od}/_math36_stats.json', 'w'), indent=1)
        os.system(f'cd {od} && md5sum part_*.u16 > MD5SUMS')
    print('WRITE', json.dumps(dict(c)), flush=True)
if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'items': items()
    elif a == 'ctl': ctl()
    elif a == 'scan':
        for i in range(2, len(sys.argv), 2): scan(sys.argv[i], sys.argv[i + 1])
    elif a == 'write': write()
