"""m39lib: shared finishing step for every *_m39 set (2026-11-15).
finalize(name, docs): docs = [{'text': str, 'qs': [question strings inside the doc], 'label': optional answer letter /
yes-no for balance}]  ->  decon39 (question level on every 'qs' entry + 13-gram on the decoded text), letter / label
histogram, quiz-block share for prose sets, exact-duplicate removal, tokenization, halves for worker 0 / 1 by text-hash
parity, /workspace/kf_data39/out/w{0,1}/<name>/part_0000.u16 written ONCE (refuses to overwrite) then MD5SUMS, 10
random decoded samples per worker to /opt/t18/weak/m39/samples/<name>.txt, stats to /opt/t18/weak/m39/stats/<name>.json."""
import os, sys, re, json, hashlib, random, collections, numpy as np
sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/t18/weak')
from decon36 import hashes, TOK
W = '/opt/t18/weak/m39'; OUT = '/workspace/kf_data39/out'
for d in ('samples', 'stats', 'text'): os.makedirs(f'{W}/{d}', exist_ok=True)
def norm(s): return ' '.join(re.findall(r'[a-z0-9]+|[一-鿿぀-ヿ]', s.lower()))
def g5(s):
    w = norm(s).split(); return {tuple(w[i:i + 5]) for i in range(len(w) - 4)}
ASY = re.compile(r'(?s)\[asy\].*?\[/asy\]')
def sim(a_text, b_text):
    import difflib
    a, b = norm(ASY.sub(' ', a_text)).split(), norm(ASY.sub(' ', b_text)).split()
    if not a or not b: return 0.0, 0.0
    m = sum(x.size for x in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return m / len(a), m / len(b)
STOP = set('a an the of to in on at for and or is are was were be been do does did will would can could should have has had you we i it its this that there what which who how why when where with by from as'.split())
SHORT_EXACT = {'copa', 'piqa', 'qasc', 'obqa', 'siqa', 'csqa', 'arc', 'sciq', 'winogrande', 'hellaswag', 'boolq', 'mmlu', 'mmlu_full', 'mmlu_val', 'truthfulqa', 'simpleqa', 'strategyqa'}
def close(test_q, train_q):
    """same question, not the same template: long questions (>= 13 words) by word-order similarity (>= 70% / >= 50%);
    short ones need <= 2 differing words, <= 1 of them a content word, and identical numbers
    (BoolQ-train negative control: template look-alikes such as "season 4 of da vinci's demons" vs "...of game shakers")"""
    a, b = norm(ASY.sub(' ', test_q)).split(), norm(ASY.sub(' ', train_q)).split()
    if len(a) >= 13:
        st, sp = sim(test_q, train_q)
        na, nb = sorted(re.findall(r'\d+', ASY.sub(' ', test_q))), sorted(re.findall(r'\d+', ASY.sub(' ', train_q)))
        if na != nb and (na or nb): return False                   # numbers differ: a different problem (729x^3+8 vs 8x^3-27)
        if st >= 0.9 and sp >= 0.9: return True
        # same template with other numbers is a different problem (MATH train vs test: x^2-6x+... vs x^2+14x+...)
        return st >= 0.7 and sp >= 0.5 and sorted(re.findall(r'\d+', ASY.sub(' ', test_q))) == sorted(re.findall(r'\d+', ASY.sub(' ', train_q)))
    A, B = collections.Counter(a), collections.Counter(b); d = (A - B) + (B - A)
    if sum(d.values()) > 2 or sum(v for k, v in d.items() if k not in STOP) > 1: return False
    return sorted(re.findall(r'\d+', test_q)) == sorted(re.findall(r'\d+', train_q))
class Decon39:
    def __init__(self, path=f'{W}/items39.json'):
        self.it = json.load(open(path)); self.sets = [s for s, _, _ in self.it]
        self.qn = {}
        for i, (s, q, _) in enumerate(self.it):
            n = norm(q)
            if len(n.split()) >= 6 or (len(n.split()) >= 3 and s in SHORT_EXACT): self.qn.setdefault(n, i)
        cnt = collections.defaultdict(collections.Counter); gs = []
        for s, q, _ in self.it: g = g5(q); gs.append(g); cnt[s].update(g)
        self.rare = {}; self.nrare = []
        for i, (s, g) in enumerate(zip(self.sets, gs)):
            r = [x for x in g if cnt[s][x] <= 10]; self.nrare.append(len(r))
            for x in r: self.rare.setdefault(x, []).append(i)
        per = [hashes(np.asarray(e.ids, dtype=np.uint64)) for e in TOK.encode_batch([f for _, _, f in self.it], add_special_tokens=False)]
        full = np.concatenate(per); own = np.repeat(np.arange(len(per), dtype=np.int64), [len(x) for x in per])
        o = np.argsort(full, kind='stable'); full, own = full[o], own[o]
        u, first, n = np.unique(full, return_index=True, return_counts=True); k = n <= 20
        self.idx, self.own = u[k], own[first][k]
    def q(self, question):
        n = norm(question)
        if len(n.split()) >= 3 and n in self.qn: return self.qn[n]
        c = collections.Counter(i for x in g5(question) if x in self.rare for i in self.rare[x])
        for i, v in sorted(c.items(), key=lambda x: -x[1]):
            if v < max(2, -(-2 * self.nrare[i] // 5)): break
            if close(self.it[i][1], question): return i
        return -1
    def ng(self, ids, need=2):
        h = hashes(np.asarray(ids, dtype=np.uint64))
        if not len(h): return -1
        pos = np.minimum(np.searchsorted(self.idx, h), len(self.idx) - 1); bad = self.idx[pos] == h
        if not bad.any(): return -1
        v, n = np.unique(self.own[pos[bad]], return_counts=True); v = v[n >= need]
        return int(v[0]) if len(v) else -1
_D = None
NG_NEED = 2; NG_ON_QS = False
def _chk(args):
    text, qs = args
    for q in qs:
        i = _D.q(q)
        if i >= 0: return i, 'q'
    # maths: 13-grams of the problem text only (solutions share LaTeX phrasing across unrelated problems)
    src = '\n'.join(qs) if (NG_ON_QS and qs) else text
    ids = TOK.encode(ASY.sub(' ', src), add_special_tokens=False).ids     # shared Asymptote preambles are not overlap
    i = _D.ng(ids, NG_NEED)
    return (i, 'ngram13') if i >= 0 else (-1, None)
def _init():
    global _D
    _D = Decon39()
QUIZ = re.compile(r'(?m)^\s*\(?A[.)]\s+\S.*\n\s*\(?B[.)]\s+\S')
def finalize(name, docs, prose=False, procs=int(os.environ.get("M39_PROCS", "16")), ng_need=2, ng_on_qs=False, salt=None):
    """salt (default: the set name, since 2026-11-16): the worker half is md5(salt + text) parity.  Unsalted parity sent
    99.5% of howto_m39 to w0, because life29's own w0/w1 split used the same unsalted rule."""
    salt = name if salt is None else salt
    global NG_NEED, NG_ON_QS
    NG_NEED = ng_need; NG_ON_QS = ng_on_qs
    from multiprocessing import Pool
    c = collections.Counter(); seen = set(); keep = []
    ZW = re.compile('[\u200b\u200c\u200d\u2060\ufeff]')
    for d in docs:
        if ZW.search(d['text']): d['text'] = ZW.sub('', d['text']); c['zero_width_stripped'] += 1
        h = hashlib.md5(d['text'].encode()).digest()
        if h in seen: c['drop_exact_dup'] += 1; continue
        seen.add(h); keep.append(d)
    if _D is None: _init()                                   # built once in the parent; forked workers share it
    with Pool(procs) as P: R = P.map(_chk, [(d['text'], d.get('qs') or []) for d in keep], chunksize=64)
    hits = collections.Counter(); ex = []; clean = []
    for d, (i, how) in zip(keep, R):
        if i >= 0:
            hits[_D.sets[i]] += 1
            if len(ex) < 5: ex.append({'how': how, 'test_set': _D.sets[i], 'test': _D.it[i][1][:200], 'doc': d['text'][:300]})
            continue
        clean.append(d)
    lab = collections.Counter(str(d['label']) for d in clean if d.get('label') is not None)
    quiz = sum(bool(QUIZ.search(d['text'])) for d in clean) if prose else None
    halves = {0: [], 1: []}
    for d in clean: halves[hashlib.md5((salt + d['text']).encode()).digest()[0] & 1].append(d['text'])
    st = {'name': name, 'docs_in': len(docs), 'docs_out': len(clean), 'decon_removed': sum(hits.values()), 'decon_by_set': dict(hits.most_common()),
          'decon_examples': ex, 'label_hist': dict(sorted(lab.items())), **dict(c)}
    if prose: st['quiz_block_docs'] = quiz; st['quiz_block_pct'] = round(100 * quiz / max(1, len(clean)), 3)
    # yes/no balance of every set (decay finding 2026-11-15: BoolQ predictions drifted to "no"), and solution length
    # for maths sets (GSM8K CoT got shorter after the decay mix): builders put the solution texts in d['sols']
    yn = collections.Counter(m.lower() for d in clean for m in re.findall(r'(?im)^(?:answer|a)\s*:\s*(yes|no)\b', d['text']))
    if sum(yn.values()): st['yesno_answers'] = dict(yn); st['yes_pct'] = round(100 * yn['yes'] / sum(yn.values()), 2)
    sols = [x for d in clean for x in d.get('sols', [])]
    if sols:
        L2 = sorted(len(x) for x in sols); S2 = sorted(len(re.findall(r'[.!?](?:\s|$)', x)) + 1 for x in sols)
        st['solutions'] = len(sols); st['median_solution_chars'] = L2[len(L2) // 2]; st['median_solution_sentences'] = S2[len(S2) // 2]
        st['short_solution_pct_lt150chars'] = round(100 * sum(x < 150 for x in L2) / len(L2), 2)
    Ld = sorted(len(d['text']) for d in clean); st['median_doc_chars'] = Ld[len(Ld) // 2] if Ld else 0
    rng = random.Random(39)
    with open(f'{W}/samples/{name}.txt', 'w') as f:
        for w in (0, 1):
            for t in rng.sample(halves[w], min(10, len(halves[w]))): f.write(f'\n######## {name} w{w}\n{t[:6000]}\n')
    for w in (0, 1):
        od = f'{OUT}/w{w}/{name}'
        if os.path.exists(f'{od}/part_0000.u16'): raise SystemExit(f'refusing to overwrite {od}')
        os.makedirs(od, exist_ok=True); n_tok = 0; parts = [np.zeros(1, np.uint16)]
        for i in range(0, len(halves[w]), 4096):
            for e in TOK.encode_batch(halves[w][i:i + 4096], add_special_tokens=False):
                x = np.asarray(e.ids, dtype=np.uint16); parts += [x, np.zeros(1, np.uint16)]; n_tok += len(x)
        np.concatenate(parts).tofile(f'{od}/part_0000.u16')
        os.system(f'cd {od} && md5sum part_0000.u16 > MD5SUMS')
        st[f'w{w}_docs'] = len(halves[w]); st[f'w{w}_tokens'] = n_tok
    json.dump(st, open(f'{W}/stats/{name}.json', 'w'), ensure_ascii=False, indent=1)
    print('FINAL39', json.dumps({k: v for k, v in st.items() if k != 'decon_examples'}, ensure_ascii=False), flush=True)
    return st
def letters_shuffle(rng, correct, wrong, n_letters=None):
    """options in random order with the correct one at a uniformly drawn position"""
    opts = list(wrong); rng.shuffle(opts); k = rng.randrange(len(opts) + 1); opts.insert(k, correct)
    return opts, 'ABCDEFGHIJ'[k]
