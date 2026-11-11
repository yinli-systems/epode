#!/usr/bin/env python3
"""Shared pieces of the v19 data build: per-item 13-token decontamination (the 7B rule), short-question
near-duplicate removal for open-domain QA, and the uint16 reel writer.

Decontamination: a document is dropped when it shares >= max(2, 20% of the windows) of ONE test item, against
  A  the 7B index (/opt/data17/reels65/_decon65_*.npy: 46 base-model test sets, boilerplate windows removed), and
  B  an index built here from the frontier test texts (decon18/*.txt: GPQA, HLE, SimpleQA, AIME, HMMT, BBEH,
     LiveCodeBench, SciCode), windows that occur in >= 3 test texts removed.
Open-domain questions are shorter than 13 tokens, so QA pairs are also checked against the test questions themselves
(QDecon): same normalized question, or content-word Jaccard >= 0.7 with any test question.
"""
import glob, hashlib, json, os, random, re
import numpy as np

ROOT = os.environ.get('KF19_ROOT', '/opt/data19')
RAW, OUT, DEC = f'{ROOT}/raw', f'{ROOT}/out', f'{ROOT}/decon'
TOK = os.environ.get('KF19_TOK', '/opt/剪辑小模型/step_9000/hf/tokenizer.json')       # = tok17/bpe65536_r1.json (same md5)
N, FRAC, MIN_WIN = 13, 0.2, 2
_tok = None


def tok():
    global _tok
    if _tok is None:
        from tokenizers import Tokenizer
        _tok = Tokenizer.from_file(TOK)
    return _tok


def ngram_hashes(ids):                                  # identical to rebuild17.ngram_hashes
    ids = np.asarray(ids, dtype=np.uint64)
    if len(ids) < N:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(len(ids) - N + 1, dtype=np.uint64)
    for i in range(N):
        h = h * np.uint64(1000003) + ids[i:len(ids) - N + 1 + i] + np.uint64(1)
    return h


class Decon:
    def __init__(self):
        self.sets = [(np.load(f'{DEC}/_decon65_index.npy'), np.load(f'{DEC}/_decon65_items.npy'), np.load(f'{DEC}/_decon65_nwin.npy'))]
        b = f'{DEC}/_decon18_index.npy'
        if not os.path.exists(b):
            lines = [l for f in sorted(glob.glob(f'{DEC}/decon18/*.txt')) for l in open(f, errors='ignore').read().splitlines() if len(l) >= 20]
            per = [np.unique(ngram_hashes(np.asarray(e.ids, dtype=np.uint64))) for e in tok().encode_batch(lines, add_special_tokens=False)]
            full, first, ntest = np.unique(np.concatenate(per), return_index=True, return_counts=True)
            owner = np.repeat(np.arange(len(per), dtype=np.int32), [len(x) for x in per])[first]
            keep = ntest < 3
            np.save(b, full[keep]); np.save(f'{DEC}/_decon18_items.npy', owner[keep]); np.save(f'{DEC}/_decon18_nwin.npy', np.array([len(x) for x in per], dtype=np.int32))
            print(f'DECON18 index: {len(lines)} test texts, {int(keep.sum())} windows kept of {len(full)}', flush=True)
        self.sets.append((np.load(b), np.load(f'{DEC}/_decon18_items.npy'), np.load(f'{DEC}/_decon18_nwin.npy')))

    def hits(self, encs):
        """encs: list of uint32 id arrays -> bool array, True = contaminated."""
        hs = [np.unique(ngram_hashes(x)) for x in encs]
        hit = np.zeros(len(encs), dtype=bool)
        if not hs: return hit
        allh = np.concatenate(hs)
        if not len(allh): return hit
        owner = np.repeat(np.arange(len(encs)), [len(h) for h in hs])
        for idx, items, nwin in self.sets:
            pos = np.minimum(np.searchsorted(idx, allh), len(idx) - 1); bad = idx[pos] == allh
            if bad.any():
                di, it = owner[bad].astype(np.int64), items[pos[bad]].astype(np.int64)
                key, cnt = np.unique(di * (1 << 32) + it, return_counts=True)
                kd, ki = key >> 32, key & ((1 << 32) - 1)
                hit[np.unique(kd[cnt >= np.maximum(MIN_WIN, np.ceil(FRAC * nwin[ki]))])] = True
        return hit


STOP = set('a an the of in on at to for by with from and or is are was were be been do does did what which who whom whose when where why how '
           'that this these those it its as s t name called known many much first last one'.split())


def qwords(q):
    return [w for w in re.findall(r'[a-z0-9]+', q.lower()) if w not in STOP]


class QDecon:
    """Near-duplicate check of short questions against open-domain QA test questions."""
    def __init__(self, questions):
        self.keys = set(); self.sets = []; self.inv = {}
        for q in questions:
            w = qwords(q)
            if not w: continue
            self.keys.add(' '.join(w)); s = frozenset(w); i = len(self.sets); self.sets.append(s)
            for x in s: self.inv.setdefault(x, []).append(i)
        self.df = {w: len(v) for w, v in self.inv.items()}

    def dup(self, q, thr=0.7):
        w = qwords(q)
        if not w: return False
        if ' '.join(w) in self.keys: return True
        s = set(w); cand = set()
        for x in sorted((x for x in s if x in self.inv), key=lambda x: self.df[x])[:3]:      # the three rarest shared words
            if self.df[x] <= 2000: cand.update(self.inv[x])
        for i in cand:
            t = self.sets[i]; inter = len(s & t)
            if inter and inter / (len(s) + len(t) - inter) >= thr: return True
        return False


def test_questions():
    """Questions of the open-domain QA test sets from the decontamination texts (question text only where it can be cut)."""
    out = []
    for f, cut in (('decon/nq.txt', None), ('decon/triviaqa.txt', None), ('decon18/simpleqa.txt', '?'), ('decon18/simpleqa_verified.txt', '?'), ('decon/squad.txt', '?'),
                   ('decon/drop.txt', '?'), ('decon/coqa.txt', '?')):
        p = f'{DEC}/{f}'
        if not os.path.exists(p): continue
        for l in open(p, errors='ignore').read().splitlines():
            l = l.strip()
            if not l: continue
            if cut and cut in l: l = l[:l.rindex(cut) + 1]
            out.append(l)
    return out


class Writer:
    """Encodes documents to bpe65536, drops contaminated ones, writes <OUT>/<domain>/part_NNNN.u16 (0 before every document)."""
    def __init__(self, domain, decon, part_tokens=200_000_000, sample=400, seed=19):
        self.d, self.decon, self.part_tokens = domain, decon, part_tokens
        self.dir = f'{OUT}/{domain}'; os.makedirs(self.dir, exist_ok=True); os.makedirs(f'{OUT}/_samples', exist_ok=True)
        for f in glob.glob(f'{self.dir}/part_*.u16'): os.remove(f)
        self.buf, self.n_buf, self.part = [], 0, 0
        self.st = dict(docs_in=0, contaminated=0, docs=0, tokens=0); self.rng = random.Random(seed); self.sample, self.keep = sample, []
        self.pending = []

    def add(self, text):
        self.pending.append(text)
        if len(self.pending) >= 4096: self._flush()

    def _flush(self):
        if not self.pending: return
        texts, self.pending = self.pending, []
        encs = [np.asarray(e.ids, dtype=np.uint32) for e in tok().encode_batch(texts, add_special_tokens=False)]
        hit = self.decon.hits(encs) if self.decon else np.zeros(len(encs), dtype=bool)
        for t, x, bad in zip(texts, encs, hit):
            self.st['docs_in'] += 1
            if bad: self.st['contaminated'] += 1; continue
            if not len(x): continue
            self.buf.append(np.concatenate([[0], x])); self.n_buf += len(x) + 1; self.st['docs'] += 1; self.st['tokens'] += len(x)
            if len(self.keep) < self.sample: self.keep.append(t)
            elif self.rng.random() < self.sample / self.st['docs']: self.keep[self.rng.randrange(self.sample)] = t
        if self.n_buf >= self.part_tokens: self._part()

    def _part(self):
        if not self.buf: return
        arr = np.concatenate(self.buf + [np.zeros(1, np.uint32)]); assert arr.max() < 65536
        p = f'{self.dir}/part_{self.part:04d}.u16'; arr.astype(np.uint16).tofile(p + '.tmp'); os.replace(p + '.tmp', p)
        self.part += 1; self.buf, self.n_buf = [], 0

    def close(self, extra=None):
        self._flush(); self._part()
        with open(f'{OUT}/_samples/{self.d}.jsonl', 'w') as f:
            for t in self.keep: f.write(json.dumps({'text': t}, ensure_ascii=False) + '\n')
        st = dict(self.st, **(extra or {})); p = f'{OUT}/_stats19.json'
        allst = json.load(open(p)) if os.path.exists(p) else {}
        allst[self.d] = st; json.dump(allst, open(p + '.tmp', 'w'), indent=1); os.replace(p + '.tmp', p)
        print(f'DOMAIN {self.d}: {st}', flush=True)
        return st


def shuffled(it, rng, buf=200_000):
    """Streaming shuffle with a bounded buffer."""
    pool = []
    for x in it:
        pool.append(x)
        if len(pool) >= buf:
            i = rng.randrange(len(pool)); pool[i], pool[-1] = pool[-1], pool[i]; yield pool.pop()
    rng.shuffle(pool); yield from pool


def grouped(it, k, sep='\n\n'):
    cur = []
    for x in it:
        cur.append(x)
        if len(cur) == k: yield sep.join(cur); cur = []
    if cur: yield sep.join(cur)
