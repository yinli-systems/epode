#!/usr/bin/env python3
"""decon30: one decontamination layer for every reasoning / QA set built from 2026-11-14 on.
  1. data19 Decon (decon65 + decon18, 13-gram, >= 20% of an item's windows) and strict29 (commonsense sets, >= 2 windows)
  2. test13: 13-gram windows (bpe65536) of the FULL test sets of MMLU (14,042), MMLU-Pro (12,032), ARC-Easy / Challenge
     (3,548), GSM8K (1,319), GSM-Symbolic main / P1 / P2 (12,500) and GSM-Plus (10,552); item text = question + options
     for the multiple-choice sets, the question only for the GSM family (their solutions' calculator-style arithmetic
     "<<6*2=12>>12" made 63% of GSM8K-train-based items look contaminated; decon65 already holds GSM8K test q+a); a document is contaminated when it shares >= 2 windows with one item (windows owned by > 20 items are
     template text and dropped)
  3. question level: the normalized question (lower-case words) equals a test question, or shares >= max(2, 40% of the
     test question's) 5-word sequences with it, counting only sequences that occur in <= 10 questions of the same test set (GSM-Plus and
     GSM-Symbolic repeat GSM8K test text, so a pooled count hid GSM8K; 8-word sequences caught only 41-51% of GSM8K /
     ARC / MMLU questions with one word changed)
Test items come from the eval pod's own sample files (lm-eval docs) plus apple/GSM-Symbolic and qintongli/GSM-Plus.
usage: decon30.py build | decon30.py ctl"""
import os, sys, json, re, glob, random, collections, time
import numpy as np
os.environ.setdefault('KF19_ROOT', '/opt/t18/weak/kf'); os.environ.setdefault('KF19_TOK', '/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/t18/weak')
import data19 as D
from strict29 import Strict
OUTD = '/opt/t18/weak/kf'
def J(x):
    return json.loads(x) if isinstance(x, str) else x
def norm(s): return ' '.join(re.findall(r'[a-z0-9]+', s.lower()))
def g5(s):
    w = norm(s).split(); return {tuple(w[i:i + 5]) for i in range(len(w) - 4)}
def hf(repo, f):
    from huggingface_hub import hf_hub_download
    for k in range(20):
        try: return hf_hub_download(repo, f, repo_type='dataset', local_dir=f"/opt/t18/weak/hf/{repo.replace('/', '__')}")
        except Exception as e: print('RETRY', repo, f, repr(e)[:80], flush=True); time.sleep(min(120, 20 * (k + 1)))
    raise SystemExit('download failed ' + f)
def test_items():
    """-> list of (set, question, item_text)"""
    out = []
    for l in open('/opt/t18/avg8q/res_avg_27000/mmlu/mmlu.samples.jsonl'):
        d = J(json.loads(l)['doc']); out.append(('mmlu', d['question'], d['question'] + ' ' + ' '.join(d['choices'])))
    for l in open('/opt/t18/avg8q/res_avg_27000/pro/leaderboard_mmlu_pro.samples.jsonl'):
        d = J(json.loads(l)['doc']); out.append(('mmlu_pro', d['question'], d['question'] + ' ' + ' '.join(d['options'])))
    for l in open('/opt/t18/avg8q/res_avg_27000/avg8/hellaswag.samples.jsonl'):
        r = json.loads(l)
        if r['task'] in ('arc_easy', 'arc_challenge'):
            d = J(r['doc']); out.append(('arc', d['question'], d['question'] + ' ' + ' '.join(d['choices']['text'])))
    for l in open('/opt/t18/avg8q/res_avg_27000/gen/gsm8k_cot.samples.jsonl'):
        r = json.loads(l)
        if r.get('filter') != 'strict-match': continue
        d = J(r['doc']); out.append(('gsm8k', d['question'], d['question']))
    for cfg in ('main', 'p1', 'p2'):                       # apple/GSM-Symbolic: 5,000 / 5,000 / 2,500
        for x in open(hf('apple/GSM-Symbolic', f'{cfg}/test.jsonl')):
            if x.strip():
                r = json.loads(x); out.append(('gsm_symbolic', r['question'], r['question']))
    for x in open(hf('qintongli/GSM-Plus', 'data/test-00000-of-00001.jsonl')):  # 10,552 (testmini is a subset)
        if x.strip():
            r = json.loads(x); q = r.get('question') or ''
            if q: out.append(('gsm_plus', q, q))
    return out
def build():
    its = test_items(); print('items', collections.Counter(s for s, _, _ in its), flush=True)
    per = [np.unique(D.ngram_hashes(np.asarray(e.ids, dtype=np.uint64))) for e in D.tok().encode_batch([t for _, _, t in its], add_special_tokens=False)]
    full = np.concatenate(per); own = np.repeat(np.arange(len(per), dtype=np.int32), [len(x) for x in per])
    o = np.argsort(full, kind='stable'); full, own = full[o], own[o]
    u, first, cnt = np.unique(full, return_index=True, return_counts=True); keep = cnt <= 20
    np.save(f'{OUTD}/test30_index.npy', u[keep]); np.save(f'{OUTD}/test30_items.npy', own[first][keep])
    qs = [q for _, q, _ in its]
    json.dump({'sets': [s for s, _, _ in its], 'questions': qs}, open(f'{OUTD}/test30_questions.json', 'w'))
    print('test13 windows', len(u), 'kept', int(keep.sum()), flush=True)
class Decon30:
    def __init__(self, commonsense=True):
        self.d19 = D.Decon(); self.strict = Strict() if commonsense else None
        self.idx = np.load(f'{OUTD}/test30_index.npy'); self.own = np.load(f'{OUTD}/test30_items.npy')
        Q = json.load(open(f'{OUTD}/test30_questions.json')); self.qsets = Q['sets']; qs = Q['questions']
        self.qnorm = {norm(q) for q in qs}
        cnt = collections.defaultdict(collections.Counter); self.qg = []    # 5-gram counts within each test set
        for s, q in zip(self.qsets, qs):
            g = g5(q); self.qg.append(g); cnt[s].update(g)
        self.rare = {}                                         # 5-gram that is rare in its own set -> test question ids
        self.nrare = []
        for i, (s, g) in enumerate(zip(self.qsets, self.qg)):
            r = [x for x in g if cnt[s][x] <= 10]; self.nrare.append(len(r))
            for x in r: self.rare.setdefault(x, []).append(i)
        self.st = collections.Counter()
    def test13(self, encs):
        hit = np.zeros(len(encs), dtype=bool); hs = [np.unique(D.ngram_hashes(x)) for x in encs]
        if not sum(len(h) for h in hs): return hit
        allh = np.concatenate(hs); owner = np.repeat(np.arange(len(encs)), [len(h) for h in hs])
        pos = np.minimum(np.searchsorted(self.idx, allh), len(self.idx) - 1); bad = self.idx[pos] == allh
        if bad.any():
            key, c = np.unique(owner[bad].astype(np.int64) * (1 << 32) + self.own[pos[bad]].astype(np.int64), return_counts=True)
            hit[np.unique((key >> 32)[c >= 2])] = True
        return hit
    def qhit(self, question):
        if norm(question) in self.qnorm: return True
        c = collections.Counter(i for x in g5(question) if x in self.rare for i in self.rare[x])
        return any(n >= max(2, -(-2 * self.nrare[i] // 5)) for i, n in c.items())
    def hits(self, encs):
        h1 = self.d19.hits(encs); h2 = self.strict.hits(encs) if self.strict else np.zeros(len(encs), bool); h3 = self.test13(encs)
        self.st['d19'] += int(h1.sum()); self.st['strict29'] += int(h2.sum()); self.st['test13'] += int(h3.sum())
        return h1 | h2 | h3
def ctl():
    import pandas as pd
    dc = Decon30(); Q = json.load(open(f'{OUTD}/test30_questions.json')); rng = random.Random(0)
    by = collections.defaultdict(list)
    for s, q in zip(Q['sets'], Q['questions']): by[s].append(q)
    filler = 'A shop sells many items to people who live nearby, and the owner keeps careful records every day. '
    for s, qs in sorted(by.items()):
        smp = rng.sample(qs, min(200, len(qs)))
        e = [np.asarray(x.ids, dtype=np.uint32) for x in D.tok().encode_batch([filler + q + ' ' + filler for q in smp], add_special_tokens=False)]
        t13 = dc.test13(e).mean(); qh = np.mean([dc.qhit(q) for q in smp])
        ed = []
        for q in smp:
            w = q.split()
            if len(w) >= 12: w[len(w) // 2] = 'banana'; ed.append(' '.join(w))
        qe = np.mean([dc.qhit(q) for q in ed]) if ed else float('nan')
        print(f'POS {s:13s} n={len(qs):6d} 13-gram(question in filler)={100*t13:5.1f}%  question={100*qh:5.1f}%  question with one word changed={100*qe:5.1f}% (n={len(ed)})', flush=True)
    tr = pd.read_parquet('/opt/t18/weak/hf/openai__gsm8k/main/train-00000-of-00001.parquet')['question'].tolist()[:1000]
    print(f"NEG gsm8k train questions: question-level {100*np.mean([dc.qhit(q) for q in tr]):.2f}%", flush=True)
    e = [np.asarray(x.ids, dtype=np.uint32) for x in D.tok().encode_batch(tr, add_special_tokens=False)]
    print(f"NEG gsm8k train questions: test13 {100*dc.test13(e).mean():.2f}%", flush=True)
    tq = pd.read_parquet('/opt/t18/weak/hf/openai__gsm8k/main/train-00000-of-00001.parquet').to_dict('records')[:1000]
    e = [np.asarray(x.ids, dtype=np.uint32) for x in D.tok().encode_batch([f"Question: {r['question']}\nAnswer: {r['answer']}" for r in tq], add_special_tokens=False)]
    print(f"NEG gsm8k train question+answer: test13 {100*dc.test13(e).mean():.2f}%  data19 {100*dc.d19.hits(e).mean():.2f}%", flush=True)
def neg_extra(dc):
    import pandas as pd
    a = pd.read_parquet('/opt/t18/weak/hf/deepmind__aqua_rat/raw/train-00000-of-00001.parquet')['question'].tolist()[:2000]
    m = pd.read_parquet('/opt/t18/weak/hf/openlifescienceai__medmcqa/data/train-00000-of-00001.parquet')['question'].tolist()[:2000]
    for nm, qs in (('aqua train', a), ('medmcqa train', m)):
        h = [q for q in qs if dc.qhit(q)]
        print(f'question-level on {nm}: {100*len(h)/len(qs):.2f}%  e.g. {h[:2]}', flush=True)
if __name__ == '__main__':
    build() if sys.argv[1] == 'build' else None
    ctl(); neg_extra(Decon30())
