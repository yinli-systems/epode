#!/usr/bin/env python3
"""law29: US law text for the weakest MMLU / MMLU-Pro subjects (professional_law 35.9 on 1,534 questions, MMLU-Pro law
16.3), from pile-of-law/pile-of-law (CC BY-NC-SA; the model is non-commercial), 2026-11-14.
  core     examoutlines (law-school / bar exam outlines), fre (Federal Rules of Evidence), frcp (Civil Procedure),
           cc_casebooks (Open Casebooks), constitutions: all documents, >= 500 chars
  opinions courtlisteneropinions file 0: opinions of 5,000-40,000 chars whose text has the doctrinal words of the
           bar-exam subjects (negligence, contract, evidence, hearsay, due process, ...: >= 6 distinct hits),
           1 in 3 of those; page furniture lines (docket numbers alone, "Page N", "FILED", "*123") removed
Every document passes data19 Decon (decon65 + decon18).  Halves for worker 0 / 1 by text-hash parity.
usage: KF19_ROOT=/opt/t18/weak/law29 law29.py"""
import os, sys, json, re, lzma, hashlib, random, collections
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import data19 as D
from huggingface_hub import hf_hub_download, list_repo_files
REPO = 'pile-of-law/pile-of-law'; HF = '/opt/t18/weak/hf/pile-of-law'
CORE = ['examoutlines', 'fre', 'frcp', 'cc_casebooks', 'constitutions']
DOCTRINE = re.compile(r'(?i)\b(negligen\w+|duty of care|proximate cause|strict liability|battery|assault|trespass|nuisance|'
                      r'defamation|contract\w*|consideration|promissory estoppel|breach|damages|hearsay|admissib\w+|'
                      r'relevan\w+|privilege\w*|due process|equal protection|first amendment|fourth amendment|search and seizure|'
                      r'miranda|mens rea|murder|manslaughter|burglary|larceny|robbery|conspiracy|easement|covenant|adverse '
                      r'possession|fee simple|mortgage|landlord|tenant|jurisdiction|summary judgment|res judicata|'
                      r'collateral estoppel|joinder|class action|commerce clause|standing|offer and acceptance|parol evidence|'
                      r'statute of frauds|mistake|duress|unconscionab\w+|warranty|bailment|agency|fiduciary)\b')
FURN = re.compile(r'^\s*(\*?\d{1,4}\s*$|page \d+|filed\b|no\. \d|\[\*+\d+\]|-\s*\d+\s*-|case \d|docket)', re.I)
def rows(f):
    p = hf_hub_download(REPO, f, repo_type='dataset', local_dir=HF)
    with lzma.open(p, 'rt') as fh:
        for line in fh: yield json.loads(line)
def tidy(t):
    t = '\n'.join(l for l in t.split('\n') if not FURN.match(l))
    return re.sub(r'\n{3,}', '\n\n', t).strip()
def main():
    dec = D.Decon(); W = {}
    for k in (0, 1):
        w = D.Writer('law29', dec); w.dir = f'{D.OUT}/w{k}/law29'; os.makedirs(w.dir, exist_ok=True); W[k] = w
    c = collections.Counter(); rng = random.Random(29)
    fs = list_repo_files(REPO, repo_type='dataset')
    for name in CORE:
        for f in sorted(x for x in fs if x.startswith(f'data/train.{name}.') or x.startswith(f'data/validation.{name}.')):
            for r in rows(f):
                t = tidy(r.get('text') or '')
                if len(t) < 500: c[name + '_short'] += 1; continue
                W[hashlib.md5(t.encode()).digest()[0] & 1].add(t); c[name] += 1
            print('LAW', f, json.dumps(c), flush=True)
    f = 'data/train.courtlisteneropinions.0.jsonl.xz'
    for r in rows(f):
        t = r.get('text') or ''; c['op_in'] += 1
        if not 5000 <= len(t) <= 40000: continue
        if len({m.lower() for m in DOCTRINE.findall(t)}) < 6: continue
        c['op_doctrinal'] += 1
        if rng.random() >= 1 / 3: continue
        t = tidy(t); W[hashlib.md5(t.encode()).digest()[0] & 1].add(t); c['opinions'] += 1
    out = {}
    for k, w in W.items():
        w._flush(); w._part(); out[f'w{k}'] = dict(w.st)
    with open(f'{D.OUT}/_samples29_law29.jsonl', 'w') as fh:
        for x in W[0].keep[:60]: fh.write(json.dumps({'text': x[:4000]}, ensure_ascii=False) + '\n')
    json.dump(dict(out, **c), open(f'{D.OUT}/_stats29_law29.json', 'w'), indent=1)
    print('DOMAIN law29', json.dumps(out), json.dumps(c), flush=True); print('BUILD29_DONE', flush=True)
if __name__ == '__main__':
    main()
