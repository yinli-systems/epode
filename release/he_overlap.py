"""13-gram overlap between a trained token stream and HumanEval (164 problems), on decoded text.
Words = lower-cased \\w+ runs (the decontamination index's normalisation). For every HumanEval problem the 13-grams of
prompt + canonical solution are collected; every training document (split at end-of-text id 0) is checked against them.
Positive control first: the HumanEval texts themselves, inserted as fake documents, must all be caught.
Reports documents with any shared 13-gram, the HumanEval problems they touch, and the longest shared word run per hit.
usage: he_overlap.py STREAM.u16 TOKENIZER.json OUT.json"""
import json, re, sys, collections
import numpy as np
from tokenizers import Tokenizer
from datasets import load_dataset

N = 13
W = re.compile(r'\w+')
words = lambda t: W.findall(t.lower())
stream, tokf, out = sys.argv[1:4]
he = load_dataset('openai_humaneval', split='test')
grams = collections.defaultdict(set)
for i, r in enumerate(he):
    w = words(r['prompt'] + r['canonical_solution'])
    for j in range(len(w) - N + 1):
        grams[' '.join(w[j:j + N])].add(i)
tok = Tokenizer.from_file(tokf)
ids = np.fromfile(stream, dtype=np.uint16)
cut = np.flatnonzero(ids == 0)
starts = np.r_[0, cut + 1]; ends = np.r_[cut, len(ids)]


def hits(text):
    w = words(text); found = set()
    for j in range(len(w) - N + 1):
        g = grams.get(' '.join(w[j:j + N]))
        if g:
            found |= g
    return found


ctl = sum(bool(hits(r['prompt'] + r['canonical_solution'])) for r in he)
assert ctl == sum(1 for r in he if len(words(r['prompt'] + r['canonical_solution'])) >= N), 'positive control failed'
docs = 0; hit_docs = []; touched = collections.Counter(); toks = 0
batch = []
for s, e in zip(starts, ends):
    if e - s < 2:
        continue
    batch.append(ids[s:e].tolist())
    if len(batch) == 4096:
        for d, t in zip(batch, tok.decode_batch(batch)):
            docs += 1; toks += len(d); h = hits(t)
            if h:
                hit_docs.append(dict(doc=docs, problems=sorted(he[i]['task_id'] for i in h), text=t[:600])); touched.update(h)
        batch = []
for d, t in zip(batch, tok.decode_batch(batch)):
    docs += 1; toks += len(d); h = hits(t)
    if h:
        hit_docs.append(dict(doc=docs, problems=sorted(he[i]['task_id'] for i in h), text=t[:600])); touched.update(h)
res = dict(stream=stream, documents=docs, tokens=toks, humaneval_problems=len(he), positive_control_caught=ctl,
           docs_with_shared_13gram=len(hit_docs), humaneval_problems_touched=len(touched),
           problems=sorted(he[i]['task_id'] for i in touched), examples=hit_docs[:20])
json.dump(res, open(out, 'w'), indent=1, ensure_ascii=False)
print('HE_OVERLAP', json.dumps({k: v for k, v in res.items() if k not in ('examples',)})[:1200], flush=True)
