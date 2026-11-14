"""Strict commonsense decontamination index for life29 (2026-11-14).
Items: HellaSwag val (lm-eval docs) + HellaSwag test (HF Rowan/hellaswag), each context with each of its 4 endings;
PIQA val goal + each solution; WinoGrande val sentence with each option; BoolQ val passage + question; OBQA test,
ARC-Easy/Challenge test question + each choice; SciQ test support + question.  A document is contaminated when it
shares >= 2 13-gram windows (bpe65536) with any one item.  Writes /opt/t18/weak/kf/strict29_{index,items}.npy.
usage: strict29.py build | strict29.py check"""
import os, sys, json, re, random, subprocess, numpy as np
os.environ.setdefault('KF19_ROOT', '/opt/t18/weak/kf'); os.environ.setdefault('KF19_TOK', '/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
sys.path.insert(0, '/opt/keyframe-v12-20261106'); import data19 as D
OUTD = '/opt/t18/weak/kf'
def pre(t):
    t = t.strip().replace(" [title]", ". "); t = re.sub("\\[.*?\\]", "", t); return t.replace("  ", " ")
def items():
    docs = {}
    for l in open('/opt/t18/avg8q/res_avg_27000/avg8/hellaswag.samples.jsonl'):
        d = json.loads(l); docs.setdefault(d['task'], []).append(d['doc'] if isinstance(d['doc'], dict) else json.loads(d['doc']))
    out = []
    def hs(d):
        ctx = pre(d['ctx']); return [ctx + ' ' + pre(e) for e in d['endings']]
    for d in docs['hellaswag']: out += hs(d)
    from datasets import load_dataset
    for d in load_dataset('Rowan/hellaswag', split='test'): out += hs(d)
    for d in docs['piqa']: out += [d['goal'] + ' ' + d['sol1'], d['goal'] + ' ' + d['sol2']]
    for d in docs['winogrande']: out += [d['sentence'].replace('_', d['option1']), d['sentence'].replace('_', d['option2'])]
    for d in docs['boolq']: out += [d['passage'] + ' ' + d['question']]
    for d in docs['openbookqa']: out += [d['question_stem'] + ' ' + c for c in d['choices']['text']]
    for t in ('arc_easy', 'arc_challenge'):
        for d in docs[t]: out += [d['question'] + ' ' + c for c in d['choices']['text']]
    for d in docs['sciq']: out += [d['support'] + ' ' + d['question']]
    return out
class Strict:
    def __init__(self):
        self.idx = np.load(f'{OUTD}/strict29_index.npy'); self.own = np.load(f'{OUTD}/strict29_items.npy')
    def hits(self, encs):
        hit = np.zeros(len(encs), dtype=bool)
        hs = [np.unique(D.ngram_hashes(x)) for x in encs]
        if not hs or not sum(len(h) for h in hs): return hit
        allh = np.concatenate(hs); owner = np.repeat(np.arange(len(encs)), [len(h) for h in hs])
        pos = np.minimum(np.searchsorted(self.idx, allh), len(self.idx) - 1); bad = self.idx[pos] == allh
        if bad.any():
            key, cnt = np.unique(owner[bad].astype(np.int64) * (1 << 32) + self.own[pos[bad]].astype(np.int64), return_counts=True)
            hit[np.unique((key >> 32)[cnt >= 2])] = True
        return hit
if __name__ == '__main__':
    if sys.argv[1] == 'build':
        its = items(); print('items', len(its), flush=True)
        per = [np.unique(D.ngram_hashes(np.asarray(e.ids, dtype=np.uint64))) for e in D.tok().encode_batch(its, add_special_tokens=False)]
        full = np.concatenate(per); own = np.repeat(np.arange(len(per), dtype=np.int32), [len(x) for x in per])
        o = np.argsort(full, kind='stable'); full, own = full[o], own[o]
        # windows shared by many items are generic phrases: drop windows owned by > 20 items
        u, first, cnt = np.unique(full, return_index=True, return_counts=True)
        keep = cnt <= 20
        # keep one owner per window (the first); duplicates of the same window across items are rare after the cut
        np.save(f'{OUTD}/strict29_index.npy', u[keep]); np.save(f'{OUTD}/strict29_items.npy', own[first][keep])
        print('windows', len(u), 'kept', int(keep.sum()), flush=True)
    st = Strict(); random.seed(1)
    its = items() if sys.argv[1] == 'check' else its
    def test(name, texts):
        encs = [np.asarray(e.ids, dtype=np.uint32) for e in D.tok().encode_batch(texts, add_special_tokens=False)]
        print(f'{name:44s} n={len(texts)} hit={100*st.hits(encs).mean():.2f}%', flush=True)
    filler = "People often spend a long afternoon reading a book in the park while the weather is still warm enough. " * 3
    s = random.sample(its[:40168], 400)
    test('POS hellaswag val item inside filler', [filler + x + ' ' + filler for x in s])
    test('POS piqa/wg/boolq/obqa/arc/sciq items', random.sample(its[80180:], 600))
    web = []; p = '/opt/t18/weak/hf/documents/CC_shard_00000000_processed.jsonl.zst'
    pr = subprocess.Popen(['zstd', '-dc', p], stdout=subprocess.PIPE, text=True)
    for i, line in enumerate(pr.stdout):
        web.append(json.loads(line)['text'])
        if len(web) >= 5000: break
    pr.kill(); test('NEG raw web docs (shard 0)', web)
