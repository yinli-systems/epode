#!/usr/bin/env python3
"""Near-duplicate contamination audit: how much of each eval item appears in the question-format training data.

The build-time filter drops a training document if it shares any 13-gram with the eval index, which catches copies but
not paraphrases or partial overlaps. Here, each eval item's body (template header removed, gold answer appended) is
split into word 8-grams; 8-grams shared by more than 5 eval items (generic phrasing) are ignored. Training documents
are decoded from the reels and scanned; an item's overlap is the largest fraction of its 8-grams found in any one
training document. Items with overlap >= 0.5 are reported as near duplicates, per eval task and training domain.

usage: audit14.py --reels /opt/data14/reels --out audit.json [--sample bench_en=1,fc_mmlu=0.1,...] [--workers 8]
"""
import argparse, collections, glob, json, os, random, re
from multiprocessing import Pool
import numpy as np

EVAL = '/opt/omni-tide-20261102/data/keyframe_evalset_v4.json'
GEN = '/opt/omni-tide-20261102/data/keyframe_genevalset_v2.json'
CODE = '/opt/omni-tide-20261102/data/codeset.json'
TOK = '/opt/keyframe-v12-20261106/tok/bpe49152.json'
WORD = re.compile(r'[㐀-鿿]|[^\W_]+', re.UNICODE)
N = 8
HEADER = re.compile(r'^(The following are [^\n]*\n\n|以下是[^\n]*\n\n)')
DEFAULT_SAMPLE = dict(bench_mmlu=1, bench_mmlu_cf=1, bench_en=1, bench_zh=1, bench_zh_cf=1, bench_gsm=1, bench_mbpp=1,
                      sci_mmlu=1, code_he=1, fc_mmlu=0.15, synth_qa=0.05, flan=0.05, wiki_rcqa=0.05, tulu_sft=0.2, gen_reason=0.03)


def grams(text):
    w = [x.lower() for x in WORD.findall(text)]
    return {hash(' '.join(w[i:i + N])) for i in range(len(w) - N + 1)}


def eval_items():
    out = []
    for it in json.load(open(EVAL)):
        ctx, cont = it['choices'][it['gold']]
        out.append((it['task'], HEADER.sub('', ctx) + cont))
    g = json.load(open(GEN))['gsm8k']['items']
    out += [('gsm8k', i['q']) for i in g]
    c = json.load(open(CODE))
    out += [('humaneval', i['prompt']) for i in c['humaneval']] + [('mbpp', i['text'] + '\n' + '\n'.join(i['test_list'])) for i in c['mbpp']]
    return out


class W:
    index = None; sizes = None; tok = None


def setup(index_path):
    from tokenizers import Tokenizer
    d = np.load(index_path, allow_pickle=True).item()
    W.index, W.sizes = d['index'], d['sizes']
    W.tok = Tokenizer.from_file(TOK)


def scan(job):
    path, rate, seed = job
    rng = random.Random(seed)
    a = np.memmap(path, dtype=np.uint16, mode='r')
    cuts = np.flatnonzero(a == 0)
    best, docs = {}, 0
    starts = list(zip(cuts, list(cuts[1:]) + [len(a)]))
    chosen = [s for s in starts if rng.random() < rate]
    for k in range(0, len(chosen), 512):
        batch = chosen[k:k + 512]
        texts = W.tok.decode_batch([a[s + 1:e].tolist() for s, e in batch])
        for t in texts:
            docs += 1
            hit = collections.Counter()
            for h in grams(t):
                for i in W.index.get(h, ()):
                    hit[i] += 1
            for i, n in hit.items():
                f = n / W.sizes[i]
                if f > best.get(i, 0):
                    best[i] = f
    return path, docs, best


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--reels', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--sample', default=''); ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    sample = dict(DEFAULT_SAMPLE)
    for kv in filter(None, a.sample.split(',')):
        k, v = kv.split('='); sample[k] = float(v)
    items = eval_items()
    per = [grams(t) for _, t in items]
    df = collections.Counter(h for g in per for h in g)
    index = collections.defaultdict(list)
    sizes = []
    for i, g in enumerate(per):
        keep = [h for h in g if df[h] <= 5]
        sizes.append(max(1, len(keep)))
        for h in keep:
            index[h].append(i)
    ipath = a.out + '.index.npy'
    np.save(ipath, dict(index=dict(index), sizes=sizes), allow_pickle=True)
    jobs = []
    for dom, rate in sample.items():
        for k, f in enumerate(sorted(glob.glob(f'{a.reels}/{dom}/*.u16'))):
            jobs.append((f, rate, hash((dom, k)) & 0xffffffff))
    print('ITEMS', len(items), 'JOBS', len(jobs), flush=True)
    best_by_dom, docs_by_dom = collections.defaultdict(dict), collections.Counter()
    with Pool(a.workers, initializer=setup, initargs=(ipath,)) as pool:
        for path, docs, best in pool.imap_unordered(scan, jobs):
            dom = os.path.basename(os.path.dirname(path))
            docs_by_dom[dom] += docs
            bd = best_by_dom[dom]
            for i, f in best.items():
                if f > bd.get(i, 0):
                    bd[i] = f
    tasks = collections.defaultdict(list)
    for i, (t, _) in enumerate(items):
        tasks[t].append(i)
    report = dict(n=N, scanned_docs=dict(docs_by_dom), sample=sample, tasks={})
    for t, ids in sorted(tasks.items()):
        row = dict(items=len(ids), near_dup_0_5={}, near_dup_0_8={})
        for dom, bd in best_by_dom.items():
            c5 = sum(bd.get(i, 0) >= .5 for i in ids); c8 = sum(bd.get(i, 0) >= .8 for i in ids)
            if c5:
                row['near_dup_0_5'][dom] = c5; row['near_dup_0_8'][dom] = c8
        allbest = [max((bd.get(i, 0) for bd in best_by_dom.values()), default=0) for i in ids]
        row['any_0_5'] = sum(f >= .5 for f in allbest); row['any_0_8'] = sum(f >= .8 for f in allbest)
        row['examples'] = [items[i][1][:200] for i, f in zip(ids, allbest) if f >= .8][:3]
        report['tasks'][t] = row
        print('TASK', t, json.dumps({k: v for k, v in row.items() if k != 'examples'}), flush=True)
    json.dump(report, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('AUDIT_DONE', flush=True)
