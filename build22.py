#!/usr/bin/env python3
"""drill22 -> token reels (2026-11-13). Training families only; the probe families are never written here.

Each family gives up to --cap DIFFERENT questions (a family with few possible questions gives fewer: it is not padded
with repeats). Every question is rendered once, in one layout (drill22/make.py shares). 3 to 6 bodies of mixed families
form one document, like a few-shot page. Documents pass the 13-token decontamination of data19.py against the 46
base-model test sets (and the frontier index when it is present in KF19_ROOT/decon), then go to worker 0 or 1 by the
parity of their text hash, as in build20.py.

usage: KF19_ROOT=/opt/data22 KF19_TOK=<tokenizer.json> build22.py [--cap 30000] [--seed 22]
       KF19_ROOT/decon must hold _decon65_index.npy, _decon65_items.npy, _decon65_nwin.npy (links to /opt/data17/reels65)
out:   KF19_ROOT/out/w0/drill22, w1/drill22 (uint16 parts), out/_samples/drill22.jsonl, out/_stats22.json
"""
import argparse, collections, glob, hashlib, json, os, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, HERE + '/drill22')
import data19 as D
import core, cond, rel, formal  # noqa: F401


class Decon65(D.Decon):
    """The 7B index only, for a pod without the frontier test texts."""
    def __init__(self):
        self.sets = [(np.load(f'{D.DEC}/_decon65_index.npy'), np.load(f'{D.DEC}/_decon65_items.npy'), np.load(f'{D.DEC}/_decon65_nwin.npy'))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cap', type=int, default=30000); ap.add_argument('--seed', type=int, default=22); a = ap.parse_args()
    both = os.path.exists(f'{D.DEC}/_decon18_index.npy') or glob.glob(f'{D.DEC}/decon18/*.txt')
    decon = D.Decon() if both else Decon65(); print('decontamination:', 'base-model + frontier indexes' if both else 'base-model index only', flush=True)
    rng = random.Random(a.seed); bodies = []; per = collections.Counter(); lay = collections.Counter()
    for name, (area, split, fn) in core.FAMS.items():
        if split != 'train': continue
        seen = set(); tries = 0
        while per[name] < a.cap and tries < 12 * a.cap:
            tries += 1; it = core.check(fn(rng))
            if it['q'] in seen: continue
            seen.add(it['q']); x = rng.random()
            l = 'cot' if x < .30 else 'native' if x < .45 else 'qa' if x < .60 else 'mcall' if x < .75 else 'mc4' if x < .83 else 'mc5' if x < .90 else 'mc10'
            t = core.render(it, l, rng)
            if t is None:
                for l in ('cot', 'mcall', 'qa'):
                    t = core.render(it, l, rng)
                    if t: break
            bodies.append(t); per[name] += 1; lay[l] += 1
    rng.shuffle(bodies)
    W = []
    for k in (0, 1):
        w = D.Writer.__new__(D.Writer); w.d, w.decon, w.part_tokens = 'drill22', decon, 200_000_000
        w.dir = f'{D.OUT}/w{k}/drill22'; os.makedirs(w.dir, exist_ok=True); os.makedirs(f'{D.OUT}/_samples', exist_ok=True)
        for f in glob.glob(f'{w.dir}/part_*.u16'): os.remove(f)
        w.buf, w.n_buf, w.part = [], 0, 0; w.st = dict(docs_in=0, contaminated=0, docs=0, tokens=0); w.rng = random.Random(22 + k); w.sample, w.keep, w.pending = 300, [], []
        W.append(w)
    i = 0
    while i < len(bodies):
        k = rng.randint(3, 6); doc = '\n\n'.join(bodies[i:i + k]); i += k
        W[hashlib.md5(doc.encode()).digest()[0] & 1].add(doc)
    st = {}
    for k, w in enumerate(W):
        w._flush(); w._part(); st[f'w{k}'] = dict(w.st)
    with open(f'{D.OUT}/_samples/drill22.jsonl', 'w') as f:
        for w in W:
            for t in w.keep: f.write(json.dumps({'text': t}, ensure_ascii=False) + '\n')
    st.update(bodies=len(bodies), families=dict(per), layouts=dict(lay), cap=a.cap, seed=a.seed)
    json.dump(st, open(f'{D.OUT}/_stats22.json', 'w'), indent=1); print('DRILL22', json.dumps({k: v for k, v in st.items() if k != 'families'}), flush=True)
    print('questions per family:', dict(per), flush=True)


if __name__ == '__main__':
    main()
