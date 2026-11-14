#!/usr/bin/env python3
"""Apply decon30's full-test-set 13-gram index (MMLU, MMLU-Pro, ARC, GSM8K, GSM-Symbolic, GSM-Plus; >= 2 shared windows
with one item) to already written reels, on token ids, and write the kept documents to a staging directory in the same
reel format (0 before every document, a trailing 0).  For sets built before decon30 (law29, life29).
Documents longer than 8,192 tokens (whole casebooks, long opinions) are checked in 2,048-token chunks: only the chunks
that hit are removed and the clean runs between them stay documents of their own (a million-character book almost always
shares two 13-grams with some test item by chance; dropping it whole lost 20% of law29's tokens).
usage: refilter30.py <domain> <out_root> <part glob for w0> <part glob for w1>"""
import os, sys, glob, json, numpy as np
sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/t18/weak')
import data19 as D
from decon30 import Decon30
def docs(p):
    a = np.fromfile(p, dtype=np.uint16); cut = np.where(a == 0)[0]
    for i in range(len(cut) - 1):
        if cut[i + 1] > cut[i] + 1: yield a[cut[i] + 1:cut[i + 1]].astype(np.uint32)
def main():
    dom, out_root, g0, g1 = sys.argv[1:5]
    dec = Decon30(commonsense=False); st = {}
    for w, g in (('w0', g0), ('w1', g1)):
        od = f'{out_root}/{w}/{dom}'; os.makedirs(od, exist_ok=True)
        for f in glob.glob(f'{od}/part_*.u16'): os.remove(f)
        c = dict(docs_in=0, test13_hits=0, docs=0, tokens=0, long_docs=0, chunks=0, chunk_hits=0); buf = []; n = 0; part = 0
        def flush():
            nonlocal buf, n, part
            if not buf: return
            arr = np.concatenate(buf + [np.zeros(1, np.uint32)]).astype(np.uint16)
            p = f'{od}/part_{part:04d}.u16'; arr.tofile(p + '.tmp'); os.replace(p + '.tmp', p); part += 1; buf, n = [], 0
        def expand(ds):
            out = []
            for x in ds:
                if len(x) <= 8192: out.append(x); continue
                c['long_docs'] += 1; ch = [x[i:i + 2048] for i in range(0, len(x), 2048)]; c['chunks'] += len(ch)
                hit = dec.test13(ch); c['chunk_hits'] += int(hit.sum()); run = []
                for y, h in zip(ch, hit):
                    if h:
                        if run: out.append(np.concatenate(run)); run = []
                    else: run.append(y)
                if run: out.append(np.concatenate(run))
            return out
        for p in sorted(glob.glob(g)):
            batch = expand(list(docs(p)))
            for i in range(0, len(batch), 4096):
                chunk = batch[i:i + 4096]; hit = dec.test13(chunk)
                for x, h in zip(chunk, hit):
                    c['docs_in'] += 1
                    if h: c['test13_hits'] += 1; continue
                    buf.append(np.concatenate([[0], x]).astype(np.uint32)); n += len(x) + 1; c['docs'] += 1; c['tokens'] += len(x)
                    if n >= 200_000_000: flush()
        flush(); st[w] = c
    json.dump(st, open(f'{out_root}/_refilter30_{dom}.json', 'w'), indent=1)
    print('REFILTER', dom, json.dumps(st), flush=True)
if __name__ == '__main__':
    main()
