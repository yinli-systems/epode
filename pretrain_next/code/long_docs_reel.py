#!/usr/bin/env python3
"""Select long documents (>= --min-tokens) from existing reel domains into a new long-context domain (CPU only).

Why: Canto's 4k context capped WildBench inputs and the reasoning budget, and changing RoPE after pretraining cost Saga
MMLU ~3 / GSM8K ~9. So the flagship trains its long context inside pretraining: RoPE base of the global layers is fixed
at step 0 (cfg rope_theta_global) and the mid / anneal phases run at 8k / 16k with a long-document domain. Real long
documents with loss on every token worked (the 2026-11-24 loop: 16k needle 20% -> 100% from 0.22B tokens), synthetic
long QA did not.

Reads ROOT/<domain>/*.u16 (documents led by EOT), writes OUT/<name>/partNNNN.u16 (EOT-led, part ends with EOT).
The inputs are only read; OUT must be a new directory.
usage: long_docs_reel.py --out OUT --name long8k_flagship --min-tokens 8192 ROOT/pg19_28 ROOT/pes2o16_v7 ...
"""
import argparse, glob, json, os
import numpy as np

EOT = 0


def docs(path):
    a = np.memmap(path, dtype=np.uint16, mode='r')
    e = np.flatnonzero(a == EOT)
    e = np.append(e, len(a))
    for s, t in zip(e[:-1], e[1:]):
        if t - s > 1:
            yield a[s + 1:t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+'); ap.add_argument('--out', required=True); ap.add_argument('--name', required=True)
    ap.add_argument('--min-tokens', type=int, default=8192); ap.add_argument('--max-tokens', type=int, default=0)
    ap.add_argument('--part-tokens', type=int, default=100_000_000)
    a = ap.parse_args()
    d = f'{a.out}/{a.name}'
    if os.path.exists(d) and os.listdir(d):
        raise SystemExit(f'{d} exists and is not empty')
    os.makedirs(d, exist_ok=True)
    part, cur, buf, rep = 0, 0, [], dict(sources={}, docs=0, tokens=0)
    def flush():
        nonlocal part, buf, cur
        if not buf: return
        np.concatenate(buf + [np.asarray([EOT], np.uint16)]).astype(np.uint16).tofile(f'{d}/.p.partial')
        os.replace(f'{d}/.p.partial', f'{d}/part{part:04d}.u16'); part += 1; buf, cur = [], 0
    for root in a.inputs:
        n = t = 0
        for f in sorted(glob.glob(f'{root}/*.u16')):
            for doc in docs(f):
                if len(doc) < a.min_tokens:
                    continue
                if a.max_tokens:
                    doc = doc[:a.max_tokens]
                buf += [np.asarray([EOT], np.uint16), np.asarray(doc)]; cur += len(doc) + 1; n += 1; t += len(doc) + 1
                if cur >= a.part_tokens:
                    flush()
        rep['sources'][os.path.basename(root.rstrip('/'))] = dict(docs=n, tokens=t); rep['docs'] += n; rep['tokens'] += t
    flush()
    json.dump(rep, open(f'{d}/_report.json', 'w'), indent=1)
    print('LONG', a.name, json.dumps(rep))


if __name__ == '__main__':
    main()
