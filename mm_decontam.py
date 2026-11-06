#!/usr/bin/env python3
"""Find media rows that overlap evaluation sets. Writes a drop list the trainer applies; source shards are untouched.

Images: 64-bit difference hash, exact match against evaluation images (resized copies match; heavy edits do not).
Text: word 13-grams of questions, answers and document segments against the evaluation index.
"""
import argparse, glob, io, json, multiprocessing as mp, os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np, pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_reels_v12 import ngrams

EVAL_IMAGES = ['/opt/omni-tide-20261102/data/eval_chartqa/**/*.parquet', '/opt/omni-tide-20261102/data/eval_mmmu/**/*.parquet',
               '/opt/omni-tide-20261102/data/kf_evals/AI4Math__MathVista/**/*.parquet', '/opt/omni-tide-20261102/data/kf_evals/MMMU__MMMU_Pro/**/*.parquet']


def dhash(payload):
    a = np.asarray(Image.open(io.BytesIO(payload)).convert('L').resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    return int(np.packbits((a[:, 1:] > a[:, :-1]).ravel()).view(np.uint64)[0])


def payloads(value):
    if isinstance(value, dict) and isinstance(value.get('bytes'), bytes):
        yield value['bytes']
    elif isinstance(value, bytes) and len(value) > 500:
        yield value
    elif isinstance(value, list):
        for v in value:
            yield from payloads(v)


def eval_hashes(path):
    out = []
    pf = pq.ParquetFile(path)
    cols = [f.name for f in pf.schema_arrow if 'image' in f.name.lower() or 'decoded' in f.name.lower()]
    if not cols:
        return out
    for b in pf.iter_batches(batch_size=16, columns=cols, use_threads=False):
        for r in b.to_pylist():
            for v in r.values():
                for p in payloads(v):
                    try:
                        out.append(dhash(p))
                    except Exception:
                        pass
    return out


class G:
    table = images = None


def init(table, images):
    G.table = np.load(table, mmap_mode='r'); G.images = set(np.load(images).tolist())


def text_hit(text):
    g = ngrams(text)
    if not len(g):
        return False
    at = np.searchsorted(G.table, g); at[at == len(G.table)] = 0
    return bool((G.table[at] == g).any())


def scan(path):
    pf = pq.ParquetFile(path)
    cols = [c for c in ('sample_id', 'images', 'turns', 'segments') if c in pf.schema_arrow.names]
    hits, n = [], 0
    for b in pf.iter_batches(batch_size=16, columns=cols, use_threads=False):
        for r in b.to_pylist():
            n += 1
            why = None
            for im in r.get('images') or []:
                try:
                    if dhash(im) in G.images:
                        why = 'image'; break
                except Exception:
                    pass
            if why is None:
                text = ' '.join((t.get('user') or '') + ' ' + (t.get('assistant') or '') for t in r.get('turns') or []) + ' ' + (r.get('segments') or '')
                if text_hit(text):
                    why = 'text'
            if why:
                hits.append((r.get('sample_id'), why))
    return n, hits


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--roots', required=True); ap.add_argument('--table', required=True); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    files = [p for pat in EVAL_IMAGES for p in glob.glob(pat, recursive=True)]
    with mp.Pool(a.workers) as pool:
        hashes = np.unique(np.asarray([h for v in pool.map(eval_hashes, files) for h in v], dtype=np.uint64))
    # flat images (blank or single-colour) hash to a few common values and would match everything
    hashes = hashes[(hashes != 0) & (hashes != np.uint64(2**64 - 1))]
    np.save(a.out + '.hashes.npy', hashes); print('EVAL_IMAGES', len(hashes), flush=True)
    shards = [f for r in a.roots.split(',') for f in sorted(glob.glob(r + '/shards/*.parquet')) if '.part' not in f]
    total, drops, why = 0, [], {}
    with mp.Pool(a.workers, initializer=init, initargs=(a.table, a.out + '.hashes.npy')) as pool:
        for i, (n, hits) in enumerate(pool.imap_unordered(scan, shards)):
            total += n
            for s, w in hits:
                drops.append(s); why[w] = why.get(w, 0) + 1
            if i % 100 == 0:
                print('SCAN', i, len(shards), total, why, flush=True)
    json.dump(sorted({d for d in drops if d}), open(a.out, 'w'))
    print('DECONTAM_DONE', total, why, flush=True)


if __name__ == '__main__':
    main()
