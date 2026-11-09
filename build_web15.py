#!/usr/bin/env python3
"""General web text for the 1B mid-training (and the 3B mix): DCLM-baseline shards -> uint16 reels, domain dclm_base.

Why: the 1B's knowledge text is filtered for "educational value" (FineWeb-Edu, DCLM-edu, scholarly PDF), which lifts
MMLU/ARC but is known to lower HellaSwag, whose contexts are everyday descriptions (ActivityNet captions, WikiHow).
DCLM-baseline is quality-filtered by a different classifier (OpenHermes/ELI5 vs RefinedWeb) and keeps everyday text.

Per shard: keep documents at or above the shard's median DCLM fasttext score (the top half of an already top-10% set),
500..60000 characters, English score >= 0.65, then the build_text14 crawl rules (adult, spam, repeated lines, list-like),
13-gram eval decontamination and exact dedup within the shard. Shards are split between pods by index (--part i/n) so
the two DiLoCo workers read disjoint text. Every rejection is counted by reason.
usage: build_web15.py --raw DIR --out /opt/data14/reels15 --table T --tokenizer J --part 0/2 --shards 14 [--workers 14]
"""
import argparse, glob, json, os, shutil, time
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq
import build_reels_v12 as B
from build_text14 import bad_crawl

DOM = 'dclm_base'


def run(job):
    path, out, spool = job
    target = f'{out}/{DOM}/{os.path.basename(os.path.dirname(path))}_{os.path.basename(path).split(".")[0]}.u16'
    if os.path.exists(target):
        return 0
    stats = dict(tokens=0, bytes=0, docs=0, rows=0, below_median=0, length=0, lang=0, empty=0, eval_13gram=0,
                 duplicate_local=0, duplicate_global=0, adult=0, spam=0, repeated_lines=0, list_like=0)
    local = f'{spool}/{os.getpid()}_{os.path.basename(path)}'
    shutil.copyfile(path, local)                 # /workspace is slow at small reads: whole-file copy first
    t0 = time.time()
    try:
        t = pq.read_table(local, columns=['text', 'language_score', 'fasttext_score'])
        texts = t.column('text').to_pylist()
        fs = np.asarray([float(x) for x in t.column('fasttext_score').to_pylist()])
        ls = np.asarray([float(x) for x in t.column('language_score').to_pylist()])
        cut = float(np.median(fs))
        seen, keep, hashes = set(), [], []
        with open(target + '.tmp', 'wb') as stream:
            for text, f, l in zip(texts, fs, ls):
                stats['rows'] += 1
                if f < cut:
                    stats['below_median'] += 1; continue
                if not text or not (500 <= len(text) <= 60000):
                    stats['length'] += 1; continue
                if l < 0.65:
                    stats['lang'] += 1; continue
                if bad_crawl(text, stats):
                    continue
                if B.accept(text, stats, seen):
                    keep.append(text.strip())
                if len(keep) >= 256:
                    B.flush(keep, stream, hashes, stats)
            B.flush(keep, stream, hashes, stats)
        stats['median_score'] = round(cut, 4)
    finally:
        os.remove(local)
    os.replace(target + '.tmp', target)
    print('DONE', os.path.basename(target), json.dumps(stats), round(time.time() - t0), flush=True)
    return stats['tokens']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k in ('raw', 'out', 'table', 'tokenizer', 'part'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--shards', type=int, default=14); ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--spool', default='/opt/data14/spool')
    a = ap.parse_args()
    i, n = map(int, a.part.split('/'))
    files = sorted(glob.glob(f'{a.raw}/**/shard_*_processed.parquet', recursive=True))
    files = [f for f in files if '.cache' not in f]
    # split by a hash of the shard's path, not its list position: the download is still adding files, and the two pods
    # list them at different times
    import hashlib
    own = lambda f: int(hashlib.md5(os.path.relpath(f, a.raw).encode()).hexdigest(), 16) % n == i
    mine = [f for f in files if own(f)][:a.shards]
    os.makedirs(f'{a.out}/{DOM}', exist_ok=True); os.makedirs(a.spool, exist_ok=True)
    print('JOBS', len(mine), 'of', len(files), flush=True)
    with Pool(a.workers, initializer=B.setup, initargs=(a.tokenizer, a.table, '', a.spool)) as pool:
        total = sum(pool.imap_unordered(run, [(f, a.out, a.spool) for f in mine]))
    print('WEB15_DONE tokens', total, flush=True)
