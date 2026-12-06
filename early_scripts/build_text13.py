#!/usr/bin/env python3
"""Turn downloaded parquet into uint16 reels for v13. Per document: source quality threshold, 13-gram eval decontamination, exact dedup.

usage: build_text13.py --raw /opt/data13/raw --out /opt/data13/reels --table T --tokenizer J --workers 24 [--only a,b] [--limit-files N]
"""
import argparse, glob, json, os, time
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq
import build_reels_v12 as B


def rollout(r):
    x = r.get('rollout_results') or []
    x = x[0] if x else {}
    return x.get('text') if x.get('finish_reason') == 'stop' else None


def plain(r):
    return r.get('text')


def edu_score(r):
    m = r.get('metadata')
    for src in (r, m if isinstance(m, dict) else {}):
        for k in ('edu_score', 'score', 'fineweb_edu_score', 'int_score'):
            if src.get(k) is not None:
                return float(src[k])
        if src.get('fw_edu_scores'):
            return sum(src['fw_edu_scores']) / len(src['fw_edu_scores'])
    return None


# domain: (glob under raw, text getter, min source score, min characters)
SPEC = dict(wiki13=('finewiki/data/enwiki/*.parquet', plain, None, 600),
            faq13=('finephrase/faq/**/*.parquet', rollout, 3.0, 600),
            tutorial13=('finephrase/tutorial/**/*.parquet', rollout, 3.0, 800),
            mathsyn13=('finephrase/math/**/*.parquet', rollout, 3.0, 400),
            table13=('finephrase/table/**/*.parquet', rollout, 3.2, 500),
            dclm13=('dclm-edu/data/**/*.parquet', plain, 2.75, 500),
            pdf13=('finepdfs-edu/data/eng_Latn/**/*.parquet', plain, 2.1, 1000),
            fwedu13=('smollm-corpus/fineweb-edu-dedup/*.parquet', plain, 3.5, 500),
            cosmo13=('smollm-corpus/cosmopedia-v2/*.parquet', plain, None, 500),
            finemath13=('finemath/finemath-4plus/*.parquet', plain, None, 300),
            infimath13=('finemath/infiwebmath-4plus/*.parquet', plain, None, 300),
            megamath13=('LLM360__x/none', plain, None, 300))
SPEC['megamath13'] = ('MegaMath/megamath-web-pro/*.parquet', plain, None, 300)


def run(job):
    domain, path, out = job
    _, getter, min_score, min_chars = SPEC[domain]
    target = f'{out}/{domain}/{os.path.basename(os.path.dirname(path))}_{os.path.basename(path)[:-8]}.u16'
    if os.path.exists(target):
        return domain, 0, 0
    stats = dict(tokens=0, bytes=0, docs=0, empty=0, eval_13gram=0, duplicate_local=0, duplicate_global=0, score=0, short=0)
    seen, texts, hashes, t0 = set(), [], [], time.time()
    with open(target + '.tmp', 'wb') as stream:
        f = pq.ParquetFile(path)
        have = f.schema_arrow.names
        cols = [c for c in ('text', 'rollout_results', 'score', 'int_score', 'metadata', 'edu_score', 'fineweb_edu_score', 'fw_edu_scores') if c in have]
        for batch in f.iter_batches(batch_size=512, columns=cols):
            for r in batch.to_pylist():
                if min_score is not None:
                    s = edu_score(r)
                    if s is None:
                        raise ValueError(f'{domain}: no score field in {have}')
                    if s < min_score:
                        stats['score'] += 1
                        continue
                text = getter(r)
                if not text or len(text) < min_chars:
                    stats['short'] += 1
                    continue
                if B.accept(text, stats, seen):
                    texts.append(text)
                if len(texts) >= 256:
                    B.flush(texts, stream, hashes, stats)
        B.flush(texts, stream, hashes, stats)
    os.replace(target + '.tmp', target)
    print('DONE', domain, os.path.basename(path), json.dumps(stats), round(time.time() - t0), flush=True)
    return domain, stats['tokens'], stats['docs']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k in ('raw', 'out', 'table', 'tokenizer'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--workers', type=int, default=24); ap.add_argument('--only', default=''); ap.add_argument('--limit-files', type=int, default=0)
    a = ap.parse_args()
    jobs = []
    for d, spec in SPEC.items():
        if a.only and d not in a.only.split(','):
            continue
        fs = sorted(glob.glob(f'{a.raw}/{spec[0]}', recursive=True))
        fs = fs[:a.limit_files] if a.limit_files else fs
        if fs:
            os.makedirs(f'{a.out}/{d}', exist_ok=True)
        jobs += [(d, f, a.out) for f in fs]
    print('JOBS', len(jobs), flush=True)
    total = {}
    with Pool(a.workers, initializer=B.setup, initargs=(a.tokenizer, a.table, '', '')) as pool:
        for d, tok, docs in pool.imap_unordered(run, jobs):
            total[d] = total.get(d, 0) + tok
    print('BUILD_DONE', json.dumps(total), flush=True)
