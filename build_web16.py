#!/usr/bin/env python3
"""All DCLM-baseline shards -> two disjoint domains for the 3B mix: dclm16 (general web) and cs16_web (everyday /
how-to subset), in one pass so no document lands in both.

Same quality gate as build_web15 (top half of each shard by DCLM fasttext score, 500..60000 characters, English score
>= 0.65, build_text14 crawl rules, 13-gram eval decontamination, exact dedup within the shard). wikihow.com pages are
dropped (HellaSwag's source site). A kept document goes to cs16_web if it is >= 1500 characters and the build_cs16
classifier (WikiHow vs DCLM top half, "how to" phrasing removed from its features) scores it at or above its threshold
(top 6% of the calibration sample), otherwise to dclm16. Shards already converted by build_web15 (reels15/dclm_base) are
NOT skipped (their names were ambiguous across global shards): dclm16 replaces dclm_base in the 3B mix. Shards are split between pods by md5 of their relative path (--part i/n).
With --junk M.npz (junk16.py, trained on DeepSeek junk labels) documents the junk model scores at or above its
threshold are dropped too; --suffix names the output domains (dclm16f, cs16_webf).
usage: build_web16.py --raw DIR --out DIR --done15 DIR --model M.npz --table T --tokenizer J --part 0/2 [--workers 100]
"""
import argparse, glob, hashlib, json, os, shutil, sys, time
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, '/opt/data14')
import build_reels_v12 as B
from build_text14 import bad_crawl
import build_cs16 as C

M = {}


def setup(tokenizer, table, spool, model, junk, dom):
    B.setup(tokenizer, table, '', spool)
    m = np.load(model); M.update(w=m['w'], b=float(m['b']), thr=float(m['thr']))
    if junk:
        j = np.load(junk); M.update(jw=j['w'], jb=float(j['b']), jthr=float(j['thr']))
    M['dom'] = dom


def run(job):
    path, out, spool = job
    parts = path.split('/')
    name = f'{parts[-3]}_{parts[-2]}_{parts[-1].split(".")[0]}.u16'        # global-shard_XX_of_10_local-shard_Y_of_10_shard_N
    tw, tc = f'{out}/{M["dom"][0]}/{name}', f'{out}/{M["dom"][1]}/{name}'
    if os.path.exists(tw) and os.path.exists(tc):
        return {}
    st = dict(junk=0, rows=0, below_median=0, length=0, lang=0, wikihow=0, adult=0, spam=0, repeated_lines=0, list_like=0,
              empty=0, eval_13gram=0, duplicate_local=0, duplicate_global=0, routed_cs=0)
    sw = dict(tokens=0, bytes=0, docs=0); sc = dict(tokens=0, bytes=0, docs=0)
    local = f'{spool}/{os.getpid()}_{os.path.basename(path)}'
    shutil.copyfile(path, local)
    try:
        t = pq.read_table(local, columns=['text', 'url', 'language_score', 'fasttext_score'])
        texts = t.column('text').to_pylist(); urls = t.column('url').to_pylist()
        fs = np.asarray([float(x) for x in t.column('fasttext_score').to_pylist()])
        ls = np.asarray([float(x) for x in t.column('language_score').to_pylist()])
        cut = float(np.median(fs)); seen = set(); kw, kc = [], []
        with open(tw + '.tmp', 'wb') as fw, open(tc + '.tmp', 'wb') as fc:
            for text, u, f, l in zip(texts, urls, fs, ls):
                st['rows'] += 1
                if f < cut:
                    st['below_median'] += 1; continue
                if not text or not (500 <= len(text) <= 60000):
                    st['length'] += 1; continue
                if l < 0.65:
                    st['lang'] += 1; continue
                if 'wikihow' in (u or '').lower():
                    st['wikihow'] += 1; continue
                if bad_crawl(text, st) or not B.accept(text, st, seen):
                    continue
                if 'jw' in M and C.score(text, M['jw'], M['jb']) >= M['jthr']:
                    st['junk'] += 1; continue
                if len(text) >= 1500 and C.score(text, M['w'], M['b']) >= M['thr']:
                    kc.append(text.strip()); st['routed_cs'] += 1
                else:
                    kw.append(text.strip())
                if len(kw) >= 256:
                    B.flush(kw, fw, [], sw)
                if len(kc) >= 256:
                    B.flush(kc, fc, [], sc)
            B.flush(kw, fw, [], sw); B.flush(kc, fc, [], sc)
    finally:
        os.remove(local)
    os.replace(tw + '.tmp', tw); os.replace(tc + '.tmp', tc)
    st.update(dclm16_tokens=sw['tokens'], cs16_tokens=sc['tokens'], median_score=round(cut, 4))
    return st


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k in ('raw', 'out', 'done15', 'model', 'table', 'tokenizer', 'part'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--workers', type=int, default=100); ap.add_argument('--spool', default='/opt/data16/spool')
    ap.add_argument('--junk', default=''); ap.add_argument('--suffix', default='')
    a = ap.parse_args()
    i, n = map(int, a.part.split('/'))
    files = sorted(f for f in glob.glob(f'{a.raw}/**/shard_*_processed.parquet', recursive=True) if '.cache' not in f)
    own = lambda f: int(hashlib.md5(os.path.relpath(f, a.raw).encode()).hexdigest(), 16) % n == i
    mine = [f for f in files if own(f)]
    doms = ('dclm16' + a.suffix, 'cs16_web' + a.suffix)
    for d in doms:
        os.makedirs(f'{a.out}/{d}', exist_ok=True)
    os.makedirs(a.spool, exist_ok=True)
    print('JOBS', len(mine), 'of', len(files), flush=True)
    tot, t0 = {}, time.time()
    with Pool(a.workers, initializer=setup, initargs=(a.tokenizer, a.table, a.spool, a.model, a.junk, doms)) as pool:
        for k, st in enumerate(pool.imap_unordered(run, [(f, a.out, a.spool) for f in mine]), 1):
            for x, v in st.items():
                if x != 'median_score':
                    tot[x] = tot.get(x, 0) + v
            if k % 10 == 0 or k == len(mine):
                print('PROGRESS', k, len(mine), round(time.time() - t0), json.dumps(tot), flush=True)
    json.dump(tot, open(f'{a.out}/{doms[0]}/report_part{i}.json', 'w'), indent=1)
    print('WEB16_DONE', json.dumps(tot), flush=True)
