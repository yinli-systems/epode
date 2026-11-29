#!/usr/bin/env python3
"""Streaming Normalizer for /workspace Existing Raw Parquet Corpora -> Flagship 1T norm_ws/.

Zero-egress, zero-root-disk (`/` untouched):
  - Stages compressed `.jsonl.zst` shards in `/dev/shm/flagship_1t_stage` and atomically moves
    finished shards to `/workspace/flagship_1t_20261129/norm_ws/<group>/<source>/part-XXXXX.jsonl.zst`.
  - Strictly NoneType-safe (`text = row.get(...) or ''`), strips literal control strings, and
    emits `lang = "code:<lang>"` on code sources so `filter_docs.py` bracket/quote truncation
    rules are active!
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import shutil
import time
import pyarrow.parquet as pq
import zstandard as zstd

CONTROL_STRINGS = (
    '<|eot|>', '<|user|>', '<|assistant|>', '<|system|>',
    '<|reserved_0|>', '<|end|>', '<|im_start|>', '<|im_end|>',
    '<|endoftext|>', '<|think|>', '<|/think|>',
)

DATASETS = {
    'finemath': {
        'raw_dir': '/workspace/saga_foundation_100b_20261126/raw/HuggingFaceTB__finemath',
        'group': 'math',
        'lang': 'en',
        'min_chars': 200,
    },
    'libretexts': {
        'raw_dir': '/workspace/saga_foundation_100b_20261126/raw/common-pile__libretexts_filtered',
        'group': 'en_ref',
        'lang': 'en',
        'min_chars': 300,
    },
    'pressbooks': {
        'raw_dir': '/workspace/saga_foundation_100b_20261126/raw/common-pile__pressbooks_filtered',
        'group': 'en_ref',
        'lang': 'en',
        'min_chars': 300,
    },
    'stackv2_edu_ws': {
        'raw_dir': '/workspace/saga_foundation_100b_20261126/raw/common-pile__stackv2_edu_filtered',
        'group': 'code',
        'lang': 'code:mixed',
        'min_chars': 160,
    },
    'fineweb_edu_ws': {
        'raw_dir': '/workspace/saga_foundation_100b_20261126/raw/HuggingFaceFW__fineweb-edu',
        'group': 'en_web',
        'lang': 'en',
        'min_chars': 350,
    },
}


def sanitize(text: str) -> str:
    for s in CONTROL_STRINGS:
        if s in text:
            text = text.replace(s, '')
    return text


def _convert_one_parquet(task):
    ds_name, cfg, pq_path, shard_idx, out_dir = task
    out_zst = os.path.join(out_dir, f'part-{shard_idx:05d}.jsonl.zst')
    done_file = out_zst + '.ndone'
    if os.path.exists(done_file) and os.path.exists(out_zst):
        with open(done_file, 'r') as f:
            return json.load(f)

    shm_tmp = f'/dev/shm/flagship_1t_stage/normws_{ds_name}_{os.getpid()}_{shard_idx:05d}.jsonl.zst'
    os.makedirs(os.path.dirname(shm_tmp), exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    pf = pq.ParquetFile(pq_path)
    cols = set(pf.schema.names)
    text_col = 'text' if 'text' in cols else ('content' if 'content' in cols else None)
    if text_col is None:
        return {'shard': shard_idx, 'docs': 0, 'bytes': 0, 'error': f'no text col in {cols}'}

    keep_cols = [text_col]
    for extra in ('id', 'url', 'score', 'int_score', 'language', 'lang', 'repo_name', 'path'):
        if extra in cols and extra not in keep_cols:
            keep_cols.append(extra)

    cctx = zstd.ZstdCompressor(level=3)
    n_docs = 0
    n_bytes = 0
    min_chars = cfg['min_chars']

    with open(shm_tmp, 'wb') as fh:
        with cctx.stream_writer(fh) as zw:
            for batch in pf.iter_batches(batch_size=4096, columns=keep_cols):
                pydict = batch.to_pydict()
                texts = pydict[text_col]
                nrows = len(texts)
                for i in range(nrows):
                    raw_t = texts[i]
                    if not isinstance(raw_t, str):
                        continue
                    t = sanitize(raw_t).strip()
                    if len(t) < min_chars:
                        continue
                    # Quality pre-gate for FineWeb-Edu / FineMath if score present
                    sc = None
                    if 'score' in pydict and pydict['score'][i] is not None:
                        try:
                            sc = float(pydict['score'][i])
                        except Exception:
                            sc = None
                    if ds_name == 'fineweb_edu_ws' and sc is not None and sc < 3.2:
                        continue
                    if ds_name == 'finemath' and sc is not None and sc < 3.5:
                        continue

                    lang_val = cfg['lang']
                    if cfg['group'] == 'code':
                        raw_lang = (pydict.get('language', [None]*nrows)[i] or pydict.get('lang', [None]*nrows)[i] or '')
                        if isinstance(raw_lang, str) and raw_lang.strip():
                            lang_val = 'code:' + raw_lang.strip().lower()
                        else:
                            lang_val = 'code:python'

                    doc_id = pydict.get('id', [None]*nrows)[i] or f'{ds_name}:{shard_idx}:{i}'
                    meta = {}
                    if sc is not None:
                        meta['upstream_score'] = round(sc, 4)
                    if 'repo_name' in pydict and pydict['repo_name'][i]:
                        meta['repo'] = str(pydict['repo_name'][i])
                    if 'path' in pydict and pydict['path'][i]:
                        meta['path'] = str(pydict['path'][i])

                    rec = {
                        'id': str(doc_id),
                        'text': t,
                        'source': ds_name,
                        'group': cfg['group'],
                        'lang': lang_val,
                        'url': str(pydict.get('url', ['']*nrows)[i] or ''),
                        'meta': meta,
                    }
                    line_b = (json.dumps(rec, ensure_ascii=False) + '\n').encode('utf-8')
                    zw.write(line_b)
                    n_docs += 1
                    n_bytes += len(t.encode('utf-8'))

    shutil.copyfile(shm_tmp, out_zst + '.tmp')
    os.remove(shm_tmp)
    os.replace(out_zst + '.tmp', out_zst)
    stat = {'shard': shard_idx, 'docs': n_docs, 'bytes': n_bytes, 'file': os.path.basename(pq_path)}
    with open(done_file, 'w') as df:
        json.dump(stat, df)
    return stat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='libretexts,pressbooks,finemath')
    ap.add_argument('--out-root', default='/workspace/flagship_1t_20261129/norm_ws')
    ap.add_argument('--max-shards', type=int, default=0, help='0 = all parquet shards')
    ap.add_argument('--procs', type=int, default=16)
    args = ap.parse_args()

    summary = {}
    for ds_name in [x.strip() for x in args.datasets.split(',') if x.strip()]:
        cfg = DATASETS[ds_name]
        pqs = sorted(glob.glob(os.path.join(cfg['raw_dir'], '**', '*.parquet'), recursive=True))
        if args.max_shards > 0:
            pqs = pqs[:args.max_shards]
        out_dir = os.path.join(args.out_root, cfg['group'], ds_name)
        t0 = time.time()
        tasks = [(ds_name, cfg, fp, idx, out_dir) for idx, fp in enumerate(pqs)]
        if not tasks:
            summary[ds_name] = {'shards': 0, 'docs': 0, 'bytes': 0}
            continue
        with mp.Pool(min(args.procs, len(tasks))) as pool:
            stats = pool.map(_convert_one_parquet, tasks)
        tot_docs = sum(s.get('docs', 0) for s in stats)
        tot_bytes = sum(s.get('bytes', 0) for s in stats)
        man = {
            'source': ds_name,
            'group': cfg['group'],
            'shards': len(stats),
            'totals': {'docs': tot_docs, 'bytes': tot_bytes, 'est_tokens_b': round(tot_bytes / 4.0 / 1e9, 4)},
            'elapsed_sec': round(time.time() - t0, 2),
        }
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, 'MANIFEST.json'), 'w') as f:
            json.dump(man, f, indent=2)
        summary[ds_name] = man
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
