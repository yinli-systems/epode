#!/usr/bin/env python3
"""Wikipedia WIT -> interleaved documents: article lead, image, then section text and caption, in reading order.

Streams one Parquet at a time, because the source is 308 GB across all languages and only English is kept.
Pages sharing a file are merged, so a document can hold several images in section order.
Rows without a human reference caption or with too little article text are dropped.
"""
import argparse, json, os, re, sys, collections
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
import pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO, REV = 'wikimedia/wit_base', 'ff6d4fb32f'
SCHEMA = pa.schema([('category', pa.string()), ('task', pa.string()), ('lang', pa.string()), ('audio', pa.list_(pa.binary())), ('duration', pa.float64()),
                    ('images', pa.list_(pa.binary())), ('video', pa.bool_()), ('dense', pa.bool_()),
                    ('turns', pa.list_(pa.struct([('user', pa.string()), ('assistant', pa.string())]))), ('sample_id', pa.string()), ('subset', pa.string()),
                    ('license', pa.string()), ('segments', pa.string())])


def clean(text):
    return re.sub(r'\s+', ' ', text or '').strip()


def convert(name, out):
    target = f"{out}/shards/interleaved-{os.path.basename(name)}"
    if os.path.exists(target):
        return 0
    path = hf_hub_download(REPO, name, repo_type='dataset', revision=REV, local_dir=f'{out}/.dl')
    pages = collections.defaultdict(list)
    for b in pq.ParquetFile(path).iter_batches(batch_size=64, columns=['image', 'wit_features'], use_threads=False):
        for r in b.to_pylist():
            f = r['wit_features']
            for i, lang in enumerate(f.get('language') or []):
                if lang != 'en':
                    continue
                g = lambda k: (f.get(k) or [None] * (i + 1))[i]
                ref, section, lead = clean(g('caption_reference_description')), clean(g('context_section_description')), clean(g('context_page_description'))
                if r['image'] and r['image'].get('bytes') and len(ref) >= 15 and len(lead) + len(section) >= 200:
                    pages[g('page_url')].append(dict(image=r['image']['bytes'], ref=ref, section=section, lead=lead, title=clean(g('page_title')), head=clean(g('section_title')), main=bool(g('is_main_image'))))
                break
    os.remove(path)
    rows = []
    for url, items in pages.items():
        items.sort(key=lambda x: not x['main'])
        items = items[:4]
        segments = [f"{items[0]['title']}\n\n{items[0]['lead']}\n\n"]
        images, seen = [], set()
        for k, x in enumerate(items):
            images.append(x['image']); segments.append({'image': k})
            body = x['section'] if x['section'] and x['section'] != x['lead'] and x['section'] not in seen else ''
            seen.add(x['section'])
            segments.append('\n' + x['ref'] + '\n\n' + ((x['head'] + '\n' if x['head'] else '') + body + '\n\n' if body else ''))
        rows.append(dict(category='interleaved', task='document', lang='en', audio=[], duration=0., images=images, video=False, dense=False, turns=[],
                         sample_id=url, subset='wit_base', license='CC-BY-SA-4.0 text; image rights per Wikimedia Commons', segments=json.dumps(segments, ensure_ascii=False)))
    if rows:
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), target + '.part', compression='zstd', compression_level=3, row_group_size=32)
        os.replace(target + '.part', target)
    return len(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--files', type=int, default=330); ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    os.makedirs(f'{a.out}/shards', exist_ok=True)
    names = sorted(s.rfilename for s in HfApi().dataset_info(REPO, revision=REV).siblings if s.rfilename.endswith('.parquet'))[:a.files]
    total = 0
    with ThreadPoolExecutor(a.workers) as pool:
        for i, n in enumerate(pool.map(lambda x: convert(x, a.out), names)):
            total += n
            print('WIT', i + 1, len(names), total, flush=True)
    json.dump(dict(source=REPO, revision=REV, files=len(names), docs=total, training_approved=False), open(f'{a.out}/COMPLETE.json', 'w'))
    print('WIT_DONE', total, flush=True)


if __name__ == '__main__':
    main()
