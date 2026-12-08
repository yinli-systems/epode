#!/usr/bin/env python3
"""Fetch the v19 raw sources (knowledge, verified reasoning, Chinese, code execution) to /opt/data19/raw.

Public repositories only, read anonymously; one file at a time per worker (2 workers), exponential backoff on HTTP 429 /
5xx so the Hub's anonymous rate limit is never hit twice in a row. A finished file is never fetched again. Direct URLs
(PAQ) are streamed with resume. Every file's size is logged; nothing is extracted or parsed here.
usage: fetch19.py [--out /opt/data19/raw] [--only name,name]
"""
import argparse, json, os, sys, time, urllib.request, concurrent.futures as cf

HF = {  # name: (repo, [path prefixes or exact files])
    'wiki_en': ('wikimedia/wikipedia', ['20231101.en/']),
    'wiki_simple': ('wikimedia/wikipedia', ['20231101.simple/']),
    'wiki_zh': ('wikimedia/wikipedia', ['20231101.zh/']),
    'wiki_zh_filtered': ('pleisto/wikipedia-cn-20230720-filtered', ['wikipedia-cn-20230720-filtered.json']),
    'openscience10': ('nvidia/OpenScience', ['OS-Q2.5-72B-10.jsonl']),
    'textbook_reasoning': ('MegaScience/TextbookReasoning', ['data/']),
    'open_text_books': ('izumi-lab/open-text-books', ['data/']),
    'med_textbooks': ('MedRAG/textbooks', ['chunk/']),
    'numina15': ('AI-MO/NuminaMath-1.5', ['data/']),
    'metamath': ('meta-math/MetaMathQA', ['MetaMathQA-395K.json']),
    'aops': ('DeepStudentLlama/AoPS-Instruct', ['']),
    'gsm8k': ('openai/gsm8k', ['main/train', 'socratic/train']),
    'kodcode': ('KodCode/KodCode-V1', ['data/']),
    'pyx': ('semcoder/PyX', ['pyx.jsonl']),
}
URLS = {'paq': ['https://dl.fbaipublicfiles.com/paq/v1/PAQ.tar.gz', 'https://dl.fbaipublicfiles.com/paq/v1/PAQ.metadata.jsonl.gz']}
UA = {'User-Agent': 'python-urllib'}


def get_json(url):
    for k in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception as e:
            time.sleep(min(300, 10 * 2 ** k))
    raise SystemExit(f'cannot list {url}')


def stream(url, dst):
    """Resumable download with backoff; returns the final size."""
    tmp = dst + '.part'
    for k in range(12):
        try:
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            req = urllib.request.Request(url, headers=dict(UA, Range=f'bytes={have}-') if have else UA)
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'ab' if have and r.status == 206 else 'wb') as f:
                while True:
                    b = r.read(1 << 22)
                    if not b: break
                    f.write(b)
            os.replace(tmp, dst); return os.path.getsize(dst)
        except Exception as e:
            print(f'RETRY {k} {os.path.basename(dst)}: {str(e)[:80]}', flush=True); time.sleep(min(600, 15 * 2 ** k))
    raise RuntimeError(f'failed {url}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/opt/data19/raw'); ap.add_argument('--only', default='')
    a = ap.parse_args(); only = set(a.only.split(',')) if a.only else None
    jobs = []
    for name, (repo, pats) in HF.items():
        if only and name not in only: continue
        tree = get_json(f'https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true&expand=false'); time.sleep(2)
        for x in tree:
            p = x.get('path', '')
            if x.get('type') == 'file' and any(p.startswith(q) for q in pats) and p.rsplit('.', 1)[-1] in ('parquet', 'json', 'jsonl'):
                jobs.append((f'https://huggingface.co/datasets/{repo}/resolve/main/{p}', f'{a.out}/{name}/{p}', x.get('size', 0)))
    for name, urls in URLS.items():
        if only and name not in only: continue
        jobs += [(u, f'{a.out}/{name}/{os.path.basename(u)}', 0) for u in urls]
    todo = [(u, d, s) for u, d, s in jobs if not (os.path.exists(d) and (s == 0 or os.path.getsize(d) == s))]
    print(f'FETCH19 files {len(jobs)} to fetch {len(todo)} bytes {sum(s for _, _, s in todo) / 1e9:.1f} GB (+ direct URLs)', flush=True)
    for _, d, _ in todo: os.makedirs(os.path.dirname(d), exist_ok=True)
    t0 = time.time(); done = 0
    with cf.ThreadPoolExecutor(2) as ex:
        for (u, d, s), n in zip(todo, ex.map(lambda j: stream(j[0], j[1]), todo)):
            done += 1; print(f'GOT {done}/{len(todo)} {d.split("/raw/")[-1]} {n / 1e6:.0f} MB  {(time.time() - t0) / 60:.0f} min', flush=True)
    print('FETCH19_DONE', flush=True)


if __name__ == '__main__':
    main()
