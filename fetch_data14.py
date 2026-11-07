#!/usr/bin/env python3
"""Download the v14 additions: knowledge-format, science and top-tier math/code sources.

Every source is public and ungated; downloads never send a token. Files land under --out with the repo layout,
as .part first, so an interrupted run resumes and never leaves a half file under its final name.

usage: fetch_data14.py --out /workspace/keyframe_v12_20261106/raw14 [--plan] [--only a,b] [--workers 8]
"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi

DOLMINO = 'allenai/dolma3_dolmino_mix-100B-1125'
# name: (repo, path prefixes, why)
SOURCES = {
    'mcq_flashcards': (DOLMINO, ['data/ingredient1-reddit_to_flashcards'], 'MMLU-format A-D questions'),
    'synth_qa': (DOLMINO, ['data/ingredient1-nemotron-synth-qa'], 'Nemotron-CC diverse QA rewrites'),
    'wiki_rcqa': (DOLMINO, ['data/ingredient1-wiki_to_rcqa-part1', 'data/ingredient1-wiki_to_rcqa-part2'], 'reading comprehension from Wikipedia'),
    'flan': (DOLMINO, ['data/ingredient1-dolmino_1-flan'], 'task-format instructions'),
    'tulu_sft': (DOLMINO, ['data/ingredient1-tulu-3-sft'], 'Tulu 3 instruction data in plain text'),
    'gen_reason': (DOLMINO, ['data/ingredient1-general_reasoning_mix'], 'general reasoning traces'),
    'sci_pdf': (DOLMINO, [f'data/ingredient1-olmocr_science_pdfs-high_quality-{t}-2e1{k}' for t in
                          ('science_tech', 'health', 'history', 'education_jobs', 'finance_business', 'politics', 'crime_law',
                           'literature', 'religion', 'software', 'software_dev', 'hardware', 'industrial', 'art_design',
                           'home_hobbies', 'sports_fitness', 'transportation', 'entertainment') for k in (2, 3)], 'olmOCR science and scholarly PDFs'),
    'cc_top': (DOLMINO, [f'data/ingredient1-common_crawl-high-quality_{v}_{t}' for v in (19, 20) for t in
                         ('science_math_and_technology', 'education_and_jobs', 'health', 'history_and_geography', 'literature',
                          'politics', 'crime_and_law', 'finance_and_business', 'religion', 'software', 'software_development',
                          'electronics_and_hardware', 'industrial', 'art_and_design', 'social_life')], 'top two vigintiles of quality-ranked crawl'),
    'stem_crawl': (DOLMINO, ['data/ingredient1-stem-heavy-crawl'], 'STEM-heavy crawl'),
    'crane_math': (DOLMINO, ['data/ingredient1-cranemath'], 'rewritten math'),
    'mega_math': (DOLMINO, ['data/ingredient1-megamatt'], 'MegaMath rewrites'),
    'tiny_math': (DOLMINO, ['data/ingredient1-tinymath-mind', 'data/ingredient1-tinymath-pot'], 'short worked math'),
    'math_reason': (DOLMINO, ['data/ingredient1-omr-rewrite-fullthoughts', 'data/ingredient1-math-meta-reasoning'], 'math reasoning traces'),
    'crane_code': (DOLMINO, ['data/ingredient1-cranecode'], 'rewritten code'),
    'stack_edu_top': (DOLMINO, [f'data/ingredient1-stack_edu-fim_vigintile_{v}_{l}' for v in (19,) for l in
                                ('Python', 'Cpp', 'C', 'Java', 'JavaScript', 'TypeScript', 'Rust', 'Go', 'SQL', 'Shell', 'Markdown')], 'top vigintile of Stack-Edu'),
    'zh_edu': ('opencsg/Fineweb-Edu-Chinese-V2.1', ['4_5'], 'Chinese educational web, top score band only'),
}
MAX_GB = {'zh_edu': 40}   # cap very large sources; files are taken in repo order


def files(api, repo, prefixes):
    out = []
    for p in prefixes:
        try:
            for x in api.list_repo_tree(repo, path_in_repo=p, repo_type='dataset', recursive=True, token=False):
                if getattr(x, 'size', None) is not None and not x.path.endswith(('.md', '.gitattributes')):
                    out.append((x.path, x.size))
        except Exception as e:
            print('MISSING', repo, p, type(e).__name__, flush=True)
    return out


def get(job):
    """Plain HTTPS download to .part, then rename. hf_hub_download's lock and metadata files cost about a second per
    file on /workspace, which made 58K small files crawl at 4 MB/s; a direct stream does not."""
    import requests
    repo, path, size, out = job
    dest = os.path.join(out, repo.replace('/', '__'), path)
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = f'https://huggingface.co/datasets/{repo}/resolve/main/{path}'
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(dest + '.part', 'wb') as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
            if os.path.getsize(dest + '.part') != size:
                raise IOError(f'size {os.path.getsize(dest + ".part")} != {size}')
            os.replace(dest + '.part', dest)
            return size
        except Exception as e:
            if attempt == 4:
                print('FAILED', repo, path, type(e).__name__, str(e)[:120], flush=True)
            time.sleep(5 * (attempt + 1))
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--plan', action='store_true')
    ap.add_argument('--only', default=''); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--parts', type=int, default=1)
    a = ap.parse_args()
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    api, jobs, total = HfApi(), [], 0
    for name, (repo, prefixes, why) in SOURCES.items():
        if a.only and name not in a.only.split(','):
            continue
        fs = files(api, repo, prefixes)
        if name in MAX_GB:
            keep, acc = [], 0
            for p, s in sorted(fs):
                if acc + s > MAX_GB[name] * 1e9:
                    break
                keep.append((p, s)); acc += s
            fs = keep
        gb = sum(s for _, s in fs) / 1e9; total += gb
        print(f'PLAN {name:14s} {gb:8.2f} GB {len(fs):6d} files  {why}', flush=True)
        jobs += [(repo, p, s, a.out) for p, s in fs]
    print(f'PLAN total {total:.1f} GB in {len(jobs)} files', flush=True)
    if a.plan:
        sys.exit()
    jobs = jobs[a.part::a.parts]
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as pool:
        for i, n in enumerate(pool.map(get, jobs)):
            done += n
            if i % 200 == 0:
                print(f'GOT {i + 1}/{len(jobs)} {done / 1e9:.1f} GB {done / 1e6 / max(time.time() - t0, 1):.0f} MB/s', flush=True)
    print(f'FETCH_DONE {done / 1e9:.1f} GB new in {time.time() - t0:.0f} s', flush=True)
