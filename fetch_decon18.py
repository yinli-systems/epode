#!/usr/bin/env python3
"""Test sets of the frontier benchmarks added on 2026-11-10, fetched to the pod and turned into decontamination text:
one line per problem (every text field of the item joined), so 13-token windows exist for each item.

  bbeh            BBEH/bbeh                               BIG-Bench Extra Hard, 23 tasks
  simpleqa        basicv8vc/SimpleQA + google/simpleqa-verified
  aime_2025/2026, hmmt_feb_2025/2026, hmmt_nov_2025       MathArena/*
  scicode         SciCode1/SciCode                        main problems and every sub-step
  livecodebench6  livecodebench/code_generation_lite      all release files (title + statement + starter code)
  gpqa            /opt/evals17/gpqa/*.csv                 already on the pod (gated on the hub); never leaves it
  mrcr, ruler     not indexed: synthetic conversations / generated haystacks
  arc_agi_2       not indexed: grids are digit sequences, 13-token windows of digits would match tables everywhere
  hle             gated (cais/hle): needs an HF token whose account accepted the terms; skipped without one
  frontiermath    not public

Raw copies go to <out>/raw/<name>.jsonl (test items: they stay on the pod, never in git), the lines to <out>/<name>.txt.
usage: fetch_decon18.py --out /opt/evals17/decon18
"""
import argparse, csv, glob, json, os, sys
from hf17load import ld

SKIP = ('image', 'canary', 'url', 'metadata', 'private_test', 'public_test', 'id', 'idx', 'date', 'hash')


def strings(x, out, depth=0):
    if isinstance(x, str):
        if 0 < len(x) < 30000:
            out.append(x)
    elif isinstance(x, dict) and depth < 4:
        for k, v in x.items():
            if not any(s in str(k).lower() for s in SKIP):
                strings(v, out, depth + 1)
    elif isinstance(x, (list, tuple)) and depth < 4:
        for v in x:
            strings(v, out, depth + 1)
    elif isinstance(x, (int, float)) and not isinstance(x, bool) and depth > 0:
        out.append(str(x))


def line(row):
    out = []; strings(row, out)
    return ' '.join(' '.join(out).split())[:60000]


def save(a, name, rows):
    rows = list(rows)
    with open(f'{a.out}/raw/{name}.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + '\n')
    lines = [l for l in (line(r) for r in rows) if len(l) >= 20]
    with open(f'{a.out}/{name}.txt', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'DECON18 {name}: {len(rows)} items, {len(lines)} lines, {sum(len(l) for l in lines) / 1e6:.2f} MB, fields {sorted(rows[0].keys())[:14] if rows else []}', flush=True)


def hf(repo, config=None, split=None):
    for sp in ([split] if split else ['test', 'train', 'validation']):
        try:
            return [dict(r) for r in ld(repo, config, sp)]
        except Exception as e:
            err = f'{type(e).__name__}: {str(e)[:120]}'
    print('SKIP', repo, config, err, flush=True)
    return []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    os.makedirs(a.out + '/raw', exist_ok=True)
    for name, repo in (('bbeh', 'BBEH/bbeh'), ('simpleqa', 'basicv8vc/SimpleQA'), ('simpleqa_verified', 'google/simpleqa-verified'),
                       ('aime_2025', 'MathArena/aime_2025'), ('aime_2026', 'MathArena/aime_2026'), ('hmmt_feb_2025', 'MathArena/hmmt_feb_2025'),
                       ('hmmt_feb_2026', 'MathArena/hmmt_feb_2026'), ('hmmt_nov_2025', 'MathArena/hmmt_nov_2025')):
        rows = hf(repo)
        if rows:
            save(a, name, rows)
    rows = hf('SciCode1/SciCode', None, 'test') + hf('SciCode1/SciCode', None, 'validation')
    if rows:
        subs = [dict(parent=r.get('problem_name', ''), **s) for r in rows for s in (r.get('sub_steps') or []) if isinstance(s, dict)]
        save(a, 'scicode', rows + subs)
    try:                                                    # LiveCodeBench: the release files are plain jsonl on the hub
        from huggingface_hub import HfApi, hf_hub_download
        files = sorted(f.rfilename for f in HfApi().dataset_info('livecodebench/code_generation_lite').siblings if f.rfilename.endswith('.jsonl'))
        rows = []
        for fn in files:
            for l in open(hf_hub_download('livecodebench/code_generation_lite', fn, repo_type='dataset')):
                r = json.loads(l); rows.append({k: r.get(k) for k in ('question_title', 'question_content', 'starter_code', 'platform', 'question_id', 'contest_date', 'difficulty')})
        save(a, 'livecodebench6', rows); print('LCB release files', files, 'latest contest_date', max(str(r.get('contest_date')) for r in rows), flush=True)
    except Exception as e:
        print('SKIP livecodebench', type(e).__name__, str(e)[:160], flush=True)
    rows = []
    for f in sorted(glob.glob('/opt/evals17/gpqa/*.csv')):
        csv.field_size_limit(10 ** 9)
        for r in csv.DictReader(open(f, newline='')):
            rows.append({k: r.get(k, '') for k in ('Question', 'Correct Answer', 'Incorrect Answer 1', 'Incorrect Answer 2', 'Incorrect Answer 3', 'Explanation')})
    if rows:
        save(a, 'gpqa', rows)
    try:
        rows = [dict(r) for r in ld('cais/hle', None, 'test')]
        save(a, 'hle', rows)
    except Exception as e:
        print('SKIP hle (gated: needs an HF token with accepted terms):', type(e).__name__, str(e)[:100].replace('\n', ' '), flush=True)
    print('DECON18_DONE', flush=True)


if __name__ == '__main__':
    main()
