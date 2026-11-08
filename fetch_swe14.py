#!/usr/bin/env python3
"""Download task metadata (parquet / jsonl / json tables only, no environments or images) of the SWE training
candidates and of every SWE-bench test variant, anonymously from the Hugging Face Hub, then summarize each table.

usage: fetch_swe14.py --out /opt/data14/swe [--max-gb 40]
Writes OUT/raw/<repo>/... and OUT/inventory.json (files, rows, columns, a sample instance id per table).
"""
import argparse, json, os, sys, time

TRAIN = ['nebius/SWE-rebench-V2', 'nebius/SWE-rebench', 'SWE-bench/SWE-smith', 'SWE-Gym/SWE-Gym', 'R2E-Gym/R2E-Gym-V1',
         'R2E-Gym/R2E-Gym-Subset', 'nebius/SWE-bench-extra']
TEST = ['princeton-nlp/SWE-bench', 'princeton-nlp/SWE-bench_Lite', 'princeton-nlp/SWE-bench_Verified',
        'SWE-bench/SWE-bench_Multimodal', 'SWE-bench/SWE-bench_Multilingual', 'SWE-bench-Live/SWE-bench-Live',
        'SWE-bench/SWE-bench', 'SWE-bench/SWE-bench_Lite', 'SWE-bench/SWE-bench_Verified']
TABLE = ('.parquet', '.jsonl', '.jsonl.gz', '.json')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--max-gb', type=float, default=40)
    a = ap.parse_args()
    os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '0')
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=False)
    inv, budget = {}, a.max_gb * 2**30
    for repo in TRAIN + TEST:
        kind = 'train' if repo in TRAIN else 'test'
        try:
            info = api.dataset_info(repo, files_metadata=True, token=False)
        except Exception as e:
            print('MISSING', repo, type(e).__name__, str(e)[:120], flush=True); inv[repo] = dict(kind=kind, error=str(e)[:200]); continue
        files = [(s.rfilename, s.size or 0) for s in info.siblings if s.rfilename.endswith(TABLE) and 'dataset_infos' not in s.rfilename]
        total = sum(sz for _, sz in files)
        print('REPO', repo, kind, len(files), 'files', round(total / 2**30, 2), 'GB', flush=True)
        if total > budget:
            print('SKIP_TOO_BIG', repo, flush=True); inv[repo] = dict(kind=kind, skipped_gb=round(total / 2**30, 2)); continue
        got = []
        for fn, sz in files:
            for attempt in range(4):
                try:
                    p = hf_hub_download(repo, fn, repo_type='dataset', token=False, local_dir=f'{a.out}/raw/{repo.replace("/", "__")}')
                    got.append(p); break
                except Exception as e:
                    print('RETRY', repo, fn, type(e).__name__, flush=True); time.sleep(5 * (attempt + 1))
        budget -= total
        inv[repo] = dict(kind=kind, files=[os.path.relpath(p, a.out) for p in got], gb=round(total / 2**30, 3))
        json.dump(inv, open(f'{a.out}/inventory.json', 'w'), indent=1)
    # summarize tables
    import pandas as pd
    for repo, d in inv.items():
        tabs = []
        for rel in d.get('files', []):
            p = f'{a.out}/{rel}'
            try:
                df = pd.read_parquet(p) if p.endswith('.parquet') else pd.read_json(p, lines=p.endswith(('.jsonl', '.jsonl.gz')))
            except Exception as e:
                tabs.append(dict(file=rel, error=str(e)[:120])); continue
            tabs.append(dict(file=rel, rows=len(df), columns=list(df.columns)[:40],
                             sample_id=str(df.iloc[0].get('instance_id', '')) if len(df) else ''))
        d['tables'] = tabs
        print('TABLES', repo, sum(t.get('rows', 0) for t in tabs), 'rows', flush=True)
    json.dump(inv, open(f'{a.out}/inventory.json', 'w'), indent=1)
    print('FETCH_DONE', flush=True)


if __name__ == '__main__':
    main()
