#!/usr/bin/env python3
"""Decontaminate the SWE training candidates against every SWE-bench variant, then de-duplicate across sources.

Test pool: test and dev splits of SWE-bench, Lite, Verified, Multimodal, Multilingual and SWE-bench-Live (the SWE-bench
train split is a training candidate, not test). A training row is dropped if
  1. its repository (normalized owner/name, also matched by bare name) has any test instance, or
  2. at least 10% of the word 13-grams of its problem statement, or of its patch, occur in test problem statements or
     patches. 13-grams found in 3 or more test instances (imports, tracebacks, license headers) are ignored.
Then rows with an identical normalized patch are kept once (first source in SOURCES order wins).
Writes OUT/clean/<source>.parquet (common columns) and OUT/decontam_report.json.
usage: decontam_swe14.py --root /opt/data14/swe
"""
import argparse, collections, glob, hashlib, json, os, re
import pandas as pd

TEST = {'princeton-nlp__SWE-bench': ('test', 'dev'), 'princeton-nlp__SWE-bench_Lite': ('test', 'dev'),
        'princeton-nlp__SWE-bench_Verified': ('test',), 'SWE-bench__SWE-bench_Multimodal': ('test', 'dev'),
        'SWE-bench__SWE-bench_Multilingual': ('test',), 'SWE-bench-Live__SWE-bench-Live': ('',),
        'SWE-bench__SWE-bench': ('test', 'dev'), 'SWE-bench__SWE-bench_Lite': ('test', 'dev'), 'SWE-bench__SWE-bench_Verified': ('test',)}
SOURCES = [('swe_gym', 'SWE-Gym__SWE-Gym', None), ('swebench_extra', 'nebius__SWE-bench-extra', None),
           ('swe_rebench_v2', 'nebius__SWE-rebench-V2', None), ('swe_rebench', 'nebius__SWE-rebench', None),
           ('swebench_train', 'princeton-nlp__SWE-bench', 'train'), ('swe_smith', 'SWE-bench__SWE-smith', None),
           ('r2e_gym', 'R2E-Gym__R2E-Gym-V1', None)]
WORD = re.compile(r'[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]')
N = 13


def norm_repo(r):
    r = str(r or '').lower().strip().removeprefix('https://').removeprefix('github.com/').rstrip('/')
    if r.startswith('swesmith/'):                     # swesmith/owner__name.commit
        r = r.split('/', 1)[1].split('.')[0].replace('__', '/')
    return r


def bare(r):
    return r.split('/')[-1]


def grams(text):
    w = WORD.findall(str(text or ''))
    return {hashlib.blake2b(' '.join(w[i:i + N]).encode(), digest_size=8).digest() for i in range(0, max(0, len(w) - N + 1))}


def load(dirname, split=None):
    fs = sorted(glob.glob(f'{dirname}/**/*.parquet', recursive=True))
    if split is not None:
        fs = [f for f in fs if os.path.basename(f).startswith(split)]
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); a = ap.parse_args()
    raw = f'{a.root}/raw'
    test_repos, test_grams, ntest = set(), collections.Counter(), 0
    for d, splits in TEST.items():
        for sp in splits:
            df = load(f'{raw}/{d}', sp if sp else None)
            for _, r in df.iterrows():
                rr = norm_repo(r.get('repo')); test_repos.add(rr); test_repos.add(bare(rr)); ntest += 1
                for g in grams(r.get('problem_statement')) | grams(r.get('patch')):
                    test_grams[g] += 1
    print('TEST instances', ntest, 'repos', len({x for x in test_repos if '/' in x}), 'grams', len(test_grams), flush=True)
    os.makedirs(f'{a.root}/clean', exist_ok=True)
    report, seen_patch = {}, set()
    for name, d, split in SOURCES:
        df = load(f'{raw}/{d}', split)
        if df.empty:
            report[name] = dict(rows=0); continue
        repo_col = 'repo' if 'repo' in df.columns else 'repo_name'
        patch_col = 'patch' if 'patch' in df.columns else 'parsed_commit_content'
        repos = df[repo_col].map(norm_repo)
        in_test = repos.map(lambda r: r in test_repos or bare(r) in test_repos)
        keep, n_gram, n_dup = [], 0, 0
        for i, r in df.iterrows():
            if in_test.iloc[i]:
                continue
            hit = False
            for field in ('problem_statement', patch_col):
                g = grams(r.get(field))
                if g and sum(1 for x in g if 0 < test_grams.get(x, 0) < 3) >= 0.10 * len(g):
                    hit = True; break
            if hit:
                n_gram += 1; continue
            ph = hashlib.sha1(re.sub(r'\s+', ' ', str(r.get(patch_col) or '')).encode()).hexdigest()
            if ph in seen_patch:
                n_dup += 1; continue
            seen_patch.add(ph); keep.append(i)
        k = df.loc[keep]
        lic_col = next((c for c in ('license', 'license_name') if c in df.columns), None)
        out = pd.DataFrame(dict(source=name, instance_id=k.get('instance_id', k.get('commit_hash', pd.Series(dtype=str))).astype(str),
                                repo=repos.loc[keep], problem_statement=k['problem_statement'].astype(str),
                                patch=k[patch_col].astype(str), test_patch=k['test_patch'].astype(str) if 'test_patch' in k else '',
                                created_at=k['created_at'].astype(str) if 'created_at' in k else '',
                                license=k[lic_col].astype(str) if lic_col else '',
                                n_fail_to_pass=k['FAIL_TO_PASS'].map(lambda v: len(v) if hasattr(v, '__len__') and not isinstance(v, str) else len(json.loads(v)) if isinstance(v, str) and v.startswith('[') else -1) if 'FAIL_TO_PASS' in k else -1))
        out.to_parquet(f'{a.root}/clean/{name}.parquet', index=False)
        lic = collections.Counter(out['license']).most_common(8) if lic_col else []
        report[name] = dict(rows=len(df), repos=int(repos.nunique()), dropped_test_repo=int(in_test.sum()), dropped_ngram=n_gram,
                            dropped_dup=n_dup, kept=len(out), kept_repos=int(out['repo'].nunique()),
                            no_fail_to_pass=int((out['n_fail_to_pass'] == 0).sum()), top_licenses=lic)
        print('SRC', name, json.dumps(report[name]), flush=True)
    json.dump(dict(test_instances=ntest, sources=report), open(f'{a.root}/decontam_report.json', 'w'), indent=1)
    print('DECONTAM_DONE', flush=True)


if __name__ == '__main__':
    main()
