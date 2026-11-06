#!/usr/bin/env python3
"""Download the planned FineVision subsets at a pinned revision. Subset choice and purpose live in finevision_plan.json."""
import json, os, sys
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download
REPO, REV = 'HuggingFaceM4/FineVision', '3c380a731a'
root = sys.argv[1]
plan = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'finevision_plan.json')))
wanted = {s for v in plan.values() for s in v}
info = HfApi().dataset_info(REPO, revision=REV, files_metadata=True)
files = [s.rfilename for s in info.siblings if s.rfilename.endswith('.parquet') and s.rfilename.split('/')[0] in wanted]
missing = wanted - {f.split('/')[0] for f in files}
print('FILES', len(files), 'MISSING', sorted(missing), flush=True)
with ThreadPoolExecutor(8) as pool:
    for i, _ in enumerate(pool.map(lambda f: hf_hub_download(REPO, f, repo_type='dataset', revision=info.sha, local_dir=root), files)):
        if i % 100 == 0:
            print('GOT', i, flush=True)
json.dump(dict(repo=REPO, revision=info.sha, files=files), open(f'{root}/MANIFEST.json', 'w'))
print('DONE', flush=True)
