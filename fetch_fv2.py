#!/usr/bin/env python3
"""Second FineVision batch, one subset at a time: download, rate-filter, delete raw. Stops if the disk falls under the reserve."""
import json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
from huggingface_hub import HfApi, hf_hub_download
R = '/opt/keyframe-v12-20261106'
REPO, REV = 'HuggingFaceM4/FineVision', '3c380a731a'
RESERVE = 170e9
plan = json.load(open(f'{R}/finevision_plan2.json'))
info = HfApi().dataset_info(REPO, revision=REV, files_metadata=True)
order = [s for v in plan.values() for s in v]
order.sort(key=lambda n: sum(x.size or 0 for x in info.siblings if x.rfilename.startswith(n + '/')))
env = dict(os.environ, KF_DELETE_LOCAL_RAW='1', KF_FV_PLAN=f'{R}/finevision_plan2.json', OMP_NUM_THREADS='1')
for subset in order:
    files = [s for s in info.siblings if s.rfilename.startswith(subset + '/') and s.rfilename.endswith('.parquet')]
    need = sum(s.size or 0 for s in files)
    free = shutil.disk_usage('/opt').free
    print('SUBSET', subset, len(files), round(need / 1e9, 1), 'GB free', round(free / 1e9), flush=True)
    if not files:
        continue
    if free - min(need, 100e9) < RESERVE:
        print('SKIP_DISK', subset, flush=True)
        continue
    for s in range(0, len(files), 100):      # bounded batches keep the peak near 50 GB
        part = files[s:s + 100]
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda f: hf_hub_download(REPO, f.rfilename, repo_type='dataset', revision=info.sha, local_dir=f'{R}/raw/fv2'), part))
        subprocess.run([sys.executable, 'convert_mm_v12.py', 'finevision', '--out', 'mm/finevision_hq2', '--workers', '16', '--input', f'{R}/raw/fv2/{subset}/*.parquet'], check=True, env=env, cwd=R)
print('FV2_DONE', flush=True)
