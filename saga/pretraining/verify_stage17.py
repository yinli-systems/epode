#!/usr/bin/env python3
"""Read every chunk of a stage17 pack back from /workspace and compare its md5 with the one recorded at pack time.
usage: verify_stage17.py <stage dir> [--jobs 8]      prints VERIFY_OK or VERIFY_FAIL with the bad chunks"""
import argparse, hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--jobs', type=int, default=8); a = ap.parse_args()
m = json.load(open(f'{a.stage}/manifest.json')); n = len(m['chunks'])
def one(i):
    ok = json.load(open(f'{a.stage}/chunk_{i:05d}.ok')); h = hashlib.md5(); z = 0
    with open(f'{a.stage}/{ok["file"]}', 'rb') as f:
        while b := f.read(16 << 20):
            h.update(b); z += len(b)
    return i, h.hexdigest() == ok['md5'] and z == ok['bytes'], z
with ThreadPoolExecutor(a.jobs) as pool:
    res = list(pool.map(one, range(n)))
bad = [i for i, good, _ in res if not good]
total = sum(z for *_, z in res)
print(json.dumps(dict(stage=a.stage, chunks=n, files=len(m['files']), bytes_read=total, bad=bad[:10])))
print('VERIFY_OK' if not bad else 'VERIFY_FAIL', a.stage, flush=True)
sys.exit(1 if bad else 0)
