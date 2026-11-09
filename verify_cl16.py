#!/usr/bin/env python3
"""Check the cl100k reels for E06: per domain, the stream starts with EOT 100257, all ids < 100352, and K random documents
decode to text that re-encodes to the same ids, with no U+FFFD (broken UTF-8 from a bad document split). Prints tokens
per domain and one short decoded sample.
usage: verify_cl16.py --reels /opt/data16/reels_cl16 [--k 30]
"""
import argparse, glob, json, os, random
import numpy as np
import tiktoken

ap = argparse.ArgumentParser(); ap.add_argument('--reels', required=True); ap.add_argument('--k', type=int, default=30); a = ap.parse_args()
enc = tiktoken.get_encoding('cl100k_base'); rng = random.Random(16); EOT = 100257; bad, rep = [], {}
for d in sorted(x for x in os.listdir(a.reels) if os.path.isdir(f'{a.reels}/{x}')):
    files = sorted(glob.glob(f'{a.reels}/{d}/*.u32'))
    toks = sum(os.path.getsize(f) for f in files) // 4
    r = dict(files=len(files), tokens=toks, first_eot=True, max_id_ok=True, roundtrip=0, fffd=0, checked=0)
    for f in files:
        m = np.memmap(f, dtype=np.uint32, mode='r')
        if len(m) and m[0] != EOT:
            r['first_eot'] = False
        if len(m) and int(m.max()) >= 100352:
            r['max_id_ok'] = False
    sample = ''
    for _ in range(a.k):
        f = rng.choice(files); m = np.memmap(f, dtype=np.uint32, mode='r')
        s = rng.randrange(len(m)); z = np.flatnonzero(m[s:s + 2000000] == EOT)
        if not len(z):
            continue
        s += int(z[0]) + 1; e = np.flatnonzero(m[s:s + 2000000] == EOT); e = s + (int(e[0]) if len(e) else min(2000000, len(m) - s))
        ids = m[s:e].tolist(); t = enc.decode(ids)
        r['checked'] += 1; r['roundtrip'] += enc.encode_ordinary(t) == ids; r['fffd'] += '�' in t
        sample = sample or t[:160].replace('\n', ' | ')
    ok = r['first_eot'] and r['max_id_ok'] and r['roundtrip'] == r['checked'] and r['fffd'] == 0
    if not ok:
        bad.append(d)
    rep[d] = r
    print(('OK  ' if ok else 'BAD ') + f"{d:16s} {toks/1e6:8.1f}M  rt {r['roundtrip']}/{r['checked']}  fffd {r['fffd']}  | {sample[:110]}", flush=True)
print('TOTAL_M', round(sum(r['tokens'] for r in rep.values()) / 1e6, 1), 'BAD', bad)
json.dump(rep, open(f'{a.reels}/verify.json', 'w'), indent=1)
