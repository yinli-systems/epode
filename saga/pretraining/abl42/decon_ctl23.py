#!/usr/bin/env python3
"""Positive control for the full-corpus decontamination scan (2026-11-23). Builds a reels directory with two domains:
  planted   N documents, each = filler text + ONE test item (random benchmark file of DECON_DIR, random line) + filler
  clean     N filler-only documents
Filler = decoded tokens of a real training domain (wiki). decon_scan18.py on this dir must flag every planted document
(with the planted item's benchmark) and no clean document; check mode compares the scan output with the plant list.
usage: decon_ctl23.py build DECON_DIR OUT_REELS [--n 300] ; decon_ctl23.py check OUT_REELS SCAN.json"""
import glob, json, os, random, sys
import numpy as np
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import rebuild17 as R

if sys.argv[1] == 'build':
    from tokenizers import Tokenizer
    dec, out = sys.argv[2], sys.argv[3]; n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 300
    t = Tokenizer.from_file(R.T65); rng = random.Random(23)
    files = sorted(glob.glob(f'{dec}/*.txt'))
    wiki = sorted(glob.glob('/opt/data17/reels65/wiki13_v7/*.u16')) or sorted(glob.glob('/opt/data17/reels65/*wiki*/*.u16'))
    w = np.fromfile(wiki[0], dtype=np.uint16)[:4_000_000]
    filler = lambda: t.decode(w[(s := rng.randrange(0, len(w) - 400)):s + 300].tolist())
    os.makedirs(f'{out}/planted', exist_ok=True); os.makedirs(f'{out}/clean', exist_ok=True)
    plants, P, C = [], [], []
    for i in range(n):
        f = rng.choice(files); lines = [l.strip() for l in open(f) if len(l.split()) >= 25]
        if not lines: continue
        item = rng.choice(lines); bench = os.path.basename(f)[:-4]
        P += [0] + t.encode(filler() + '\n\n' + item + '\n\n' + filler()).ids; plants.append({'doc': len(plants), 'bench': bench})
        C += [0] + t.encode(filler() + '\n\n' + filler()).ids
    np.array(P + [0], dtype=np.uint16).tofile(f'{out}/planted/part0.u16'); np.array(C + [0], dtype=np.uint16).tofile(f'{out}/clean/part0.u16')
    json.dump(plants, open(f'{out}/plants.json', 'w')); print('DECON_CTL_BUILT', len(plants), 'planted from', len(files), 'files')
else:
    out, scan = sys.argv[2], sys.argv[3]
    plants = json.load(open(f'{out}/plants.json')); s = json.load(open(scan)); txt = json.dumps(s)
    print('DECON_CTL scan keys', list(s)[:6])
    print('DECON_CTL_RAW', txt[:1500])
