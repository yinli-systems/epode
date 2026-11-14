#!/usr/bin/env python3
"""Read-only audit of the v6 training mix on this pod: per-domain size, planned tokens, repeat count,
and statistics over N randomly sampled documents (decoded). Writes to OUT. Single process, light I/O.

usage: nice -n 19 python3 audit25.py [N]
"""
import glob, hashlib, json, os, random, re, sys, time
import numpy as np
from tokenizers import Tokenizer

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
ROOT = '/opt/data17/reels65'
MIXF = '/opt/keyframe-v12-20261106/mix7b65_v6.env'
TOK = '/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'
OUT = '/opt/t18/audit25'
os.makedirs(OUT, exist_ok=True)
STEP_TOK = 256 * 4096
STABLE_TOK, DECAY_TOK = 76800 * STEP_TOK, 19200 * STEP_TOK

txt = open(MIXF).read()
def mix(key):
    m = re.search(key + r'="([^"]+)"', txt)
    pairs = [(a, float(b)) for a, b in (x.split('=') for x in m.group(1).split(','))]
    s = sum(w for _, w in pairs)
    return {a: w / s for a, w in pairs}
ST, DE = mix('KF_MIX'), mix('KF_DECAY_MIX')
doms = sorted(set(ST) | set(DE))
tok = Tokenizer.from_file(TOK)
rng = random.Random(25)

LET = re.compile(r'(?:Answer|answer|ANSWER)\s*(?:is)?\s*[:：]?\s*\(?([A-J])\)?(?![a-z])')
CJK = re.compile(r'[一-鿿]')
MOJ = re.compile(r'�|Ã.|â€')
URL = re.compile(r'https?://')

stats, samples = {}, open(f'{OUT}/samples.jsonl', 'w')
t0 = time.time()
for d in doms:
    files = sorted(glob.glob(f'{ROOT}/{d}/*.u16'))
    sizes = [os.path.getsize(f) // 2 for f in files]
    avail = sum(sizes)
    planned_s, planned_d = ST.get(d, 0) * STABLE_TOK, DE.get(d, 0) * DECAY_TOK
    st = dict(files=len(files), avail_tokens=avail, share_stable=ST.get(d, 0), share_decay=DE.get(d, 0),
              epochs_stable=planned_s / avail if avail else None, epochs_decay=planned_d / avail if avail else None,
              epochs_total=(planned_s + planned_d) / avail if avail else None)
    if not avail:
        st['error'] = 'no data'; stats[d] = st; continue
    def read(fi, start, count):
        with open(files[fi], 'rb') as fh:
            fh.seek(2 * start)
            return np.frombuffer(fh.read(2 * count), dtype=np.uint16)
    lens, hashes, heads = [], [], []
    spec = short = trunc = moj = cjk_docs = url_docs = dupline_docs = 0
    letters = {}
    kept = 0
    for i in range(N):
        fi = rng.choices(range(len(files)), weights=sizes)[0]
        n = sizes[fi]
        p = rng.randrange(n)
        # next document start = position after the next 0
        w = read(fi, p, 65536); z = np.flatnonzero(w == 0)
        if not len(z):
            w = read(fi, p, 400000); z = np.flatnonzero(w == 0)
            if not len(z):
                continue
        s = p + int(z[0]) + 1
        w2 = read(fi, s, 40000); z2 = np.flatnonzero(w2 == 0)
        e = int(z2[0]) if len(z2) else len(w2)
        if not len(z2): trunc += 1
        ids = np.asarray(w2[:e], dtype=np.int64)
        if not len(ids):
            continue
        lens.append(len(ids))
        if len(ids) < 16: short += 1
        if ((ids >= 1) & (ids <= 11)).any(): spec += 1
        hashes.append(hashlib.md5(ids.tobytes()).hexdigest())
        text = tok.decode(ids.tolist(), skip_special_tokens=False)
        heads.append(text[:200])
        if MOJ.search(text): moj += 1
        if len(CJK.findall(text[:4000])) > 50: cjk_docs += 1
        if URL.search(text): url_docs += 1
        lines = [l.strip() for l in text.split('\n') if len(l.strip()) >= 20]
        if len(lines) >= 5 and len(set(lines)) / len(lines) < 0.7: dupline_docs += 1
        for L in LET.findall(text): letters[L] = letters.get(L, 0) + 1
        if kept < 8:
            samples.write(json.dumps(dict(domain=d, n_tok=len(ids), text=text[:2500]), ensure_ascii=False) + '\n'); kept += 1
    k = len(lens) or 1
    st.update(sampled=len(lens), len_median=float(np.median(lens)) if lens else None,
              len_p95=float(np.percentile(lens, 95)) if lens else None,
              short_frac=short / k, special_tok_frac=spec / k, trunc40k_frac=trunc / k, mojibake_frac=moj / k,
              cjk_frac=cjk_docs / k, url_frac=url_docs / k, dupline_frac=dupline_docs / k,
              exact_dup_frac=1 - len(set(hashes)) / k, head_dup_frac=1 - len(set(heads)) / k,
              answer_letters=dict(sorted(letters.items())))
    stats[d] = st
    print(f'{time.time()-t0:7.1f}s {d}', flush=True)
json.dump(stats, open(f'{OUT}/stats.json', 'w'), indent=1)
print('AUDIT25_DONE', flush=True)
