#!/usr/bin/env python3
"""Read-only: estimate how often specific artefacts appear per domain (N random docs each, decoded).
usage: nice -n 19 python3 patscan25.py [N]"""
import glob, json, os, random, re, sys
import numpy as np
from tokenizers import Tokenizer
N = int(sys.argv[1]) if len(sys.argv) > 1 else 600
ROOT = '/opt/data17/reels65'
txt = open('/opt/keyframe-v12-20261106/mix7b65_v6.env').read()
doms = sorted({x.split('=')[0] for k in ('KF_MIX', 'KF_DECAY_MIX') for x in re.search(k + r'="([^"]+)"', txt).group(1).split(',')})
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
P = {
 'fim_or_chat_tokens': re.compile(r'<\|(fim_\w+|endoftext|im_start|im_end|file_sep|repo_name)\|>'),
 'llm_chat_residue': re.compile(r"(?i)(as an ai (language )?model|i'm sorry, but|here'?s the step-by-step|return your final response within|i hope this helps|certainly! here)"),
 'web_boilerplate': re.compile(r'(?i)(sign up for (an|a free) account|jump to navigation|accept (all )?cookies|leave a reply|you are commenting using|log in to reply|subscribe to our newsletter|all rights reserved)'),
 'mojibake': re.compile(r'â€|Ã©|Ã¨|�'),
 'html_debris': re.compile(r'prefix = st1|&nbsp;|&amp;amp;|</?(div|span|td|tr)\b'),
 'hellaswag_markers': re.compile(r'\[(substeps|header|title|step)\]'),
 'mmlu_preamble': re.compile(r'The following are multiple choice questions \(with answers\)'),
 'empty_option': re.compile(r'(?m)^\(?[A-J][\.\)]\s*$'),
}
rng = random.Random(7); out = {}
for d in doms:
    files = sorted(glob.glob(f'{ROOT}/{d}/*.u16')); sizes = [os.path.getsize(f) // 2 for f in files]
    if not files: continue
    hits = {k: 0 for k in P}; n = 0
    for _ in range(N):
        fi = rng.choices(range(len(files)), weights=sizes)[0]; p = rng.randrange(sizes[fi])
        with open(files[fi], 'rb') as fh:
            fh.seek(2 * p); w = np.frombuffer(fh.read(2 * 65536), dtype=np.uint16)
            z = np.flatnonzero(w == 0)
            if not len(z): continue
            s = p + int(z[0]) + 1; fh.seek(2 * s); w2 = np.frombuffer(fh.read(2 * 20000), dtype=np.uint16)
        z2 = np.flatnonzero(w2 == 0); ids = w2[:int(z2[0])] if len(z2) else w2
        if not len(ids): continue
        t = tok.decode(ids.tolist()); n += 1
        for k, r in P.items():
            if r.search(t): hits[k] += 1
    out[d] = dict(n=n, **{k: round(v / max(n, 1), 4) for k, v in hits.items()})
json.dump(out, open('/opt/t18/audit25/patscan.json', 'w'), indent=1)
print('PATSCAN_DONE', len(out))
