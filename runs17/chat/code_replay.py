#!/usr/bin/env python3
"""Replay stream with raw code for Canto chat v0.2 (2026-11-22). v0.1's replay was prose only (DCLM / FineWeb-Edu / zh); after SFT
the model answered a bare HumanEval function signature with fenced code + an explanation (4.9% pass@1 as scored, 17.7% if cut
at the first fence; base 18.9%). Raw source files in the replay keep the plain code-continuation behaviour.
Code: codeparrot/codeparrot-clean-valid (public GitHub Python files, Apache-2.0), 400-20,000 characters, every file checked
against decon_chat's 13-gram index of all scored sets (HumanEval, MBPP, ...). Output: prose docs from the v0.1 replay + code docs
(--code-share of tokens), shuffled at document level, uint32, every document starting with EOT (as build_replay.py).
usage: code_replay.py PROSE.u32 CODE.json.gz OUT.u32 [--tokens 60000000 --code-share 0.2]"""
import gzip, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import chat_format as CF, decon_chat

prose_p, code_p, out = sys.argv[1:4]
tokens = int(sys.argv[sys.argv.index('--tokens') + 1]) if '--tokens' in sys.argv else 60_000_000
share = float(sys.argv[sys.argv.index('--code-share') + 1]) if '--code-share' in sys.argv else 0.2
EOT = CF.EOT_ID['canto3b']; enc = CF.encoder('canto3b'); decon_chat._load()
need_code = int(tokens * share); code, got, nd, nx = [], 0, 0, 0
for l in gzip.open(code_p, 'rt'):
    t = json.loads(l).get('content') or ''
    if not 400 <= len(t) <= 20000: continue
    if decon_chat.hit(t): nx += 1; continue
    ids = [EOT] + enc(t); code.append(np.asarray(ids, dtype=np.uint32)); got += len(ids); nd += 1
    if got >= need_code: break
p = np.fromfile(prose_p, dtype=np.uint32); starts = np.flatnonzero(p == EOT)
starts = starts[np.r_[True, np.diff(starts) > 1]]; bounds = list(starts) + [len(p)]
docs = [p[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
rng = random.Random(1234); rng.shuffle(docs)
need_prose = tokens - got; prose, pg = [], 0
for d in docs:
    if pg >= need_prose: break
    prose.append(d); pg += len(d)
allv = prose + code; rng.shuffle(allv); np.concatenate(allv).tofile(out)
st = dict(code_docs=nd, code_tokens=got, code_decon_removed=nx, prose_docs=len(prose), prose_tokens=pg, share=round(got / (got + pg), 4))
json.dump(dict(kind='canto3b', stats=st, tokens=got + pg), open(out + '.json', 'w'), indent=1)
print('CODE_REPLAY', json.dumps(st), flush=True)
