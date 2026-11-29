#!/usr/bin/env python3
"""Text for fitting / scoring the adapters: documents decoded from the training reels /opt/data17/sub65 (tok17 ids -> text),
never from the held-out set (tok/heldout is the BPB metric of the training probe).

Groups (sub65 domains): en = fwedu13, dclm13, wiki13; code = stack_edu_top, swallow_code; math = finemath13, infimath13;
zh = zh_edu (reported separately: tok17/Qwen boundary agreement is only ~0.76 there).
Documents are taken walking backwards from the END of each part file (the probe draws random rows over the whole file,
so these documents are not specially protected from it, but the probe sees < 5 % of the rows). Every document is cut to its
first MAXTOK tok17 tokens; docs shorter than MINTOK are skipped. Split: every 5th kept document of a domain -> 'eval', rest 'fit'.
out: $W/data/align_docs.jsonl  rows {"group", "domain", "split", "text"}
"""
import json, os, sys
import numpy as np
from tokenizers import Tokenizer

R = '/opt/keyframe-v12-20261106'
W = '/opt/pretrain_next/expert_transplant'
GROUPS = dict(en=['fwedu13', 'dclm13', 'wiki13'], code=['stack_edu_top', 'swallow_code'], math=['finemath13', 'infimath13'], zh=['zh_edu'])
PER_GROUP = dict(en=330, code=330, math=330, zh=150)       # documents per group
MAXTOK, MINTOK = 1024, 256
tok = Tokenizer.from_file(R + '/tok17/bpe65536_r1.json')
rows = []
for g, doms in GROUPS.items():
    per = PER_GROUP[g] // len(doms)
    for d in doms:
        a = np.memmap(f'/opt/data17/sub65/{d}/part.u16', dtype=np.uint16, mode='r')
        tail = np.asarray(a[-min(len(a), 60_000_000):]).astype(np.int64)
        eot = np.flatnonzero(tail == 0)
        kept = 0
        for s, e in zip(eot[::-1][1:], eot[::-1][:-1]):          # documents [s+1, e) walking backwards
            ids = tail[s + 1:e]
            if len(ids) < MINTOK or (ids < 16).any():           # no control ids inside plain text
                continue
            text = tok.decode(ids[:MAXTOK].tolist(), skip_special_tokens=False)
            if '�' in text[-4:]:
                text = text.rstrip('�')
            rows.append(dict(group=g, domain=d, split='eval' if kept % 5 == 4 else 'fit', text=text))
            kept += 1
            if kept >= per:
                break
        print(d, 'docs', kept, flush=True)
os.makedirs(W + '/data', exist_ok=True)
with open(W + '/data/align_docs.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('total', len(rows), 'chars', sum(len(r['text']) for r in rows))
