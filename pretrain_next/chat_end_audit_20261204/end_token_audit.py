#!/usr/bin/env python3
"""end_token_audit.py.
For each chat/format domain of the flagship s1 mix (and two Chinese web domains as controls): sample documents (split at EOT=0) from the
reels, count docs in chat form (<|assistant|>=5 present), how many end their assistant turn with END=9, and the language of those docs
(Chinese if >= 30% of the non-space characters of the decoded doc are CJK). Read-only, nice 19, at most 20000 docs per domain."""
import glob, json, os, sys
import numpy as np
from tokenizers import Tokenizer
R = '/opt/fd1t/reels_s1'; tok = Tokenizer.from_file('/opt/fd1t/tok/bpe65536_r1.json')
DOMS = ['chat_c000', 'chat_c001', 'chat_c002', 'fmt_follow_c000', 'ifcons_c000', 'concise_reason_c000', 'synth_misc_c000', 'synth_vcap_c000', 'zh_c001', 'zh_ref_c001']
def zh(t):
    s = [c for c in t if not c.isspace()]
    return bool(s) and sum('一' <= c <= '鿿' for c in s) / len(s) >= 0.3
out = {}
for d in DOMS:
    files = sorted(glob.glob(f'{R}/{d}/*.u16'))
    if not files: out[d] = 'missing'; continue
    a = np.memmap(files[0], dtype=np.uint16, mode='r')[:60_000_000]
    cut = np.flatnonzero(a == 0); docs = np.split(np.asarray(a), cut)[1:20001]
    c = dict(docs=len(docs), chat=0, chat_end=0, chat_zh=0, chat_zh_end=0, end_tokens_total=int((np.asarray(a) == 9).sum()), files=len(files), ex_zh=None)
    for x in docs:
        if 5 not in x: continue
        c['chat'] += 1; e = 9 in x; z = zh(tok.decode(x.tolist()[:600]))
        c['chat_end'] += e; c['chat_zh'] += z; c['chat_zh_end'] += (z and e)
        if z and e and c['ex_zh'] is None:
            c['ex_zh'] = tok.decode(x.tolist()[:160], skip_special_tokens=False).replace('\n', '⏎')[:300]
    out[d] = c; print(d, json.dumps(c, ensure_ascii=False)[:600], flush=True)
json.dump(out, open('/opt/rbias_20261204/end_token_audit.json', 'w'), ensure_ascii=False, indent=1)
