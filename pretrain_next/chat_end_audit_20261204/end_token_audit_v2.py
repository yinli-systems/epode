#!/usr/bin/env python3
"""end_token_audit_v2.py (flagship pod; 2026-12-04 03:40 Dubai). v1 read only the first 60M tokens of each part, but reels parts are
written source by source, so v1 saw only the first sources (chat_c000 holds chat_zh_mix 455M tokens, chat_c001 instr_zh_* 455M tokens).
v2 samples 20000 documents uniformly over ALL parts of each domain (EOT positions of every part, random choice, seed 0) and reports, by
docs and by tokens: chat-form share, END-terminated share, Chinese share (>= 30% CJK of non-space chars in the first 600 tokens),
mean tokens of Chinese / other chat docs, multi-turn share (>= 2 <|user|>), plus 3 Chinese examples."""
import glob, json
import numpy as np
from tokenizers import Tokenizer
R = '/opt/fd1t/reels_s1'; tok = Tokenizer.from_file('/opt/fd1t/tok/bpe65536_r1.json'); rng = np.random.default_rng(0)
DOMS = ['chat_c000', 'chat_c001', 'chat_c002', 'fmt_follow_c000', 'ifcons_c000', 'concise_reason_c000']
def zh(t):
    s = [c for c in t if not c.isspace()]
    return bool(s) and sum('一' <= c <= '鿿' for c in s) / len(s) >= 0.3
out = {}
for d in DOMS:
    spans = []
    for f in sorted(glob.glob(f'{R}/{d}/*.u16')):
        a = np.memmap(f, dtype=np.uint16, mode='r'); cut = np.flatnonzero(a == 0)
        spans += [(f, int(s), int(e)) for s, e in zip(cut, np.append(cut[1:], len(a)))]
    pick = rng.choice(len(spans), size=min(20000, len(spans)), replace=False); maps = {}
    c = dict(docs_total=len(spans), sampled=len(pick), chat=0, chat_end=0, zh=0, zh_end=0, zh_tok=0, other_tok=0, zh_multi=0, ex=[])
    for i in pick:
        f, s, e = spans[i]; maps.setdefault(f, np.memmap(f, dtype=np.uint16, mode='r')); x = np.asarray(maps[f][s:e])
        if 5 not in x: continue
        c['chat'] += 1; end = 9 in x; z = zh(tok.decode(x[:600].tolist()))
        c['chat_end'] += end
        if z:
            c['zh'] += 1; c['zh_end'] += end; c['zh_tok'] += len(x); c['zh_multi'] += int((x == 4).sum() >= 2)
            if len(c['ex']) < 3 and len(x) < 400: c['ex'].append(tok.decode(x.tolist(), skip_special_tokens=False).replace('\n', '⏎')[:260])
        else:
            c['other_tok'] += len(x)
    c['zh_doc_share'] = round(c['zh'] / max(1, c['chat']), 3); c['zh_token_share'] = round(c['zh_tok'] / max(1, c['zh_tok'] + c['other_tok']), 3)
    c['zh_mean_tok'] = round(c['zh_tok'] / max(1, c['zh'])); c['other_mean_tok'] = round(c['other_tok'] / max(1, c['chat'] - c['zh']))
    out[d] = c; print(d, json.dumps(c, ensure_ascii=False)[:900], flush=True)
json.dump(out, open('/opt/rbias_20261204/end_token_audit_v2.json', 'w'), ensure_ascii=False, indent=1)
