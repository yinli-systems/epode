"""prose39: general-prose block of mid39 (2026-11-15), the HellaSwag lever (1B mid15: top general web lifted HellaSwag).
  howto_m39        procedural / everyday documents from life29 (kf_data30, both workers): a document is kept when it
                   reads as instructions (title or opening with "how to" / "steps" / "tips", or >= 3 numbered or
                   "Step N" lines) and is 400-12,000 chars; pages that look like lists of links or ads are dropped
  fwedu4b_m39_pK   FineWeb-Edu score >= 4 reels (kf_eval28/fwedu4b_w0 = N's half of fwedu4b_28, in the 7B mix since v8,
                   so this is a quality-filtered second pass, as 1B mid15 re-used seen web text), in chunks of ~250M
                   kept tokens.  The mix-v8 audit read 22% bad text by chars in FineWeb-Edu 4+ (teasers, product /
                   marketing pages, essay mills, StudySoup), so QUAL() drops: < 1,500 chars; essay-mill / paywall /
                   shop markers; >= 3 marketing phrases; teaser endings ("Read more", "...", "Continue reading");
                   > 50% of lines under 30 chars (navigation lists).  Every rule's drop count is printed and 15 dropped
                   heads per rule go to m39/prose39_dropped.txt (control)
Both re-checked by decon39 (question level off: prose; 13-gram windows) through m39lib.finalize.
usage: prose39.py howto <max docs> | fwedu <chunks>"""
import os, sys, re, glob, json, collections
sys.path.insert(0, '/opt/t18/weak')
import numpy as np
from decon36 import TOK
from math36 import docs
from m39lib import finalize
HOW = re.compile(r'(?i)^.{0,200}\b(how to|how do (i|you)|step[- ]by[- ]step|steps? to|tips (for|on|to)|guide to|ways to)\b')
NUM = re.compile(r'(?m)^\s*(\d{1,2}[.)]|step \d{1,2}\b)', re.I)
LINKY = re.compile(r'(?i)click here|subscribe|cookie|privacy policy|add to cart|\bsponsored\b')
MILL = re.compile(r'(?i)studysoup|course ?hero|essay (writing )?services?|order (now|your essay)|write my (essay|paper)|plagiarism[- ]free|buy (an |your )?essays?|unlock (this|the) (document|answer)|sign up to (view|read|unlock)|free trial|add to cart|shop now|\$\d+(\.\d\d)? (per|/) page|homework help')
MKT = re.compile(r'(?i)click here|learn more|contact us|call us|our (services|products|team|experts)|request a quote|book (a|your) (call|demo)|limited time')
TEASE = re.compile(r'(?i)(read more|continue reading|\.\.\.|…|\[more\])\W*$')
DROPPED = collections.defaultdict(list)
def qual(t, minc=1500):
    if len(t) < minc: return 'short'
    if MILL.search(t): return 'mill_paywall_shop'
    if len(MKT.findall(t)) >= 3: return 'marketing'
    if TEASE.search(t[-200:]): return 'teaser'
    L = [l for l in t.split('\n') if l.strip()]
    if len(L) >= 8 and sum(len(l) < 30 for l in L) / len(L) > 0.5: return 'nav_lines'
    return None
def note(C, why, t):
    C['drop_' + why] += 1
    if len(DROPPED[why]) < 15: DROPPED[why].append(t[:300].replace('\n', ' | '))
def dump():
    with open('/opt/t18/weak/m39/prose39_dropped.txt', 'a') as f:
        for k, v in DROPPED.items():
            for x in v: f.write(f'[{k}] {x}\n')
def howto(maxd):
    C = collections.Counter(); out = []
    import itertools
    def both():                                              # alternate the two life29 halves (howto_m39 read w0 only)
        g = [itertools.chain.from_iterable(docs(p) for p in sorted(glob.glob(f'/workspace/kf_data30/w{w}/life29/part_*.u16'))) for w in (0, 1)]
        for a, b in itertools.zip_longest(*g):
            if a is not None: yield a
            if b is not None: yield b
    for _ in (0,):
        for p in (None,):
            for d in both():
                C['docs'] += 1
                if len(d) > 4000 or len(d) < 100: C['len'] += 1; continue
                t = TOK.decode(d.tolist())
                if not (400 <= len(t) <= 12000): C['len'] += 1; continue
                if not (HOW.search(t) or len(NUM.findall(t)) >= 3): C['not_procedural'] += 1; continue
                if len(LINKY.findall(t)) >= 2 or t.count('http') >= 3: C['linky'] += 1; continue
                q = qual(t, 400)
                if q: note(C, q, t); continue
                out.append({'text': t, 'qs': []})
                if len(out) >= maxd: break
            if len(out) >= maxd: break
        if len(out) >= maxd: break
    C['kept'] = len(out); print('PROSE39 howto', dict(C), flush=True); dump()
    finalize('howto_m39b', out, prose=True)
def fwedu(chunks):
    fs = sorted(glob.glob('/workspace/kf_eval28/fwedu4b_w0/*.u16')); per = 250_000_000; k = 0; cur = []; n = 0; C = collections.Counter()
    for p in fs:
        for d in docs(p):
            t = TOK.decode(d.tolist()); C['docs'] += 1; q = qual(t)
            if q: note(C, q, t); C['tok_dropped'] += len(d); continue
            cur.append({'text': t, 'qs': []}); n += len(d); C['tok_kept'] += len(d)
            if n >= per:
                finalize(f'fwedu4b_m39_p{k}', cur, prose=True); print('PROSE39 fwedu chunk', k, 'tokens', n, 'docs', len(cur), json.dumps(dict(C)), flush=True)
                k += 1; cur = []; n = 0
                if k >= chunks: dump(); return
    dump()
if __name__ == '__main__':
    {'howto': lambda: howto(int(sys.argv[2])), 'fwedu': lambda: fwedu(int(sys.argv[2]))}[sys.argv[1]]()
    print('PROSE39_DONE', sys.argv[1], flush=True)
