import numpy as np, os, re
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
def docs(p, n):
    a = np.fromfile(p, dtype=np.uint16, count=60_000_000); z = np.flatnonzero(a == 0)
    return [tok.decode(a[z[i] + 1:z[i + 1]].tolist()) for i in range(min(n, len(z) - 1))]
SEP = re.compile(r'^\|[\s|:\-]+\|$')
def headerless(t):
    L = t.split('\n'); n = 0
    for i, l in enumerate(L):
        if SEP.match(l.strip()) and '-' in l and (i == 0 or not L[i - 1].strip().startswith('|')): n += 1
    return n
src = os.path.realpath('/opt/data17/reels65/wiki13_v7') + '/enwiki_000_00003.u16'
a, b = docs(src, 6000), docs('/opt/data28/out/wiki13_v8/enwiki_000_00003.u16', 6000)
ha, hb = sum(headerless(t) for t in a), sum(headerless(t) for t in b)
seps_a = sum(sum(1 for l in t.split('\n') if SEP.match(l.strip()) and '-' in l) for t in a)
da = sum(1 for t in a if headerless(t)); db = sum(1 for t in b if headerless(t))
print(f'docs v7 {len(a)} v8 {len(b)}; tables v7 {seps_a}; headerless tables v7 {ha} v8 {hb}; docs with a headerless table v7 {da} v8 {db}')
