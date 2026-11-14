# share of tokens in very long "documents" (EOT to EOT) per domain, over up to 3 shard files; decodes the joints of the
# longest one to see whether it is several documents run together (a missing EOT) or one long text
import glob, os, sys, re
import numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
for d in sys.argv[1:]:
    fs = sorted(glob.glob(f'/opt/data17/reels65/{d}/*.u16')); pick = [fs[i] for i in sorted(set([0, len(fs) // 2, len(fs) - 1]))]
    tot = big = huge = 0; nd = 0; longest = (0, None, 0)
    for f in pick:
        a = np.fromfile(f, dtype=np.uint16)[:300_000_000]; z = np.flatnonzero(a == 0); L = np.diff(z) - 1
        tot += L.sum(); big += L[L > 32768].sum(); huge += L[L > 200000].sum(); nd += len(L)
        j = int(L.argmax())
        if L[j] > longest[0]: longest = (int(L[j]), f, int(z[j]))
    print(f'{d:20s} docs {nd:8d} | tokens in docs >32k {100 * big / tot:5.2f}%  >200k {100 * huge / tot:5.2f}% | longest {longest[0]}', flush=True)
    if longest[0] > 100000:
        a = np.memmap(longest[1], dtype=np.uint16, mode='r'); s = longest[2] + 1
        t = tok.decode(np.asarray(a[s:s + 60000]).tolist())
        heads = [m.start() for m in re.finditer(r'\n\n(?=[A-Z][^\n]{3,80}\n)', t)][:3]
        print('    start:', repr(t[:160])); print('    at 30k chars:', repr(t[30000:30200]))
