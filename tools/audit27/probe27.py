import glob, os, random, re, sys, collections
import numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); rng = random.Random(7)
PAT = dict(html=r'(?i)</?(div|span|p|br|td|tr|table|li|ul|a|img|script|style)\b[^>]*>|&(nbsp|amp|lt|gt|quot|#\d+);',
           moji=r'�|Ã[\x80-\xbf]|â€|Â\s|ðŸ', boiler=r'(?i)click here|all rights reserved|cookie policy|subscribe to|sign up for|terms of (use|service)|share this (post|article)|\bread more\b',
           rep=None, box=r'(?i)(make sure to )?put (the|your) (final )?answer.{0,30}\\boxed|within \\boxed', dup=None)
for spec in sys.argv[1:]:
    d, kind = spec.split(':'); files = sorted(glob.glob(f'/opt/data17/reels65/{d}/*.u16')); sizes = [os.path.getsize(f) // 2 for f in files]
    got = 0; tried = 0; ctx = []; kinds = collections.Counter()
    while tried < 400 and len(ctx) < 4:
        tried += 1; fi = rng.choices(range(len(files)), weights=sizes)[0]; mm = np.memmap(files[fi], dtype=np.uint16, mode='r')
        p = rng.randrange(sizes[fi]); ch = np.asarray(mm[p:p + 40000]); z = np.flatnonzero(ch == 0)
        if len(z) < 2: continue
        t = tok.decode(ch[z[0] + 1:z[1]].tolist(), skip_special_tokens=False)
        if kind == 'rep':
            lines = [l for l in t.split('\n') if l.strip()]; c = collections.Counter(lines)
            if lines and c.most_common(1)[0][1] >= 8: ctx.append(f'{c.most_common(1)[0][1]}x {c.most_common(1)[0][0][:150]!r} (of {len(lines)} lines)')
            continue
        m = list(re.finditer(PAT[kind], t))
        if m:
            got += 1; kinds.update(x.group(0)[:12] for x in m)
            ctx.append(repr(t[max(0, m[0].start() - 150): m[0].start() + 200]))
    print(f'##### {d} {kind}: docs with hit {len(ctx)} of {tried} read; top matches {kinds.most_common(6)}')
    for c in ctx[:3]: print('   ', c[:420])
