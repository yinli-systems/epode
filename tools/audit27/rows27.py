# Token-weighted junk in what the trainer actually reads: random 4096-token rows per domain, decoded.
# junk row = more than half of its characters in base64 / uuencode / hex-dump lines, or compressing below 12%
# (zlib) = degenerate repetition. Also mojibake (U+FFFD) rows. Read-only.
import glob, os, random, re, sys, zlib, json
import numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); rng = random.Random(11)
B64 = re.compile(r'^[ \t"\']*[A-Za-z0-9+/]{60,}={0,2}[",\\n ]*$', re.M); UU = re.compile(r'^M[\x21-\x60]{55,62}$', re.M)
HEX = re.compile(r'^(?:[0-9a-fA-F]{2}[ ,]?){24,}$|^(?:0x[0-9a-fA-F]{2},\s*){12,}', re.M)
mixf = open('/opt/keyframe-v12-20261106/mix7b65_v7.env').read()
ST = {a: float(b) for a, b in (x.split('=') for x in re.search(r'KF_MIX="([^"]+)"', mixf).group(1).split(','))}
doms = sorted(ST, key=lambda d: -ST[d])[:int(sys.argv[1]) if len(sys.argv) > 1 else 30]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 600
out = {}
for d in doms:
    fs = sorted(glob.glob(f'/opt/data17/reels65/{d}/*.u16')); sz = [os.path.getsize(f) // 2 for f in fs]
    j = rep = moj = 0; ex = []
    for _ in range(R):
        fi = rng.choices(range(len(fs)), weights=sz)[0]; mm = np.memmap(fs[fi], dtype=np.uint16, mode='r')
        p = rng.randrange(max(1, sz[fi] - 4097)); t = tok.decode(np.asarray(mm[p:p + 4097]).tolist())
        if not t: continue
        blob = sum(len(m.group(0)) for r in (B64, UU, HEX) for m in r.finditer(t))
        cr = len(zlib.compress(t.encode('utf-8', 'replace'), 6)) / max(1, len(t.encode('utf-8', 'replace')))
        isj = blob > 0.5 * len(t); isr = cr < 0.12
        if isj or isr:
            j += isj; rep += isr and not isj
            if len(ex) < 2: ex.append(('blob' if isj else f'repeat cr={cr:.2f}', t[:200]))
        if t.count('�') >= 5: moj += 1
    out[d] = dict(share=ST[d], rows=R, blob=round(j / R, 4), degenerate=round(rep / R, 4), mojibake=round(moj / R, 4))
    print(f'{d:22s} share {100 * ST[d]:6.3f}% | blob rows {100 * j / R:5.2f}%  degenerate {100 * rep / R:5.2f}%  mojibake {100 * moj / R:5.2f}%', flush=True)
    for k, e in ex: print(f'      [{k}] {e!r}'[:260], flush=True)
tot = sum(ST[d] for d in doms)
print('WEIGHTED over these domains (%.1f%% of the stable mix): blob %.2f%%  degenerate %.2f%%  mojibake %.2f%%' % (100 * tot,
      100 * sum(out[d]['blob'] * ST[d] for d in doms) / tot, 100 * sum(out[d]['degenerate'] * ST[d] for d in doms) / tot, 100 * sum(out[d]['mojibake'] * ST[d] for d in doms) / tot))
json.dump(out, open('/opt/t18/audit27/rows27.json', 'w'), indent=1)
