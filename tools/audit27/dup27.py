# exact-duplicate documents inside one shard file per domain (whole-document hash and first-64-token hash), read-only
import glob, hashlib, os, sys, collections
import numpy as np
for d in sys.argv[1:]:
    fs = sorted(glob.glob(f'/opt/data17/reels65/{d}/*.u16'))
    if not fs: print(d, 'no files'); continue
    f = fs[len(fs) // 2]; a = np.fromfile(f, dtype=np.uint16)[:400_000_000]
    z = np.flatnonzero(a == 0); n = len(z) - 1
    full, head = collections.Counter(), collections.Counter(); toks = 0; duptok = 0; lens = []
    for i in range(n):
        x = a[z[i] + 1:z[i + 1]]
        if not len(x): continue
        h = hashlib.md5(x.tobytes()).digest(); full[h] += 1; head[x[:64].tobytes()] += 1; lens.append(len(x))
        if full[h] > 1: duptok += len(x)
        toks += len(x)
    nd = sum(full.values())
    print(f'{d:22s} file {os.path.basename(f)} docs {nd:9d} median {int(np.median(lens)):6d} max {max(lens):8d} | exact dup docs {100 * (nd - len(full)) / nd:5.2f}% tokens {100 * duptok / toks:5.2f}% | same first-64 {100 * (nd - len(head)) / nd:5.2f}%', flush=True)
