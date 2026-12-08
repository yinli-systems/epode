#!/usr/bin/env python3
"""Split a reel domain (documents separated by id 0) into two halves by the parity of each document's hash, so the two
7B workers never train on the same document. usage: split20.py SRC_DOMAIN_DIR OUT_ROOT   -> OUT_ROOT/w0/<name>, OUT_ROOT/w1/<name>"""
import glob, hashlib, os, sys
import numpy as np
src, out = sys.argv[1].rstrip('/'), sys.argv[2]; name = os.path.basename(src); tot = [0, 0, 0, 0]
for f in sorted(glob.glob(src + '/*.u16')):
    a = np.fromfile(f, dtype=np.uint16); z = np.flatnonzero(a == 0); parts = ([], [])
    for i in range(len(z)):
        d = a[z[i] + 1:(z[i + 1] if i + 1 < len(z) else len(a))]
        if len(d):
            k = hashlib.md5(d.tobytes()).digest()[0] & 1; parts[k].append(np.concatenate([[0], d]).astype(np.uint16)); tot[k] += len(d); tot[2 + k] += 1
    for k in (0, 1):
        os.makedirs(f'{out}/w{k}/{name}', exist_ok=True)
        if parts[k]: np.concatenate(parts[k] + [np.zeros(1, np.uint16)]).tofile(f'{out}/w{k}/{name}/{os.path.basename(f)}')
print('SPLIT20', name, dict(w0_tokens=tot[0], w1_tokens=tot[1], w0_docs=tot[2], w1_docs=tot[3]))
