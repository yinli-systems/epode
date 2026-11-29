#!/usr/bin/env python3
"""epic15a19: measured mean attended keys per query under document masking (EOT=0 boundaries) for 4096-token rows,
local window 1024 vs global. Used for model FLOPs/token (attention term) in MFU. usage: attn_ctx_stats.py FILE.u16 [rows]"""
import numpy as np, sys, json
f = sys.argv[1]; rows = int(sys.argv[2]) if len(sys.argv) > 2 else 2000; T = 4096; Wn = 1024
a = np.memmap(f, dtype=np.uint16, mode='r')
n = min(rows, len(a) // T); rng = np.random.default_rng(0); idx = rng.choice(len(a) // T, n, replace=False)
loc = glob = 0.0; docs = []
for i in idx:
    r = np.asarray(a[i * T:(i + 1) * T]); e = np.flatnonzero(r == 0)
    starts = np.unique(np.concatenate(([0], e))); ends = np.concatenate((starts[1:], [T]))
    for s, t in zip(starts, ends):
        L = int(t - s); docs.append(L); p = np.arange(1, L + 1)
        loc += np.minimum(p, Wn).sum(); glob += p.sum()
tok = n * T
print(json.dumps(dict(file=f, rows=int(n), mean_doc_tokens=float(np.mean(docs)), median_doc_tokens=float(np.median(docs)),
                      ctx_local=loc / tok, ctx_global=glob / tok, ctx_local_nomask=float(np.minimum(np.arange(1, T + 1), Wn).mean()),
                      ctx_global_nomask=(T + 1) / 2)))
