#!/usr/bin/env python3
"""Two real pods, real size: run a few exchange rounds and check both workers land on the same weights.

usage: test_outer_sync.py <shared_dir> <worker> [params] [rounds]
"""
import hashlib, sys, tempfile
import torch
from outer_sync import OuterSync

shared, worker = sys.argv[1], int(sys.argv[2])
n = int(float(sys.argv[3])) if len(sys.argv) > 3 else 627_000_000
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
torch.manual_seed(1 + worker)      # different on purpose: workers must still end up identical
w = torch.nn.Parameter(torch.randn(n))
o = OuterSync([w], [], shared, worker, 2, 1, emit=lambda d: print(d, flush=True), state_dir=tempfile.mkdtemp())
g = torch.Generator().manual_seed(100 + worker)
for r in range(rounds):
    w.data.add_(torch.randn(n, generator=g) * 1e-3)
    o.sync(r)
if o.saver:
    o.saver.join()
print('FINAL', hashlib.sha256(w.detach().numpy().tobytes()).hexdigest()[:16], flush=True)
