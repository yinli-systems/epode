#!/usr/bin/env python3
"""Newton-Schulz accuracy on REAL momentum buffers of the running 7B (from a checkpoint's NorMuon state):
K.newton_schulz (bf16, scalings as separate bf16 passes) and kf17_opt.newton_schulz17 (scalings folded into the GEMMs)
against the same iteration in fp32 without TF32. usage: ns17_check.py <ckpt> [--mem-frac 0.08]"""
import argparse, json, sys, time
import torch
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import keyframe_train_take5_v4 as K, kf12_model as KF
from kf17_opt import newton_schulz17
ap = argparse.ArgumentParser(); ap.add_argument('ckpt'); ap.add_argument('--mem-frac', type=float, default=0.08); a = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(a.mem_frac)
KF.compile_muon()


def ns_ref(G, steps=5):
    a_, b_, c_ = 3.4445, -4.7750, 2.0315
    X = G.float(); tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a_ * X + (b_ * A + c_ * A @ A) @ X
    return X.mT if tr else X


sd = torch.load(a.ckpt, map_location='cpu', weights_only=False, mmap=True)
states = sd['om']['state']
seen = {}
for i in sorted(states):
    buf = states[i]['buf']; v = states[i]['v']
    key = (tuple(buf.shape), tuple(v.shape))
    seen.setdefault(key, []).append(i)
print('distinct (buf shape, v shape):', {str(k): len(v) for k, v in seen.items()}, flush=True)
rel = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item()
for key, idx in seen.items():
    for i in (idx[0], idx[len(idx) // 2], idx[-1]):
        buf = states[i]['buf'].cuda().bfloat16(); v = states[i]['v']
        u = buf.reshape(v.shape[0], v.shape[1], -1)
        torch.backends.cuda.matmul.allow_tf32 = False
        ref = ns_ref(u)
        torch.backends.cuda.matmul.allow_tf32 = True
        old, new = K.newton_schulz(u), newton_schulz17(u)
        cos = lambda x: torch.nn.functional.cosine_similarity(x.float().flatten(1), ref.flatten(1), dim=1).mean().item()
        print('NS17', json.dumps(dict(state=i, shape=list(u.shape), err_old=round(rel(old, ref), 5), err_new=round(rel(new, ref), 5), old_vs_new=round(rel(new, old), 5),
                                      cos_old=round(cos(old), 6), cos_new=round(cos(new), 6), finite=bool(torch.isfinite(new.float()).all()))), flush=True)
        del buf, u, ref, old, new
print('NS17_CHECK_DONE', flush=True)
