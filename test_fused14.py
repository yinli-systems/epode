#!/usr/bin/env python3
"""Fused SwiGLU (moe14.install) against the original block: same weights and input, compiled like training.

Checks output and every parameter gradient of one MoE block (1B config A) and times compiled forward+backward.
usage: test_fused14.py [cfg.json] [batch]
"""
import copy, json, sys, time
import numpy as np, torch
import keyframe_train_take5_v4 as K
import keyframe_extreme_backend as backend
import kf12_model as KF                       # EOT 0 masks, as in training

cfg = sys.argv[1] if len(sys.argv) > 1 else '/opt/keyframe-v12-20261106/kf14_A_cfg.json'
B = int(sys.argv[2]) if len(sys.argv) > 2 else 4
MODE = sys.argv[3] if len(sys.argv) > 3 else 'swiglu'   # swiglu (moe14) | quack (moe_quack14) | both


def build(c, seed):
    torch.manual_seed(seed)
    blk = K.Block(c, 2).cuda()
    with torch.no_grad():
        for n, p in blk.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, .02)
        blk.attn.wo.weight.normal_(0, .02); blk.ffn.w2.normal_(0, .02); blk.ffn.shared.w2.weight.normal_(0, .02)
    return blk


def step(blk, x, cos, sin, mask):
    for p in blk.parameters():
        p.grad = None
    xx = x.clone().requires_grad_(True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y, _, aux = blk(xx, cos, sin, mask, None)
    (y.float().square().mean() + aux).backward()
    return y.detach(), xx.grad.detach(), {n: p.grad.detach().clone() for n, p in blk.named_parameters() if p.grad is not None}


def timed(blk, x, cos, sin, mask, n=10):
    for _ in range(3):
        step(blk, x, cos, sin, mask)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n):
        step(blk, x, cos, sin, mask)
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3


def main():
    backend.configure_performance(True); backend.enable_fa4()
    c = K.Cfg()
    for k, v in json.load(open(cfg)).items():
        setattr(c, k, v)
    rows = np.random.default_rng(0).integers(3, c.vocab, size=(B, c.seq))
    rows[:, ::700] = 0
    mask = backend.masks_from_cpu(rows, c)[0]
    model_rope = K.rope_cache(c)
    cos, sin = (t.cuda() for t in model_rope)
    x = torch.randn(B, c.seq, c.d, device='cuda')
    ref = build(c, 1); ref.compile(dynamic=False)
    yr, dxr, gr = step(ref, x, cos, sin, mask); tr = timed(ref, x, cos, sin, mask)
    if MODE in ('swiglu', 'both'):
        import moe14
        moe14.install()
    if MODE in ('quack', 'both'):
        import moe_quack14
        moe_quack14.install()
    print('mode', MODE)
    torch._dynamo.reset()
    new = build(c, 1); new.compile(dynamic=False)
    yn, dxn, gn = step(new, x, cos, sin, mask); tn = timed(new, x, cos, sin, mask)
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30)).item()
    worst = max(gr, key=lambda n: rel(gn[n], gr[n]))
    print(f'rel err out {rel(yn, yr):.2e}  dx {rel(dxn, dxr):.2e}  worst param grad {worst} {rel(gn[worst], gr[worst]):.2e}')
    for n in ('ffn.w13', 'ffn.w2', 'ffn.router', 'ffn.shared.w13.weight', 'attn.wqg.weight'):
        print(f'  {n:24s} {rel(gn[n], gr[n]):.2e}')
    print(f'B {B} x {c.seq} tokens  original {tr:.2f} ms  fused {tn:.2f} ms  speedup {tr / tn:.3f}x')


if __name__ == '__main__':
    main()
