#!/usr/bin/env python3
"""Measured tok/s and MFU of candidate 7B expert shapes on one GPU, before committing to a multi-day run.

Builds the model exactly as train_text13.py does (Model12, ScaledEmbedding, per-block torch.compile, K.Shadow bf16
weights, FA4 varlen attention, optional KF_FUSED_SWIGLU / KF_BF16_RESID / KF_PDL / KF_COMPILE_MODE), but with a
shallow proxy depth (--layers, default 6: 1 dense + 5 MoE) so each shape compiles and runs in a few minutes. Times
forward+backward on synthetic documents (EOT every ~1500 tokens); the optimizer is ~2% of a step (measured on E06)
and is left out. MFU uses the proxy's own FLOPs (6 x active params incl. head + attention), so shapes compare fairly.
Also checks the full-depth model's memory by building it and running one micro-batch (--full-memory).
usage: bench_moe7b.py --cfg kf7b_cfg.json [--shapes 44x1024x4,32x1408x4,64x704x6,88x512x8] [--micro 8] [--steps 12]
       [--layers 6] [--full-memory] [--peak 2.25e15] --out bench7b.json
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kf12_model as KF                     # sets K.EOT = 0 for our 49K tokenizer
import keyframe_train_take5_v4 as K
import keyframe_extreme_backend as backend
from plan7b import report, attn_flops_per_token


def build(cfg):
    c = K.Cfg()
    for k, v in cfg.items():
        setattr(c, k, v)
    m = KF.Model12(c); m.init_weights(1234); m = m.cuda()
    with torch.no_grad():
        for i, b in enumerate(m.blocks, 1):
            b.n1.weight.fill_(i ** -.5); b.n2.weight.fill_(i ** -.5)
    m.emb = KF.ScaledEmbedding(m.emb, c.d ** .5)
    if os.environ.get('KF_BF16_RESID'):
        f = m.emb.forward; m.emb.forward = lambda ids: f(ids).bfloat16()
    for b in m.blocks:
        b.compile(dynamic=False, mode=os.environ.get('KF_COMPILE_MODE') or None)
    return m, c


def batch(c, micro, rng):
    rows = rng.integers(3, c.vocab, size=(micro, c.seq + 1), dtype=np.int64)
    for i in range(micro):                    # documents of ~1500 tokens, like the real reels
        rows[i, rng.integers(0, c.seq, size=c.seq // 1500 + 1)] = 0
        rows[i, 0] = 0
    rr = torch.from_numpy(rows)
    return rr[:, :-1].cuda(), rr[:, 1:].cuda(), backend.masks_from_cpu(rows[:, :-1], c)


def run(cfg, micro, steps, peak):
    torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
    model, c = build(cfg); shadow = K.Shadow(model); rng = np.random.default_rng(0)
    moes = [b.ffn for b in model.blocks if b.is_moe]
    data = [batch(c, micro, rng) for _ in range(4)]
    times = []
    with shadow.on(train=True):
        for s in range(steps):
            x, y, mk = data[s % 4]
            torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, aux = model(x, y, mk)
            (loss + aux).backward()
            torch.cuda.synchronize(); times.append(time.time() - t0)
            model.zero_grad(set_to_none=True)
            for m in moes:
                m.load.zero_()
    dt = float(np.median(times[3:]))             # first steps include compilation
    tok = micro * c.seq / dt
    r = report(cfg); fpt = 6 * r['active_with_head'] + attn_flops_per_token(cfg)
    out = dict(tok_s=round(tok), mfu=round(tok * fpt / peak, 4), step_s=round(dt, 4), peak_gib=round(torch.cuda.max_memory_reserved() / 2**30, 1),
               loss=round(float(loss), 3))
    del model, shadow, data; torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True); ap.add_argument('--shapes', default='44x1024x4,32x1408x4,64x704x6,88x512x8')
    ap.add_argument('--micro', type=int, default=8); ap.add_argument('--steps', type=int, default=12)
    ap.add_argument('--layers', type=int, default=6); ap.add_argument('--peak', type=float, default=2.25e15)
    ap.add_argument('--full-memory', action='store_true'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True; torch._dynamo.config.recompile_limit = 64
    backend.configure_performance(True); backend.enable_fa4(); KF.compile_muon()
    if os.environ.get('KF_FUSED_SWIGLU'):
        import moe14
        moe14.install()
    if os.environ.get('KF_PERF17'):
        import perf17
        perf17.install()
    base = json.load(open(a.cfg)); res = dict(env={k: v for k, v in os.environ.items() if k.startswith('KF_')}, micro=a.micro, shapes={})
    for sh in a.shapes.split(','):
        n, ff, k = map(int, sh.split('x'))
        cfg = dict(base, n_exp=n, exp_ff=ff, top_k=k, n_layer=a.layers, global_every=min(base['global_every'], a.layers))
        try:
            r = run(cfg, a.micro, a.steps, a.peak)
        except Exception as e:
            r = dict(error=f'{type(e).__name__}: {str(e)[:200]}'); torch.cuda.empty_cache()
        full = report(dict(base, n_exp=n, exp_ff=ff, top_k=k))
        r.update(total_full_b=round(full['total'] / 1e9, 2), active_full_b=round(full['active_with_head'] / 1e9, 2))
        res['shapes'][sh] = r
        print('SHAPE', sh, json.dumps(r), flush=True)
        json.dump(res, open(a.out, 'w'), indent=1)
    if a.full_memory:                               # the real depth: does it fit, and how fast is one micro-batch
        try:
            res['full_depth'] = run(base, a.micro, 6, a.peak)
        except Exception as e:
            res['full_depth'] = dict(error=f'{type(e).__name__}: {str(e)[:200]}')
        print('FULL', json.dumps(res['full_depth']), flush=True)
        json.dump(res, open(a.out, 'w'), indent=1)
    print('BENCH7B_DONE', flush=True)


if __name__ == '__main__':
    main()
