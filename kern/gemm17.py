#!/usr/bin/env python3
"""GEMM ceiling and MoE expert-GEMM options on one B300, at the 7B run's exact shapes (run on a free GPU).

  1. cuBLAS bf16 ceiling: large square GEMMs and the dense shapes of the 7B (attention projections, shared experts,
     dense FFN, 65K head), TFLOP/s and SM clock under load
  2. torch._grouped_mm (CUTLASS) for the expert GEMMs: forward w13 (K=2048 -> 2048) and w2 (K=1024 -> 2048), data
     gradients, weight gradients; realistic expert loads (E=44, top-4, 65536 tokens per micro-batch, load CV ~0.1)
  3. bf16 port of our Triton TMA persistent grouped GEMM (kern/fp8_grouped.py), tile sweep, checked against
     torch; and its weight-gradient form that accumulates straight into the fp32 master grad (no bf16 dW + add pass)
usage: gemm17.py [--out gemm17.json]
"""
import argparse, json, os, subprocess, sys, time
import torch, triton
import triton.language as tl

E, TOPK, TOK, D, FF = 44, 4, 65536, 2048, 1024
TILE = 128


def _alloc(size, align, stream):
    return torch.empty(size, device='cuda', dtype=torch.int8)


triton.set_allocator(_alloc)
SMS = torch.cuda.get_device_properties(0).multi_processor_count


def timeit(fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize(); ts.append(a.elapsed_time(b) / 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def clock():
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit', '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
        return q.stdout.strip()
    except Exception as e:
        return str(e)


# ---------------------------------------------------------------- Triton bf16 grouped GEMMs (port of fp8_grouped)
@triton.jit
def _gmm_fwd(A, B, Cc, tile_e, M, N, K, E_N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NUM_SMS: tl.constexpr):
    ad = tl.make_tensor_descriptor(A, shape=[M, K], strides=[K, 1], block_shape=[BM, BK])
    bd = tl.make_tensor_descriptor(B, shape=[E_N, K], strides=[K, 1], block_shape=[BN, BK])
    cd = tl.make_tensor_descriptor(Cc, shape=[M, N], strides=[N, 1], block_shape=[BM, BN])
    tm = M // BM; tn = tl.cdiv(N, BN); kt = tl.cdiv(K, BK)
    for t in tl.range(tl.program_id(0), tm * tn, NUM_SMS, flatten=True, warp_specialize=True):
        pn = t % tn; pm = t // tn
        e = tl.load(tile_e + pm)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(kt):
            x = ad.load([pm * BM, k * BK]); w = bd.load([e * N + pn * BN, k * BK])
            acc = tl.dot(x, w.T, acc)
        cd.store([pm * BM, pn * BN], acc.to(tl.bfloat16))


def gmm_fwd(a, b, tile_e, BM=128, BN=256, BK=64, stages=3, warps=8):
    """a (M, K) bf16 with rows grouped by expert and groups padded to 128; b (E, N, K) bf16 -> (M, N) bf16."""
    M, K = a.shape; Ee, N, _ = b.shape
    c = torch.empty(M, N, device=a.device, dtype=torch.bfloat16)
    triton.set_allocator(_alloc)
    grid = (min(SMS, (M // BM) * triton.cdiv(N, BN)),)
    _gmm_fwd[grid](a, b.view(Ee * N, K), c, tile_e, M, N, K, Ee * N, BM=BM, BN=BN, BK=BK, NUM_SMS=SMS, num_stages=stages, num_warps=warps)
    return c


@triton.jit
def _gmm_wgrad(GT, XT, O, offs, M, N, K, E, BN: tl.constexpr, BK: tl.constexpr, BR: tl.constexpr, NUM_SMS: tl.constexpr):
    gd = tl.make_tensor_descriptor(GT, shape=[N, M], strides=[M, 1], block_shape=[BN, BR])
    xd = tl.make_tensor_descriptor(XT, shape=[K, M], strides=[M, 1], block_shape=[BK, BR])
    od = tl.make_tensor_descriptor(O, shape=[E * N, K], strides=[K, 1], block_shape=[BN, BK])
    tn = tl.cdiv(N, BN); tk = tl.cdiv(K, BK)
    for t in tl.range(tl.program_id(0), E * tn * tk, NUM_SMS):
        e = t // (tn * tk); r = t % (tn * tk); pn = r // tk; pk = r % tk
        start = tl.where(e == 0, 0, tl.load(offs + e - 1, mask=e > 0, other=0)); end = tl.load(offs + e)
        acc = tl.zeros((BN, BK), dtype=tl.float32)
        for m0 in range(start, end, BR):
            g = gd.load([pn * BN, m0]); x = xd.load([pk * BK, m0])
            acc = tl.dot(g, x.T, acc)
        old = od.load([e * N + pn * BN, pk * BK])
        od.store([e * N + pn * BN, pk * BK], old + acc)


def gmm_wgrad_acc_(out, gt, xt, offs, BN=128, BK=128, BR=64, stages=4, warps=8):
    """out (E, N, K) fp32 += per expert gt[:, rows_e] @ xt[:, rows_e]^T; gt (N, M) bf16, xt (K, M) bf16."""
    Ee, N, K = out.shape; M = gt.shape[1]
    triton.set_allocator(_alloc)
    grid = (min(SMS, Ee * triton.cdiv(N, BN) * triton.cdiv(K, BK)),)
    _gmm_wgrad[grid](gt, xt, out.view(Ee * N, K), offs, M, N, K, Ee, BN=BN, BK=BK, BR=BR, NUM_SMS=SMS, num_stages=stages, num_warps=warps)
    return out


# ---------------------------------------------------------------- shapes
def expert_rows(pad, seed=0):
    g = torch.Generator().manual_seed(seed)
    load = torch.distributions.Dirichlet(torch.full((E,), 100.0)).sample()            # load CV ~0.1, as in the run
    n = (load * TOK * TOPK).round().long(); n[-1] += TOK * TOPK - n.sum()
    padded = ((n + pad - 1) // pad * pad).clamp(min=pad)
    return n, padded


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='gemm17.json'); a = ap.parse_args()
    torch.manual_seed(0); dev = 'cuda'; res = dict(gpu=torch.cuda.get_device_name(), sms=SMS)
    # 1. cuBLAS ceiling
    dense = {}
    for m, k, n, name in [(4096,) * 3 + ('square 4096',), (8192,) * 3 + ('square 8192',), (16384,) * 3 + ('square 16384',),
                          (TOK, D, 2 * 16 * 128 + 2 * 4 * 128, 'qkv-gate proj'), (TOK, D, 2048, 'square-ish 65536x2048x2048'),
                          (TOK, 2048, 2 * 2048, 'shared w13'), (TOK, 2048, 2 * 6144, 'dense w13'), (TOK, 6144, 2048, 'dense w2'), (TOK, D, 65536, '65K head')]:
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16); w = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
        t = timeit(lambda: x @ w.t())
        dense[name] = dict(m=m, k=k, n=n, ms=round(t * 1e3, 3), tflops=round(2 * m * k * n / t / 1e12, 1))
        print('DENSE', name, dense[name], flush=True)
        del x, w
    res['dense'] = dense; res['clock_under_load'] = clock(); print('CLOCK', res['clock_under_load'], flush=True)
    # 2. torch._grouped_mm (CUTLASS), groups padded to 16 as in the trainer (moe14)
    n_rows, p16 = expert_rows(16); M16 = int(p16.sum()); offs16 = p16.cumsum(0).to(torch.int32).to(dev)
    flops_fwd13 = 2 * TOK * TOPK * D * 2 * FF; flops_fwd2 = 2 * TOK * TOPK * FF * D
    x = torch.randn(M16, D, device=dev, dtype=torch.bfloat16); w13 = torch.randn(E, 2 * FF, D, device=dev, dtype=torch.bfloat16)
    h = torch.randn(M16, FF, device=dev, dtype=torch.bfloat16); w2 = torch.randn(E, D, FF, device=dev, dtype=torch.bfloat16)
    gy = torch.randn(M16, D, device=dev, dtype=torch.bfloat16); gh = torch.randn(M16, 2 * FF, device=dev, dtype=torch.bfloat16)
    tg = {}
    tg['fwd w13'] = timeit(lambda: torch._grouped_mm(x, w13.transpose(-2, -1), offs=offs16)), flops_fwd13
    tg['fwd w2'] = timeit(lambda: torch._grouped_mm(h, w2.transpose(-2, -1), offs=offs16)), flops_fwd2
    tg['dgrad w13'] = timeit(lambda: torch._grouped_mm(gh, w13, offs=offs16)), flops_fwd13
    tg['dgrad w2'] = timeit(lambda: torch._grouped_mm(gy, w2, offs=offs16)), flops_fwd2
    tg['wgrad w13'] = timeit(lambda: torch._grouped_mm(gh.t().contiguous(), x, offs=offs16)), flops_fwd13
    tg['wgrad w2'] = timeit(lambda: torch._grouped_mm(gy.t().contiguous(), h, offs=offs16)), flops_fwd2
    res['torch_grouped'] = {k: dict(ms=round(t * 1e3, 3), tflops=round(f / t / 1e12, 1)) for k, (t, f) in tg.items()}
    for k, v in res['torch_grouped'].items():
        print('TORCH_GROUPED', k, v, flush=True)
    tot_torch = sum(t for t, _ in tg.values())
    # 3. Triton bf16 grouped GEMM, groups padded to 128
    _, p128 = expert_rows(TILE); M128 = int(p128.sum()); offs128 = p128.cumsum(0).to(torch.int32).to(dev)
    starts = torch.arange(0, M128, TILE, device=dev, dtype=torch.int32); tile_e = torch.searchsorted(offs128, starts, right=True).to(torch.int32)
    xa = torch.randn(M128, D, device=dev, dtype=torch.bfloat16); ha = torch.randn(M128, FF, device=dev, dtype=torch.bfloat16)
    ref = torch._grouped_mm(xa, w13.transpose(-2, -1), offs=offs128).float()
    best = {}
    for name, A_, B_, flops in [('fwd w13', xa, w13, flops_fwd13), ('fwd w2', ha, w2, flops_fwd2)]:
        cand = []
        for BN in (128, 256):
            for BK in (64, 128):
                for stages in (3, 4):
                    for warps in (4, 8):
                        try:
                            t = timeit(lambda: gmm_fwd(A_, B_, tile_e, 128, BN, BK, stages, warps), n=10, warm=3)
                            cand.append((t, dict(BN=BN, BK=BK, stages=stages, warps=warps)))
                        except Exception as e:
                            cand.append((1e9, dict(BN=BN, BK=BK, stages=stages, warps=warps, error=type(e).__name__)))
        cand.sort(key=lambda c: c[0]); t, cfg = cand[0]
        best[name] = dict(ms=round(t * 1e3, 3), tflops=round(flops / t / 1e12, 1), cfg=cfg)
        print('TRITON_GROUPED', name, best[name], flush=True)
    c = gmm_fwd(xa, w13, tile_e, 128, best['fwd w13']['cfg']['BN'], best['fwd w13']['cfg']['BK'], best['fwd w13']['cfg']['stages'], best['fwd w13']['cfg']['warps']).float()
    best['fwd_check_rel_err'] = round(((c - ref).norm() / ref.norm()).item(), 5)
    out = torch.zeros(E, 2 * FF, D, device=dev, dtype=torch.float32); gt = gh[:M128].t().contiguous() if gh.shape[0] >= M128 else torch.randn(2 * FF, M128, device=dev, dtype=torch.bfloat16)
    xt = xa.t().contiguous()
    t_acc = timeit(lambda: gmm_wgrad_acc_(out, gt, xt, offs128), n=10, warm=3)
    out.zero_(); gmm_wgrad_acc_(out, gt, xt, offs128)
    refw = torch._grouped_mm(gt, xa, offs=offs128).float()
    best['wgrad w13 acc fp32'] = dict(ms=round(t_acc * 1e3, 3), tflops=round(flops_fwd13 / t_acc / 1e12, 1),
                                      check_rel_err=round(((out - refw).norm() / refw.norm()).item(), 5))
    print('TRITON_WGRAD_ACC', best['wgrad w13 acc fp32'], flush=True)
    res['triton_grouped'] = best
    res['summary'] = dict(torch_grouped_total_ms_per_layer_micro=round(tot_torch * 1e3, 3), clock=clock())
    json.dump(res, open(a.out, 'w'), indent=1)
    print('GEMM17_DONE', flush=True)


if __name__ == '__main__':
    main()
