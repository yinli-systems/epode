#!/usr/bin/env python3
"""Strict B300 GPU Numerical Gate & Micro-Benchmark for `extreme_ops.py` + SM100 FP8 Expert Wgrad."""
import json
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner')
sys.path.insert(0, '/opt/pretrain_next/code')
sys.path.insert(0, '/opt/b300-deepopt-20261120-0830/releases/final24_v3')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import extreme_ops as EO
import deepopt_qk as DQK
import deepopt_route as DR
import split_ce
import video_model_perf as VMP
import deep_gemm as dg


def max_rel(a, b):
    diff = (a.float() - b.float()).abs()
    mx = float(diff.max().item())
    denom = max(float(b.float().abs().max().item()), 1e-12)
    return {'max_abs': mx, 'rel_to_max': mx / denom}


def bench_fn(fn, warmup=6, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / iters * 1000.0, 3)


def test_router_post():
    torch.manual_seed(42)
    N, E, k, tile = 49152, 80, 2, 128
    Mp = N * k + tile * E
    alpha = 1e-4

    raw_s = torch.sigmoid(torch.randn(N, E, device='cuda', dtype=torch.float32))
    bias = torch.randn(E, device='cuda', dtype=torch.float32) * 0.05
    idx, counts, inv, src, offs = DR.route(raw_s + bias, k, tile)

    # Reference
    s_ref = raw_s.clone().detach().requires_grad_(True)
    w = s_ref.gather(-1, idx)
    w = w / w.sum(-1, keepdim=True)
    wp_ref = torch.zeros(Mp, device='cuda', dtype=torch.bfloat16).index_copy(
        0, inv, w.reshape(-1).to(torch.bfloat16)
    ).unsqueeze(-1)
    f = counts.detach() * (E / (N * k))
    P = (s_ref / s_ref.sum(-1, keepdim=True)).mean(0)
    aux_ref = alpha * (f * P).sum()

    g_wp = torch.randn_like(wp_ref)
    g_aux = torch.tensor(0.37, device='cuda', dtype=torch.float32)
    torch.autograd.backward([wp_ref, aux_ref], [g_wp, g_aux])

    # Extreme fused
    s_ext = raw_s.clone().detach().requires_grad_(True)
    wp_ext, aux_ext = EO.fused_router_post(s_ext, idx, inv, counts, Mp, E, k, alpha)
    torch.autograd.backward([wp_ext, aux_ext], [g_wp, g_aux])

    wp_cmp = max_rel(wp_ext, wp_ref)
    aux_cmp = max_rel(aux_ext, aux_ref)
    ds_cmp = max_rel(s_ext.grad, s_ref.grad)
    assert wp_cmp['max_abs'] <= 0.016 and aux_cmp['rel_to_max'] < 1e-5 and ds_cmp['rel_to_max'] < 1e-4, \
        f'Router mismatch: {wp_cmp} {aux_cmp} {ds_cmp}'

    def run_ref():
        s = raw_s.detach().requires_grad_(True)
        w = s.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
        wp = torch.zeros(Mp, device='cuda', dtype=torch.bfloat16).index_copy(0, inv, w.reshape(-1).to(torch.bfloat16)).unsqueeze(-1)
        f = counts.detach() * (E / (N * k)); P = (s / s.sum(-1, keepdim=True)).mean(0)
        aux = alpha * (f * P).sum()
        torch.autograd.backward([wp, aux], [g_wp, g_aux])

    def run_ext():
        s = raw_s.detach().requires_grad_(True)
        wp, aux = EO.fused_router_post(s, idx, inv, counts, Mp, E, k, alpha)
        torch.autograd.backward([wp, aux], [g_wp, g_aux])

    ms_ref = bench_fn(run_ref)
    ms_ext = bench_fn(run_ext)
    return {'wp': wp_cmp, 'aux': aux_cmp, 'dscores': ds_cmp, 'ms_ref': ms_ref, 'ms_ext': ms_ext, 'speedup': round(ms_ref / ms_ext, 3)}


def test_attn_post_proj():
    import keyframe_extreme_backend as KEB
    DQK.install()
    import qk_norm_rope as QK

    torch.manual_seed(123)
    B, T = 12, 4096
    N = B * T
    hq, hkv, hd = 24, 4, 128
    Dq, Dkv = hq * hd, hkv * hd
    eps = float(torch.finfo(torch.float32).eps)

    rows_np = torch.randint(1, 50000, (B, T)).numpy()
    rows_np[:, 2047] = 0
    K_dummy = type('Cfg', (), {'window': 1024})()
    import keyframe_train_take5_v4 as KT
    old_eot = KT.EOT; KT.EOT = 0
    mask_loc, _ = KEB.masks_from_cpu(rows_np, K_dummy)
    KT.EOT = old_eot

    cos = torch.randn(T, hd // 2, device='cuda', dtype=torch.float32)
    sin = torch.randn(T, hd // 2, device='cuda', dtype=torch.float32)

    # Test 2-layer chain (Layer 0 creates v1, Layer 1 consumes v1 with lam!)
    qg0 = torch.randn(B, T, 2 * Dq, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    kv0 = torch.randn(B, T, 2 * Dkv, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    qn0 = torch.ones(hd, device='cuda', dtype=torch.float32, requires_grad=True)
    kn0 = torch.ones(hd, device='cuda', dtype=torch.float32, requires_grad=True)

    qg1 = torch.randn(B, T, 2 * Dq, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    kv1 = torch.randn(B, T, 2 * Dkv, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    qn1 = torch.ones(hd, device='cuda', dtype=torch.float32, requires_grad=True)
    kn1 = torch.ones(hd, device='cuda', dtype=torch.float32, requires_grad=True)
    lam1 = torch.tensor(0.45, device='cuda', dtype=torch.float32, requires_grad=True)
    dy0 = torch.randn(B, T, Dq, device='cuda', dtype=torch.bfloat16)
    dy1 = torch.randn(B, T, Dq, device='cuda', dtype=torch.bfloat16)

    def ref_layer(qg, kv, qnw, knw, v1, lam):
        q, gate = qg.split(Dq, -1)
        k, v = kv.split(Dkv, -1)
        q, k = QK.qk_norm_rope(q.view(B, T, hq, hd), k.view(B, T, hkv, hd), qnw, knw, cos, sin, eps, False, False)
        v = v.view(B, T, hkv, hd)
        if v1 is None:
            v1_out = v
            vm = v
        else:
            v1_out = v1
            vm = torch.lerp(v.float(), v1.float(), lam)
        out = KEB.run_fa4(q.reshape(-1, hq, hd), k.reshape(-1, hkv, hd), vm.bfloat16().reshape(-1, hkv, hd), mask_loc)
        y = out.reshape(B, T, -1) * torch.sigmoid(gate)
        return y, v1_out

    with torch.autocast('cuda', dtype=torch.bfloat16):
        y0_r, v1_r = ref_layer(qg0, kv0, qn0, kn0, None, None)
        y1_r, _ = ref_layer(qg1, kv1, qn1, kn1, v1_r, lam1)
    ((y0_r * dy0).sum() + (y1_r * dy1).sum()).backward()
    ref_grads = [t.grad.clone() for t in (qg0, kv0, qn0, kn0, qg1, kv1, qn1, kn1, lam1)]
    for t in (qg0, kv0, qn0, kn0, qg1, kv1, qn1, kn1, lam1):
        t.grad = None

    with torch.autocast('cuda', dtype=torch.bfloat16):
        y0_e, v1_e = EO._FusedPostProjAttn.apply(qg0, kv0, qn0, kn0, cos, sin, None, None, mask_loc, eps, hq, hkv, hd, DQK, KEB.run_fa4)
        y1_e, _ = EO._FusedPostProjAttn.apply(qg1, kv1, qn1, kn1, cos, sin, v1_e, lam1, mask_loc, eps, hq, hkv, hd, DQK, KEB.run_fa4)
    ((y0_e * dy0).sum() + (y1_e * dy1).sum()).backward()
    ext_grads = [t.grad.clone() for t in (qg0, kv0, qn0, kn0, qg1, kv1, qn1, kn1, lam1)]

    names = ['dqg0', 'dkv0', 'dqn0', 'dkn0', 'dqg1', 'dkv1', 'dqn1', 'dkn1', 'dlam1']
    cmps = {nm: max_rel(eg, rg) for nm, eg, rg in zip(names, ext_grads, ref_grads)}
    cmps['y0'] = max_rel(y0_e, y0_r)
    cmps['y1'] = max_rel(y1_e, y1_r)

    def bench_ref():
        for t in (qg1, kv1, qn1, kn1, lam1): t.grad = None
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y, _ = ref_layer(qg1, kv1, qn1, kn1, v1_r.detach(), lam1)
        (y * dy1).sum().backward()

    def bench_ext():
        for t in (qg1, kv1, qn1, kn1, lam1): t.grad = None
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y, _ = EO._FusedPostProjAttn.apply(qg1, kv1, qn1, kn1, cos, sin, v1_r.detach(), lam1, mask_loc, eps, hq, hkv, hd, DQK, KEB.run_fa4)
        (y * dy1).sum().backward()

    ms_ref = bench_fn(bench_ref, warmup=5, iters=15)
    ms_ext = bench_fn(bench_ext, warmup=5, iters=15)
    return {'numerics': cmps, 'ms_ref_1layer': ms_ref, 'ms_ext_1layer': ms_ext, 'saved_ms_per_26layers_22micro': round((ms_ref - ms_ext) * 26 * 11, 1)}


def test_head_ce_fuse():
    from functools import partial
    ce_fn = partial(split_ce.softcap_loss_grad_inplace, tile=4096, num_warps=4)
    import video_model_ce_triton
    video_model_ce_triton.softcap_loss_grad_inplace = ce_fn
    VMP.CE_V2['on'] = True

    torch.manual_seed(99)
    B, T, D, V = 12, 4096, 3072, 65536
    N = B * T
    weight_micro = 12.0 / 256.0
    global_scale = weight_micro / N  # 1 / 1,048,576

    x0 = torch.randn(B, T, D, device='cuda', dtype=torch.bfloat16)
    norm_ref = nn.RMSNorm(D, device='cuda', dtype=torch.float32)
    head_w_ref = nn.Parameter(torch.randn(V, D, device='cuda', dtype=torch.float32) * 0.02)
    head_w_ref.grad = torch.zeros_like(head_w_ref)
    targets = torch.randint(0, V, (N,), device='cuda', dtype=torch.int64)

    # Reference path
    VMP._WCACHE.clear()
    xr = x0.clone().detach().requires_grad_(True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        xn = norm_ref(xr).reshape(-1, D)
        loss_r = VMP.linear_ce(xn, head_w_ref, targets, 30.0, 32768, True) / N
    (loss_r * weight_micro).backward()
    dx_r = xr.grad.clone()
    dnw_r = norm_ref.weight.grad.clone()
    dhw_r = head_w_ref.grad.clone()

    # Extreme path
    VMP._WCACHE.clear()
    xe = x0.clone().detach().requires_grad_(True)
    norm_w_ext = nn.Parameter(norm_ref.weight.detach().clone())
    head_w_ext = nn.Parameter(head_w_ref.detach().clone())
    head_w_ext.grad = torch.zeros_like(head_w_ext)
    EO.HEAD_LOSS_SCALE[0] = global_scale
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss_e = EO._FusedFinalNormLinearCE3.apply(
            xe, norm_w_ext, head_w_ext, targets, 30.0, 32768, 2048, VMP.cached_bf16, ce_fn
        )
    (loss_e * weight_micro).backward()

    loss_cmp = max_rel(loss_e, loss_r)
    dx_cmp = max_rel(xe.grad, dx_r)
    dnw_cmp = max_rel(norm_w_ext.grad, dnw_r)
    dhw_cmp = max_rel(head_w_ext.grad, dhw_r)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    def run_ref():
        xr.grad = None; norm_ref.weight.grad = None; head_w_ref.grad.zero_()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            xn = norm_ref(xr).reshape(-1, D)
            l = VMP.linear_ce(xn, head_w_ref, targets, 30.0, 32768, True) / N
        (l * weight_micro).backward()
    ms_ref = bench_fn(run_ref, warmup=3, iters=10)
    mem_ref_gib = round(torch.cuda.max_memory_allocated() / 2**30, 3)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    def run_ext():
        xe.grad = None; norm_w_ext.grad = None; head_w_ext.grad.zero_()
        EO.HEAD_LOSS_SCALE[0] = global_scale
        with torch.autocast('cuda', dtype=torch.bfloat16):
            l = EO._FusedFinalNormLinearCE3.apply(
                xe, norm_w_ext, head_w_ext, targets, 30.0, 32768, 2048, VMP.cached_bf16, ce_fn
            )
        (l * weight_micro).backward()
    ms_ext = bench_fn(run_ext, warmup=3, iters=10)
    mem_ext_gib = round(torch.cuda.max_memory_allocated() / 2**30, 3)

    return {
        'loss': loss_cmp, 'dx': dx_cmp, 'dnorm_w': dnw_cmp, 'dhead_w': dhw_cmp,
        'ms_ref': ms_ref, 'ms_ext': ms_ext,
        'saved_ms_per_11micro': round((ms_ref - ms_ext) * 11, 1),
        'peak_gib_ref': mem_ref_gib, 'peak_gib_ext': mem_ext_gib,
        'vram_saved_gib': round(mem_ref_gib - mem_ext_gib, 3),
    }


def test_dg_fp8_k_grouped_wgrad():
    """Test SM100 DeepGEMM `k_grouped_fp8_gemm_tn_contiguous` (gran_k=32 & 128) vs `k_grouped_bf16_gemm_tn_contiguous`."""
    torch.manual_seed(7)
    E, m, n = 80, 1536, 3072
    ks = [128 * ((i % 7) + 8) for i in range(E)]  # sum_k ~ 110,080 (exact Shape-C micro=12 scale!)
    Mp = sum(ks)
    offs = torch.tensor(ks, device='cuda', dtype=torch.int32).cumsum(0, dtype=torch.int32)
    a_bf16 = torch.randn(Mp, m, device='cuda', dtype=torch.bfloat16) * 0.1
    b_bf16 = torch.randn(Mp, n, device='cuda', dtype=torch.bfloat16) * 0.1

    d_bf16 = torch.zeros((E, m, n), device='cuda', dtype=torch.float32)
    dg.k_grouped_bf16_gemm_tn_contiguous(a_bf16, b_bf16, d_bf16, None, offs, d_bf16, use_psum_layout=True)

    ms_bf16 = bench_fn(lambda: dg.k_grouped_bf16_gemm_tn_contiguous(a_bf16, b_bf16, d_bf16, None, offs, d_bf16, use_psum_layout=True))

    res = {'ms_bf16_w13': ms_bf16}
    for gran_k in (128, 32):
        # Column-wise 1xgran_k along K (= axis 0 of [Mp, m]): reshape [Mp // gran_k, gran_k, m]
        def cast_col_fp8(x, gk):
            xv = x.view(Mp // gk, gk, x.size(1)).float()
            sf = (xv.abs().amax(dim=1) / 448.0).clamp_min(1e-12).contiguous()
            xf = (xv / sf.unsqueeze(1)).to(torch.float8_e4m3fn).view_as(x)
            return xf, sf

        af, sfa = cast_col_fp8(a_bf16, gran_k)
        bf, sfb = cast_col_fp8(b_bf16, gran_k)
        d_fp8 = torch.zeros((E, m, n), device='cuda', dtype=torch.float32)
        dg.set_mk_alignment_for_contiguous_layout(128)
        dg.k_grouped_fp8_gemm_tn_contiguous((af, sfa), (bf, sfb), d_fp8, None, offs, d_fp8, recipe=(1, 1, gran_k), use_psum_layout=True)

        cos = float(F.cosine_similarity(d_fp8.flatten(), d_bf16.flatten(), dim=0).item())
        rel_l2 = float(((d_fp8 - d_bf16).norm() / d_bf16.norm()).item())
        ms_gemm_only = bench_fn(lambda: dg.k_grouped_fp8_gemm_tn_contiguous((af, sfa), (bf, sfb), d_fp8, None, offs, d_fp8, recipe=(1, 1, gran_k), use_psum_layout=True))
        res[f'fp8_gran{gran_k}'] = {'cosine_vs_bf16': round(cos, 6), 'rel_l2_vs_bf16': round(rel_l2, 6), 'ms_gemm_only': ms_gemm_only}
    return res


def main():
    out = {
        'router_post': test_router_post(),
        'attn_post_proj': test_attn_post_proj(),
        'head_ce_fuse': test_head_ce_fuse(),
    }
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
