"""Expert weight gradients accumulated in place into the fp32 master gradient with DeepGEMM (te-venv + deps/dg_env.sh).

Replaces, in moe_fp8.FP8Experts.backward (also the fallback of fp8_bwd_recompute for the flagship shapes),
    dw = torch._grouped_mm(G^T, X, offs)       # BF16 output, then Shadow's hook adds it into the fp32 master grad
with
    deep_gemm.k_grouped_bf16_gemm_tn_contiguous(G, X, master.grad, None, offs, master.grad, use_psum_layout=True)
BF16 inputs, fp32 accumulation straight into the fp32 master gradient: no bf16 rounding of dW (more accurate: 3.9e-6 vs
1.7e-3 relative error against fp64, bench/deepgemm_wgrad_bench.py) and no separate add pass; 1.69-1.76x faster on the
flagship expert shapes. The group layout is moe_fp8's cumulative padded offsets on the GPU (psum layout): no host sync;
padded rows carry zero gradient (gate weight 0), exactly as in the original grouped GEMM.
Autograd receives None for the two expert weights, so the Shadow hook does not add them a second time.
Everything else in the backward is the original code, line for line.
"""
import torch

import moe_fp8 as M
import deep_gemm as dg

_MASTER = {}            # id(bf16 working copy of an expert weight) -> fp32 master Parameter


def _acc(a, b, w, offs):
    master = _MASTER.get(id(w))
    if master is None or master.grad is None:
        return False
    g = master.grad
    dg.k_grouped_bf16_gemm_tn_contiguous(a.contiguous(), b.contiguous(), g, None, offs, g, use_psum_layout=True)
    return True


def backward(ctx, gy):
    x_saved, h, wp, w13, w2, src, inv_p, offs, tile_e = ctx.saved_tensors; k, N = ctx.k, ctx.N
    do, doq, sdo = M.gather_quant(gy.contiguous().to(torch.bfloat16), src)
    _, _, q2t, s2t = M._qw(w2); _, _, q13t, s13t = M._qw(w13)
    dy = M.gmm_fwd(doq, sdo, q2t, s2t, tile_e)
    del doq, sdo
    y = M.gated_swiglu(h, wp)
    dw2 = None if _acc(do, y, w2, offs) else torch._grouped_mm(do.t(), y, offs=offs)      # (E, d, F)
    del do, y
    dh, dhq, sdh, dwp = M.swiglu_bwd_quant(h, wp, dy)
    del dy
    xp = x_saved if ctx.save_gathered else M.gather_bf16(x_saved, src)
    dw13 = None if _acc(dh, xp, w13, offs) else torch._grouped_mm(dh.t(), xp, offs=offs)  # (E, 2F, d)
    del xp, dh
    dxp = M.gmm_fwd(dhq, sdh, q13t, s13t, tile_e)
    del dhq, sdh
    dx = M.combine_rows(dxp, inv_p, N, k)
    return (dx, dwp.view_as(wp).to(wp.dtype), None if dw13 is None else dw13.to(w13.dtype),
            None if dw2 is None else dw2.to(w2.dtype), None, None, None, None, None)


def patch_shadow_hook(K):
    """Call BEFORE the Shadow is created: its post-accumulate hook must skip a None gradient (the expert weights whose
    gradient DeepGEMM already accumulated into the fp32 master), instead of dereferencing it."""
    orig = K.Shadow._hook

    def _hook(master):
        h = orig(master)

        def g(t):
            if t.grad is None:
                return
            h(t)
        return g
    K.Shadow._hook = staticmethod(_hook)


def install(shadow, emit=print):
    """Map every 3-D (expert) working copy to its fp32 master, then patch the expert backward."""
    n = 0
    for t in shadow.refresh:
        p, sh = t[0], t[1]
        if p.dim() == 3:
            _MASTER[id(sh)] = p; n += 1
    M.FP8Experts.backward = staticmethod(backward)
    emit(dict(event='dg_wgrad', expert_weights=n))
    return n
