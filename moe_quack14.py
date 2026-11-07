"""SonicMoE-style expert computation for the take5_v4 MoE, built on the installed quack kernels (no new packages).

Forward  : h, a = gemm_act(x, W13, A_idx=token of each sorted slot)   gather fused into the GEMM load, SwiGLU in the epilogue
           y = gemm(a, W2) varlen over experts; out[n] = sum_j s[n,j] * y[slot(n,j)]
Backward : gemm_dact(dout, W2, A_idx, PreAct=h, colvec_scale=s, colvec_reduce=True) -> dh (scaled by s), a' = s*a, ds
           dW2 = gemm(dout^T, a', varlen K, A_idx)   dW13 = gemm(x^T, dh, varlen K, A_idx)   dx = sum_k gemm(dh, W13)
No padding rows (groups are the true per-expert counts) and no gathered copy of x. Routing (sigmoid, bias top-k,
normalized gates), the shared expert, the aux loss and the load counter are unchanged, so training semantics match
the original forward; it reproduces Dao-AILab/sonic-moe's call sequence (moe_general_routing_inputs).
Enable with install(); the original forward stays for FP8.
"""
import torch
import torch.nn.functional as F
import keyframe_train_take5_v4 as K
from quack.gemm_interface import gemm, gemm_act, gemm_dact

CONCAT = ("B",)        # our w13 rows are [gate; up] concatenated; quack works interleaved, so h and dh are interleaved


class _Experts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w13, w2, s_sorted, tok, cu, inv, k):
        # x (N, d) bf16; w13 (E, 2F, d); w2 (E, d, F); s_sorted (TK,) fp32 gate of each expert-sorted slot
        # tok (TK,) int32 token of each sorted slot; cu (E+1,) int32 offsets; inv (N*k,) sorted slot of (token, j)
        h, a = gemm_act(x, w13.transpose(1, 2), activation="swiglu", cu_seqlens_m=cu, A_idx=tok, concat_layout=CONCAT)
        y = gemm(a, w2.transpose(1, 2), cu_seqlens_m=cu)
        N = x.size(0)
        out = (y[inv].view(N, k, -1).float() * s_sorted[inv].view(N, k, 1)).sum(1).to(x.dtype)
        ctx.save_for_backward(x, h, w13, w2, s_sorted, tok, cu, inv)
        ctx.k = k
        return out

    @staticmethod
    def backward(ctx, dout):
        x, h, w13, w2, s_sorted, tok, cu, inv = ctx.saved_tensors
        k, N = ctx.k, x.size(0)
        dout = dout.contiguous().to(x.dtype)
        TK, F2 = h.shape
        dh = torch.empty_like(h)
        a_prime = torch.empty(TK, F2 // 2, device=h.device, dtype=h.dtype)
        _, _, ds = gemm_dact(dout, w2, PreAct=h, activation="swiglu", dx_out=dh, postact_out=a_prime,
                             colvec_scale=s_sorted, colvec_reduce=True, cu_seqlens_m=cu, A_idx=tok, dynamic_scheduler=False)
        dw2 = torch.empty_like(w2)
        gemm(dout.T, a_prime, out=dw2, cu_seqlens_k=cu, A_idx=tok, dynamic_scheduler=False)
        dxe = gemm(dh, w13, cu_seqlens_m=cu, dynamic_scheduler=False, concat_layout=CONCAT)
        dw13 = torch.empty_like(w13)
        gemm(x.T, dh, out=dw13.transpose(1, 2), cu_seqlens_k=cu, A_idx=tok, dynamic_scheduler=False, concat_layout=("out",))  # dh is interleaved
        dx = dxe[inv].view(N, k, -1).float().sum(1).to(x.dtype)
        return dx, dw13, dw2, ds.float(), None, None, None, None


@torch.compiler.disable
def experts(x, w13, w2, s_sorted, tok, cu, inv, k):
    return _Experts.apply(x, w13, w2, s_sorted, tok, cu, inv, k)


_orig_moe = K.MoE.forward


def moe_forward(s, x):
    if K.FP8["moe"] or getattr(K, "ACE_TAU", 0.0):
        return _orig_moe(s, x)
    c, shp = s.c, x.shape
    x = x.reshape(-1, shp[-1])
    N, E, k = x.size(0), c.n_exp, c.top_k
    with torch.autocast("cuda", enabled=False):
        scores = torch.sigmoid(F.linear(x.float(), s.router.float()))
    idx = torch.topk(scores + s.bias, k, dim=-1).indices
    w = scores.gather(-1, idx)
    w = w / w.sum(-1, keepdim=True)
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.histc(flat.float(), bins=E, min=0, max=E - 1)
    cu = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).to(torch.int32)
    tok = (order // k).to(torch.int32)
    inv = torch.empty_like(order).scatter_(0, order, torch.arange(N * k, device=x.device))
    s_sorted = w.reshape(-1)[order].float()
    y = experts(x.bfloat16().contiguous(), s.w13.bfloat16(), s.w2.bfloat16(), s_sorted, tok, cu, inv, k)
    y = y + s.shared(x.bfloat16()).to(y.dtype)
    f = counts.detach() * (E / (N * k))
    P = (scores / scores.sum(-1, keepdim=True)).mean(0)
    aux = c.aux_alpha * (f * P).sum()
    if torch.is_grad_enabled():
        s.load.add_(counts.detach())
    return y.view(shp), aux


def install():
    K.MoE.forward = moe_forward
