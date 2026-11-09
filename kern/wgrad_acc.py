"""Expert weight gradient with the fp32 accumulation fused in: out[e] += G_e^T @ X_e for every expert group.

Rows of X (M, K) and G (M, N) are grouped by expert; group e is rows [offs[e-1], offs[e]). out is the fp32 master grad,
shape (E, N, K), matching expert weights stored as (E, N, K) (forward: y_e = x_e @ w_e^T). Replaces
torch._grouped_mm(G^T...) in bf16 followed by a separate fp32 add, which writes and re-reads a bf16 copy of every expert
gradient per micro-batch.
"""
import torch, triton
import triton.language as tl


def _configs():
    out = []
    for bn, bk, bm, w, s in ((128, 128, 64, 8, 3), (128, 256, 64, 8, 3), (256, 128, 64, 8, 3), (128, 128, 128, 8, 3),
                             (256, 256, 64, 8, 2), (128, 128, 64, 4, 4)):
        out.append(triton.Config(dict(BN=bn, BK=bk, BM=bm), num_warps=w, num_stages=s))
    return out


@triton.autotune(configs=_configs(), key=['N', 'K'])
@triton.jit
def _wgrad_acc(X, G, O, offs, N, K, sxm, sgm, soe, son, BN: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr):
    e = tl.program_id(0); t = tl.program_id(1)
    nk = tl.cdiv(K, BK); pn = t // nk; pk = t % nk
    start = tl.where(e == 0, 0, tl.load(offs + e - 1, mask=e > 0, other=0)); end = tl.load(offs + e)
    rn = pn * BN + tl.arange(0, BN); rk = pk * BK + tl.arange(0, BK); rm = tl.arange(0, BM)
    acc = tl.zeros((BN, BK), dtype=tl.float32)
    for m0 in range(start, end, BM):
        m = m0 + rm; mm = m < end
        g = tl.load(G + m[:, None] * sgm + rn[None, :], mask=mm[:, None] & (rn[None, :] < N), other=0.)
        x = tl.load(X + m[:, None] * sxm + rk[None, :], mask=mm[:, None] & (rk[None, :] < K), other=0.)
        acc = tl.dot(tl.trans(g), x, acc)
    o = O + e * soe + rn[:, None] * son + rk[None, :]
    om = (rn[:, None] < N) & (rk[None, :] < K)
    tl.store(o, tl.load(o, mask=om) + acc, mask=om)


def wgrad_acc_(out, x, g, offs):
    """out (E, N, K) fp32 += per-group g^T @ x. x (M, K) bf16, g (M, N) bf16, offs (E,) int32 group ends."""
    E, N, K = out.shape
    assert x.is_contiguous() and g.is_contiguous() and out.is_contiguous() and out.dtype == torch.float32
    grid = lambda meta: (E, triton.cdiv(N, meta['BN']) * triton.cdiv(K, meta['BK']))
    _wgrad_acc[grid](x, g, out, offs, N, K, x.stride(0), g.stride(0), out.stride(0), out.stride(1))
    return out
