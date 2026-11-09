"""wgrad without transposed copies: operands stay row-major (M, N) / (M, K) in FP8 with per-(expert, column) scales;
the kernel loads [BR, BN] / [BR, BK] blocks and feeds g.T to the MMA. Also: column quantization that writes row-major."""
import torch, triton, time
import triton.language as tl
from fp8_grouped import _col_amax, sms, quant_cols_t, tile_experts, TILE
triton.set_allocator(lambda size, align, stream: torch.empty(size, device='cuda', dtype=torch.int8))


@triton.jit
def _quant_cols_rm(X, Q, S, tile_e, M, C, BR: tl.constexpr, BC: tl.constexpr):
    pr = tl.program_id(0); r = pr * BR + tl.arange(0, BR); c = tl.program_id(1) * BC + tl.arange(0, BC)
    e = tl.load(tile_e + (pr * BR) // 128)
    m = (r[:, None] < M) & (c[None, :] < C)
    x = tl.load(X + r[:, None].to(tl.int64) * C + c[None, :], mask=m, other=0.).to(tl.float32)
    s = tl.load(S + e * C + c, mask=c < C, other=1.)
    tl.store(Q + r[:, None].to(tl.int64) * C + c[None, :], (x / s[None, :]).to(tl.float8e4nv), mask=m)


def quant_cols_rm(x, offs, tile_e, E):
    M, C = x.shape
    s = torch.empty(E, C, device=x.device, dtype=torch.float32)
    _col_amax[(E, triton.cdiv(C, 256))](x, s, offs, C, BR=64, BC=256, num_warps=8)
    q = torch.empty(M, C, device=x.device, dtype=torch.float8_e4m3fn)
    _quant_cols_rm[(triton.cdiv(M, 128), triton.cdiv(C, 256))](x, q, s, tile_e, M, C, BR=128, BC=256, num_warps=8)
    return q, s


@triton.jit
def _wgrad_mn(G, SG, X, SX, O, offs, M, N, K, E, BN: tl.constexpr, BK: tl.constexpr, BR: tl.constexpr, NUM_SMS: tl.constexpr):
    gd = tl.make_tensor_descriptor(G, shape=[M, N], strides=[N, 1], block_shape=[BR, BN])
    xd = tl.make_tensor_descriptor(X, shape=[M, K], strides=[K, 1], block_shape=[BR, BK])
    od = tl.make_tensor_descriptor(O, shape=[E * N, K], strides=[K, 1], block_shape=[BN, BK])
    tn = tl.cdiv(N, BN); tk = tl.cdiv(K, BK)
    for t in tl.range(tl.program_id(0), E * tn * tk, NUM_SMS):
        e = t // (tn * tk); r = t % (tn * tk); pn = r // tk; pk = r % tk
        start = tl.where(e == 0, 0, tl.load(offs + e - 1, mask=e > 0, other=0)); end = tl.load(offs + e)
        acc = tl.zeros((BN, BK), dtype=tl.float32)
        for m0 in range(start, end, BR):
            g = gd.load([m0, pn * BN]); x = xd.load([m0, pk * BK])
            acc = tl.dot(g.T, x, acc)
        rn = pn * BN + tl.arange(0, BN); rk = pk * BK + tl.arange(0, BK)
        sg = tl.load(SG + e * N + rn, mask=rn < N, other=0.); sx = tl.load(SX + e * K + rk, mask=rk < K, other=0.)
        old = od.load([e * N + pn * BN, pk * BK])
        od.store([e * N + pn * BN, pk * BK], old + acc * sg[:, None] * sx[None, :])


def wgrad_mn_(out, gq, sg, xq, sx, offs, BN=128, BK=128, BR=128, st=4):
    E, N, K = out.shape; M = gq.shape[0]
    grid = (min(sms(), E * triton.cdiv(N, BN) * triton.cdiv(K, BK)),)
    _wgrad_mn[grid](gq, sg, xq, sx, out.view(E * N, K), offs, M, N, K, E, BN=BN, BK=BK, BR=BR, NUM_SMS=sms(), num_stages=st, num_warps=8)
    return out


if __name__ == '__main__':
    torch.manual_seed(0)
    def bench(f, n=20):
        for _ in range(3): f()
        torch.cuda.synchronize(); t = time.time()
        for _ in range(n): f()
        torch.cuda.synchronize(); return (time.time() - t) / n
    from fast_add import add_bf16_into_f32_
    for name, E, D, FF, toks in (('23B', 64, 3072, 1536, 32768 * 4), ('7B', 44, 2048, 1024, 32768 * 4)):
        load = torch.distributions.Dirichlet(torch.full((E,), 8.)).sample() * toks
        cnt = load.round().long().clamp(min=1); pc = ((cnt + TILE - 1) // TILE) * TILE; M = int(pc.sum())
        offs = pc.cumsum(0).to(torch.int32).cuda(); te = tile_experts(offs, M)
        x = torch.randn(M, D, device='cuda', dtype=torch.bfloat16); g = torch.randn(M, 2 * FF, device='cuda', dtype=torch.bfloat16) * .01
        o = 0
        for e in range(E):
            x[o + int(cnt[e]):o + int(pc[e])] = 0; g[o + int(cnt[e]):o + int(pc[e])] = 0; o += int(pc[e])
        refw = torch._grouped_mm(g.t(), x, offs=offs).float(); fl = 2 * M * D * 2 * FF
        master = torch.zeros(E, 2 * FF, D, device='cuda')
        tbase = bench(lambda: add_bf16_into_f32_(master, torch._grouped_mm(g.t(), x, offs=offs)))
        tq = bench(lambda: (quant_cols_rm(g, offs, te, E), quant_cols_rm(x, offs, te, E)))
        gq, sg = quant_cols_rm(g, offs, te, E); xq, sx = quant_cols_rm(x, offs, te, E)
        for BN, BK, BR, st in ((128, 128, 128, 4), (128, 256, 128, 3), (256, 128, 128, 3), (128, 128, 64, 6)):
            try:
                m2 = torch.zeros_like(master); wgrad_mn_(m2, gq, sg, xq, sx, offs, BN, BK, BR, st)
                err = ((m2 - refw).norm() / refw.norm()).item()
                tw = bench(lambda: wgrad_mn_(master, gq, sg, xq, sx, offs, BN, BK, BR, st))
                print(f'{name} wgrad MN {BN}x{BK}x{BR} st{st}: {tw*1e3:.3f} ms ({fl/tw/1e12:.0f} TF) + quant {tq*1e3:.3f} ms vs bf16+fastadd {tbase*1e3:.3f} ms '
                      f'-> {tbase/(tw+tq):.2f}x | relerr {err:.2e}', flush=True)
            except Exception as ex: print(name, BN, BK, BR, 'FAILED', type(ex).__name__, str(ex)[:150], flush=True)
