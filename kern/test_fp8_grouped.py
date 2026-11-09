import torch, time, sys
from fp8_grouped import quant_rows, quant_cols_t, gmm_fwd, gmm_wgrad_acc_, tile_experts, TILE
torch.manual_seed(0)
def bench(f, n=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n
for name, E, D, FF, toks in (('23B', 64, 3072, 1536, 32768 * 4), ('7B', 44, 2048, 1024, 32768 * 4)):
    # uneven expert loads, each group padded to 128 rows
    load = torch.distributions.Dirichlet(torch.full((E,), 8.)).sample() * toks
    cnt = load.round().long().clamp(min=1); pc = ((cnt + TILE - 1) // TILE) * TILE; M = int(pc.sum())
    offs = pc.cumsum(0).to(torch.int32).cuda()
    x = torch.zeros(M, D, device='cuda', dtype=torch.bfloat16); o = 0
    for e in range(E):
        x[o:o + cnt[e]] = torch.randn(int(cnt[e]), D, device='cuda', dtype=torch.bfloat16); o += int(pc[e])
    w = torch.randn(E, 2 * FF, D, device='cuda', dtype=torch.bfloat16) * D ** -.5
    te = tile_experts(offs, M); te_ext = torch.cat([te, torch.tensor([E * 2 * FF], device='cuda', dtype=torch.int32)])
    # forward: y = x @ w_e^T
    wq, sw = quant_rows(w.view(E * 2 * FF, D)); wq = wq.view(E, 2 * FF, D); sw = sw.view(E, 2 * FF)
    xq, sx = quant_rows(x)
    y = gmm_fwd(xq, sx, wq, sw, te_ext)
    ref = torch._grouped_mm(x, w.transpose(-2, -1), offs=offs)
    err = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
    fl = 2 * M * D * 2 * FF
    tb = bench(lambda: torch._grouped_mm(x, w.transpose(-2, -1), offs=offs))
    t8 = bench(lambda: gmm_fwd(xq, sx, wq, sw, te_ext)); tq = bench(lambda: quant_rows(x))
    print(f'{name} fwd  M={M}: bf16 {tb*1e3:.3f} ms ({fl/tb/1e12:.0f} TF) | fp8 gemm {t8*1e3:.3f} ms ({fl/t8/1e12:.0f} TF, {tb/t8:.2f}x) '
          f'| +quant {tq*1e3:.3f} ms -> {tb/(t8+tq):.2f}x | relerr {err:.2e}', flush=True)
    # weight gradient: dW_e += g_e^T x_e, fused into an fp32 master grad
    g = torch.randn(M, 2 * FF, device='cuda', dtype=torch.bfloat16) * .01
    o = 0
    for e in range(E):
        g[o + int(cnt[e]):o + int(pc[e])] = 0; o += int(pc[e])
    gt, sgc = quant_cols_t(g, offs, te, E); xt, sxc = quant_cols_t(x, offs, te, E)
    master = torch.zeros(E, 2 * FF, D, device='cuda'); gmm_wgrad_acc_(master, gt, sgc, xt, sxc, offs)
    refw = torch._grouped_mm(g.t(), x, offs=offs).float()
    errw = ((master - refw).norm() / refw.norm()).item()
    def base():
        m2 = master; m2.add_(torch._grouped_mm(g.t(), x, offs=offs))
    tbw = bench(base); t8w = bench(lambda: gmm_wgrad_acc_(master, gt, sgc, xt, sxc, offs))
    tqw = bench(lambda: (quant_cols_t(g, offs, te, E), quant_cols_t(x, offs, te, E)))
    print(f'{name} wgrad: bf16 gemm+add {tbw*1e3:.3f} ms | fp8 fused {t8w*1e3:.3f} ms ({fl/t8w/1e12:.0f} TF, {tbw/t8w:.2f}x) '
          f'| +quant {tqw*1e3:.3f} ms -> {tbw/(t8w+tqw):.2f}x | relerr {errw:.2e}', flush=True)
