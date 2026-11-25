"""Parity test: fused_wce.weighted_ce_and_copy_ul vs saga_deep_train_sft.weighted_ce_and_copy_ul (values and gradients)."""
import time
import torch
import saga_deep_train_sft as S
import fused_wce as FW

torch.manual_seed(0)
n, V, d, cap = 8192, 65536, 2048, 30.0
for hdt in (torch.float32, torch.bfloat16):
    h0 = torch.randn(n, d, device='cuda').to(hdt)
    W0 = torch.randn(V, d, device='cuda') * 0.05
    t = torch.randint(0, V, (n,), device='cuda')
    w = torch.tensor([0., 0.875, 1., 1.375, 4.], device='cuda')[torch.randint(0, 5, (n,), device='cuda')]
    with torch.no_grad():
        top = (h0.bfloat16() @ W0.bfloat16().t()).argmax(1)
    dd = torch.full((n,), -100, device='cuda', dtype=torch.long)
    sel = torch.rand(n, device='cuda') < 0.2
    dd[sel] = torch.where(torch.rand(n, device='cuda') < 0.5, top, torch.randint(0, V, (n,), device='cuda'))[sel]
    out = {}
    for name, fn in (('ref', S.weighted_ce_and_copy_ul), ('fused', FW.weighted_ce_and_copy_ul)):
        h = h0.clone().requires_grad_(True); W = W0.clone().requires_grad_(True)
        torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ce, ul, cnt = fn(h, W, t, w, dd, cap, chunk=2048, copy_ul_w=0.15, copy_ul_margin=0.05)
        loss = ce / w.sum() + 0.15 * ul / max(1, cnt)
        loss.backward(); torch.cuda.synchronize()
        out[name] = (float(ce), float(ul), cnt, h.grad.float(), W.grad.float(), time.time() - t0)
    r, f = out['ref'], out['fused']
    rel = lambda a, b: float((a - b).norm() / b.norm().clamp(min=1e-30))
    print(f"h={hdt} ce ref={r[0]:.6f} fused={f[0]:.6f} | ul ref={r[1]:.6f} fused={f[1]:.6f} | cnt {r[2]} {f[2]} | "
          f"rel dh={rel(f[3], r[3]):.2e} rel dW={rel(f[4], r[4]):.2e} | t ref={r[5]:.3f}s fused={f[5]:.3f}s")
    assert abs(f[0] - r[0]) <= 1e-4 * abs(r[0]) and abs(f[1] - r[1]) <= 1e-3 * max(1.0, abs(r[1])) and r[2] == f[2]
    assert rel(f[3], r[3]) < 2e-2 and rel(f[4], r[4]) < 2e-2
print('FUSED_WCE_PARITY_OK')
