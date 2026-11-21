# Attention parity + speed on packed documents (real eval shapes: 8 rows x 4096 tokens, 16 q heads, 4 kv heads, d 128),
# windows 1024 and 0. Reference = per-document SDPA (attn_sdpa41). FA4 is tried too (absent / unsupported on sm_120 is
# reported, not fatal). Writes /opt/ev/ATTN = fastest implementation whose max |diff| vs the reference is < 0.05 (bf16).
import sys, time, torch
import keyframe_extreme_backend as backend
import attn_flex41, attn_sdpa41
torch.manual_seed(0); dev = 'cuda'
rows, t, H, Hkv, D = 8, 4096, 16, 4, 128
cu = [0]
for r in range(rows):
    s = r * t
    while s < (r + 1) * t:
        s = min(s + int(torch.randint(50, 1800, (1,))), (r + 1) * t); cu.append(s)
cu = torch.tensor(cu, device=dev, dtype=torch.int32); T = rows * t
q = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16); k = torch.randn(T, Hkv, D, device=dev, dtype=torch.bfloat16); v = torch.randn_like(k)
impls = {'flex': attn_flex41.run_flex, 'sdpa': attn_sdpa41.run_sdpa}
try:
    m0 = backend.VarlenMask(cu, int((cu[1:] - cu[:-1]).max()), 1024); backend.run_fa4(q, k, v, m0); torch.cuda.synchronize()
    impls['fa4'] = backend.run_fa4
except Exception as e:
    print('FA4 not usable on this GPU:', type(e).__name__, str(e)[:160])
ok = {n: True for n in impls}; ms = {n: 0.0 for n in impls}
for W in (1024, 0):
    m = backend.VarlenMask(cu, int((cu[1:] - cu[:-1]).max()), W)
    ref = attn_sdpa41.run_sdpa(q, k, v, m).float()
    for n, fn in impls.items():
        out = fn(q, k, v, m).float(); err = (out - ref).abs().max().item()
        for _ in range(3): fn(q, k, v, m)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(10): fn(q, k, v, m)
        torch.cuda.synchronize(); dt = (time.time() - t0) / 10 * 1e3; ms[n] += dt
        ok[n] &= err < 0.05
        print(f'window {W} {n}: max|diff vs sdpa| {err:.4f}  {dt:.2f} ms/call')
# Layout change between forwards (2026-11-21): a second document layout with the SAME number of documents, built after
# the first cu is freed (the allocator usually hands back the same address). A mask cache keyed by data_ptr fails here.
for W in (1024, 0):
    for n, fn in impls.items():
        cuA = cu.clone(); mA = backend.VarlenMask(cuA, int((cuA[1:] - cuA[:-1]).max()), W); fn(q, k, v, mA); pA = cuA.data_ptr(); del mA, cuA
        cuB = cu.clone(); cuB[1:-1] = cuB[1:-1] - 37
        mB = backend.VarlenMask(cuB, int((cuB[1:] - cuB[:-1]).max()), W)
        err = (fn(q, k, v, mB).float() - attn_sdpa41.run_sdpa(q, k, v, mB).float()).abs().max().item()
        ok[n] &= err < 0.05
        print(f'window {W} {n}: second layout (same address {cuB.data_ptr() == pA}) max|diff vs sdpa| {err:.4f}')
best = min((n for n in impls if ok[n]), key=lambda n: ms[n])
open('/opt/ev/ATTN', 'w').write(best + '\n'); print('REF picked', best, {n: round(ms[n], 2) for n in impls}, ok)
