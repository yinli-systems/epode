#!/usr/bin/env python3
"""epic15a19: grouped-GEMM tile-map microbenchmark for candidate C experts (E=80, exp_ff=768, top-2, d=3072), FP8 rows.
Copies the method of /opt/pretrain_next/epic_quack_tilemap_20261129 (study_tilemap.py, read-only): the frozen QuACK row-FP8 adapter
(quack_rowscale.gmm_fwd, unchanged math: E4M3 payload, FP32 row/col scales, FP32 accumulate, one BF16 store) is called with a
geometry-only override (tilemap_adapter.GeometryOnly: tile_M/tile_N/cluster/dynamic-persistent only). Reference = the current
production path moe_fp8.gmm_fwd (Triton FP8, BM128/BN256/BK128) and an FP32 dequantised GEMM.
Keys: M capacity = micro*4096*top_k + 128*E for micro 12 (108544) and micro 8 (75776); roles (N,K) of the four fwd/dgrad GEMMs:
  w13 fwd (1536,3072), w2 fwd (3072,768), w2 dgrad (768,3072), w13 dgrad (3072,1536).
Per-expert row counts: Gaussian with CV taken from the f400_C router stats (per-layer load CV 0.067-0.108 at step 400 -> 0.10)
plus a skewed numerics case (CV 0.6 with 3 empty experts). Acceptance (original rule): rel-L2 vs FP32 <= min(.12, 1.10*triton_err+.001),
cosine >= .99, padding rows exactly zero. Timing: 6 alternating AB/BA pairs x 5 calls, CUDA events; a config replaces Triton only
if the median speedup >= 1.01 and both AB and BA directions > 1.
usage: bench_c_tilemap.py --micro 12 --out X.json   (one GPU; CUDA_VISIBLE_DEVICES chosen by the caller inside the GPU lock)"""
import argparse, json, math, statistics, sys, time
import torch
import tilemap_adapter as T          # frozen study adapter: verifies hashes, loads quack_rowscale
import moe_fp8 as M
Q = T.Q; CC = T.C
ap = argparse.ArgumentParser(); ap.add_argument('--micro', type=int, required=True); ap.add_argument('--out', required=True)
ap.add_argument('--E', type=int, default=80); ap.add_argument('--k', type=int, default=2); ap.add_argument('--seq', type=int, default=4096)
ap.add_argument('--ff', type=int, default=768); ap.add_argument('--d', type=int, default=3072)
a = ap.parse_args()
E, K_TOP = a.E, a.k; NT = a.micro * a.seq; TILE = M.TILE
FF, DM = a.ff, a.d
ROLES = {'w13_fwd': (2 * FF, DM), 'w2_fwd': (DM, FF), 'w2_dgrad': (FF, DM), 'w13_dgrad': (DM, 2 * FF)}
CONFIGS = list(CC.CONFIGS)            # B, N128, M256N256, M256N128, CLC_B
dev = torch.device('cuda'); torch.manual_seed(20261129)

def layout(cv, empty=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = (1 + cv * torch.randn(E, generator=g)).clamp(min=0.02)
    if empty: w[torch.randperm(E, generator=g)[:empty]] = 0
    ci = torch.floor(w / w.sum() * NT * K_TOP).long(); ci[torch.argmax(ci)] += NT * K_TOP - int(ci.sum())
    pc = ((ci + TILE - 1) // TILE * TILE).clamp(min=TILE); Mp = NT * K_TOP + TILE * E
    pend = pc.cumsum(0); pend[-1] = Mp; pstart = pend - pc
    valid = torch.zeros(Mp, dtype=torch.bool)
    for e in range(E): valid[pstart[e]:pstart[e] + ci[e]] = True
    offs = pend.to(torch.int32).to(dev); tile_e = M.tile_experts(offs, Mp)
    return dict(ci=ci, Mp=Mp, valid=valid.to(dev), tile_e=tile_e, pstart=pstart, pend=pend)

def operands(L, N, Kd, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(L['Mp'], Kd, device=dev, generator=g) * (1 + 3 * (torch.rand(L['Mp'], 1, device=dev, generator=g) > .99))
    x = (x * L['valid'][:, None]).bfloat16()
    w = (torch.randn(E * N, Kd, device=dev, generator=g) * .02).bfloat16()
    aq, sa = M.quant_rows(x); bq, sb = M.quant_rows(w)
    return aq.contiguous(), sa.contiguous().float(), bq.view(E, N, Kd).contiguous(), sb.view(E, N).contiguous().float()

def ref_fp32(L, aq, sa, bq, sb):
    out = torch.zeros(L['Mp'], bq.shape[1], device=dev)
    A = aq.float() * sa[:, None]
    for e in range(E):
        s, t = int(L['pstart'][e]), int(L['pend'][e])
        if t > s: out[s:t] = A[s:t] @ (bq[e].float() * sb[e][:, None]).T
    return out

def run(cfg, aq, sa, bq, sb, tile_e):
    if cfg == 'triton': return M.gmm_fwd(aq, sa, bq, sb, tile_e)
    if cfg == CC.BASE: return Q.gmm_fwd(aq, sa, bq, sb, tile_e)
    orig = Q.row_column_scale; Q.row_column_scale = T.GeometryOnly(cfg, orig)
    try: return Q.gmm_fwd(aq, sa, bq, sb, tile_e)
    finally: Q.row_column_scale = orig

def err(o, r, valid):
    o = o.float()[valid]; r = r[valid]
    return dict(rel_l2=float((o - r).norm() / r.norm().clamp(min=1e-30)), cos=float(torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0)))

def timed(cfg, ops, reps=5):
    s, e_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); t0 = time.perf_counter(); s.record()
    for _ in range(reps): run(cfg, *ops)
    e_.record(); torch.cuda.synchronize()
    return s.elapsed_time(e_) / reps, (time.perf_counter() - t0) * 1e3 / reps

res = dict(micro=a.micro, E=E, top_k=K_TOP, tokens_per_micro=NT, M_capacity=NT * K_TOP + TILE * E, gpu=torch.cuda.get_device_name(),
           configs={c: CC.CONFIGS[c] for c in CONFIGS}, roles={}, selected_map={})
Lt = layout(0.10, seed=1); Ls = layout(0.6, empty=3, seed=2)
res['layout_timing'] = dict(cv=0.10, counts_min=int(Lt['ci'].min()), counts_max=int(Lt['ci'].max()), counts_mean=float(Lt['ci'].float().mean()))
res['layout_numerics_skew'] = dict(cv=0.6, empty=3, counts_min=int(Ls['ci'].min()), counts_max=int(Ls['ci'].max()))
for ri, (role, (N, Kd)) in enumerate(ROLES.items()):
    key = f"{Lt['Mp']},{N},{Kd},{E}"; row = dict(N=N, K=Kd, key=key, numerics={}, timing={})
    ok = {}
    for lname, L in (('timing_layout', Lt), ('skew_layout', Ls)):
        ops = operands(L, N, Kd, 100 + ri); r = ref_fp32(L, *ops)
        base = run('triton', *ops, L['tile_e']); be = err(base, r, L['valid'])
        row['numerics'].setdefault('triton', {})[lname] = be
        for c in CONFIGS:
            try:
                o = run(c, *ops, L['tile_e']); torch.cuda.synchronize()
                ee = err(o, r, L['valid']); pad_zero = bool((o[~L['valid']] == 0).all())
                ee['vs_triton_max_abs'] = float((o.float() - base.float()).abs().max())
                ee['pad_rows_zero'] = pad_zero
                ee['passed'] = (ee['rel_l2'] <= min(.12, 1.10 * be['rel_l2'] + .001) and ee['cos'] >= .99 and pad_zero)
            except Exception as ex:
                ee = dict(passed=False, error=repr(ex)[:300])
            row['numerics'].setdefault(c, {})[lname] = ee
            ok[c] = ok.get(c, True) and ee['passed']
        del ops, r, base; torch.cuda.empty_cache()
    ops = operands(Lt, N, Kd, 200 + ri) + (Lt['tile_e'],)
    for c in ['triton'] + [c for c in CONFIGS if ok[c]]:
        for _ in range(3): run(c, *ops)
    torch.cuda.synchronize()
    for c in [c for c in CONFIGS if ok[c]]:
        pairs = []
        for p in range(6):
            if p % 2 == 0: tb, tc = timed('triton', ops), timed(c, ops)
            else: tc, tb = timed(c, ops), timed('triton', ops)
            pairs.append(dict(order='AB' if p % 2 == 0 else 'BA', triton_ms=tb[0], cand_ms=tc[0], triton_wall=tb[1], cand_wall=tc[1]))
        sp = [x['triton_ms'] / x['cand_ms'] for x in pairs]; spw = [x['triton_wall'] / x['cand_wall'] for x in pairs]
        row['timing'][c] = dict(pairs=pairs, speedup_event_median=statistics.median(sp), speedup_wall_median=statistics.median(spw),
                                AB_min=min(s for s, x in zip(sp, pairs) if x['order'] == 'AB'), BA_min=min(s for s, x in zip(sp, pairs) if x['order'] == 'BA'),
                                triton_ms_median=statistics.median(x['triton_ms'] for x in pairs), cand_ms_median=statistics.median(x['cand_ms'] for x in pairs))
    elig = {c: t for c, t in row['timing'].items() if t['speedup_event_median'] >= 1.01 and t['speedup_wall_median'] >= 1.01 and t['AB_min'] > 1 and t['BA_min'] > 1}
    best = max(elig, key=lambda c: elig[c]['speedup_event_median']) if elig else 'triton'
    row['selected'] = best; res['selected_map'][key] = best
    flops = 2 * NT * K_TOP * N * Kd
    if best != 'triton':
        row['selected_tflops'] = flops / (row['timing'][best]['cand_ms_median'] * 1e-3) / 1e12
    if row['timing']:
        row['triton_tflops'] = flops / (next(iter(row['timing'].values()))['triton_ms_median'] * 1e-3) / 1e12
    res['roles'][role] = row
    print(json.dumps(dict(role=role, key=key, selected=best, ok=ok, speedups={c: round(t['speedup_event_median'], 4) for c, t in row['timing'].items()})), flush=True)
    del ops; torch.cuda.empty_cache()
json.dump(res, open(a.out, 'w'), indent=1); print('WROTE', a.out)
