#!/usr/bin/env python3
"""rebuild_owner GPU unit gate (one GPU, inside the shared GPU lock). Every rebuilt kernel vs its reference:
  U1 transpose_quant_v1.quant_transpose (both tiles) vs quant_rows(w.transpose(1,2).contiguous())   -> bit-exact
  U2 quack_rowscale.gmm_fwd (5 geometries via GeometryOnly) vs fp8_grouped.gmm_fwd (Triton)          -> bit-exact,
     pad rows exactly 0, rel-L2 vs FP32 dequantised reference == Triton's, on C keys (micro 8/12/14/16, all 4 roles)
     with a cv=0.10 layout and a skewed layout (cv 0.6, 3 empty experts); plus the base E=44 shapes (micro 8)
  U3 fused_bwd_recompute_proto.fused_bwd_recompute vs (swiglu14.gated_swiglu, moe_fp8.swiglu_bwd_quant)  -> 5 outputs bit-exact
  U4 owner runtime quantize_into (ETR + QuackCRuntime fused TQ) vs ProductionRuntime original                   -> bit-exact
usage: test_owner_units_gpu.py OUT.json [--quick]   (env: PYTHONPATH of the owner stack)"""
import json, sys, time
import torch

import os
OUT = sys.argv[1]; QUICK = '--quick' in sys.argv
UNITS = set(os.environ.get('UNITS', 'U1,U2,U3,U4').split(','))
dev = torch.device('cuda'); torch.manual_seed(20261130)
res = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, units={})
fails = []


def rec(unit, name, ok, **kw):
    res['units'].setdefault(unit, {})[name] = dict(passed=bool(ok), **kw)
    if not ok:
        fails.append(f'{unit}:{name}')
    print(json.dumps(dict(unit=unit, case=name, passed=bool(ok), **kw)), flush=True)


def bits_equal(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype in (torch.float8_e4m3fn,):
        return torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    return torch.equal(a, b)


from fp8_grouped import quant_rows, gmm_fwd as triton_gmm, tile_experts, TILE

# ---------------- U1
def unit_U1():
    import importlib.util
    spec = importlib.util.spec_from_file_location('tq', '/opt/pretrain_next/epic_transpose_quant_20261129/transpose_quant_v1.py')
    TQ = importlib.util.module_from_spec(spec); spec.loader.exec_module(TQ)
    for shp in ((80, 1536, 3072), (80, 3072, 768), (44, 2816, 3072), (44, 3072, 1408), (3, 200, 72)):
        e, o, i = shp
        w = (torch.randn(shp, device=dev) * 0.02).bfloat16()
        w[1, :, 5] = 0
        w[2, 11, 13] = 3.0
        w[0, 3, :] = -1e-30
        wt = w.transpose(1, 2).contiguous(); a, sa = quant_rows(wt.reshape(e * i, o))
        for tile in TQ.TILES:
            b, sb = TQ.quant_transpose(w, tile=tile)
            rec('U1_transpose_quant', f'{shp}_{tile}', bits_equal(a.view(e, i, o), b) and bits_equal(sa.view(e, i), sb))

# ---------------- U2
def unit_U2():
    import quack_rowscale as Q
    import tilemap_adapter as T


    def layout(E, NT, k, cv, empty=0, seed=0):
        g = torch.Generator().manual_seed(seed)
        wgt = (1 + cv * torch.randn(E, generator=g)).clamp(min=0.02)
        if empty:
            wgt[torch.randperm(E, generator=g)[:empty]] = 0
        ci = torch.floor(wgt / wgt.sum() * NT * k).long(); ci[torch.argmax(ci)] += NT * k - int(ci.sum())
        pc = ((ci + TILE - 1) // TILE * TILE).clamp(min=TILE); Mp = NT * k + TILE * E
        pend = pc.cumsum(0); pend[-1] = Mp; pstart = pend - pc
        valid = torch.zeros(Mp, dtype=torch.bool)
        for x in range(E):
            valid[pstart[x]:pstart[x] + ci[x]] = True
        offs = pend.to(torch.int32).to(dev)
        return dict(Mp=Mp, valid=valid.to(dev), tile_e=tile_experts(offs, Mp), pstart=pstart, pend=pend)


    def operands(L, E, N, Kd, seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(L['Mp'], Kd, device=dev, generator=g) * (1 + 3 * (torch.rand(L['Mp'], 1, device=dev, generator=g) > .99))
        x = (x * L['valid'][:, None]).bfloat16()
        w = (torch.randn(E * N, Kd, device=dev, generator=g) * .02).bfloat16()
        aq, sa = quant_rows(x); bq, sb = quant_rows(w)
        return aq.contiguous(), sa.contiguous().float(), bq.view(E, N, Kd).contiguous(), sb.view(E, N).contiguous().float()


    def run(cfg, aq, sa, bq, sb, te):
        if cfg == T.C.BASE:
            return Q.gmm_fwd(aq, sa, bq, sb, te)
        orig = Q.row_column_scale; Q.row_column_scale = T.GeometryOnly(cfg, orig)
        try:
            return Q.gmm_fwd(aq, sa, bq, sb, te)
        finally:
            Q.row_column_scale = orig


    def ref_err(L, E, aq, sa, bq, sb, out, rows=4096):
        # FP32 dequantised reference on a row subset of every expert (full FP32 reference is too slow for 200K rows)
        num = den = 0.
        A = aq.float() * sa[:, None]
        for x in range(E):
            s, t = int(L['pstart'][x]), int(L['pend'][x]); t = min(t, s + rows // E + 8)
            if t > s:
                r = A[s:t] @ (bq[x].float() * sb[x][:, None]).T
                v = L['valid'][s:t]
                num += float(((out[s:t].float() - r)[v]).pow(2).sum()); den += float(r[v].pow(2).sum())
        return (num / max(den, 1e-30)) ** .5


    cfgs = list(T.C.CONFIGS)
    C_E, C_FF, C_D, C_K = 80, 768, 3072, 2
    roles = {'w13_fwd': (2 * C_FF, C_D), 'w2_fwd': (C_D, C_FF), 'w2_dgrad': (C_FF, C_D), 'w13_dgrad': (C_D, 2 * C_FF)}
    micros = (8,) if QUICK else (8, 12, 14, 16)
    cases = [(C_E, C_K, m, r, n, kd) for m in micros for r, (n, kd) in roles.items()]
    cases += [(44, 3, 8, 'base_w13_fwd', 2816, 3072), (44, 3, 8, 'base_w2_fwd', 3072, 1408)]
    for ci_, (E, k, micro, role, N, Kd) in enumerate(cases):
        NT = micro * 4096
        for lname, L in (('cv010', layout(E, NT, k, .10, seed=1)), ('skew', layout(E, NT, k, .6, empty=3, seed=2))):
            aq, sa, bq, sb = operands(L, E, N, Kd, 100 + ci_)
            ref = triton_gmm(aq, sa, bq, sb, L['tile_e'])
            e_tr = ref_err(L, E, aq, sa, bq, sb, ref)
            for cfg in cfgs:
                try:
                    out = run(cfg, aq, sa, bq, sb, L['tile_e']); torch.cuda.synchronize()
                    same = bits_equal(out, ref)
                    pad0 = bool((out[~L['valid']].float() == 0).all())
                    mx = float((out.float() - ref.float()).abs().max())
                    rec('U2_quack_rowscale', f'E{E}_m{micro}_{role}_{lname}_{cfg}', same and pad0, max_abs_vs_triton=mx,
                        pad_rows_zero=pad0, rel_l2_fp32_triton=e_tr, key=f'{L["Mp"]},{N},{Kd},{E}')
                except Exception as ex:   # a geometry the rebuilt adapter cannot run is a failure, recorded
                    rec('U2_quack_rowscale', f'E{E}_m{micro}_{role}_{lname}_{cfg}', False, error=repr(ex)[:400])
            del aq, sa, bq, sb, ref
            torch.cuda.empty_cache()

    # timing of the selected C geometries vs Triton (6 alternating pairs x 5 calls, CUDA events), micro 12 + 14
    def tmed(fn, reps=5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record(); torch.cuda.synchronize(); return a.elapsed_time(b) / reps


    sel = json.load(open('/opt/pretrain_next/extreme_tp_20261129/results/SELECTED_MAP_C_ALL.json'))['selected_map']
    timing = {}
    for key, cfg in sel.items():
        if cfg == 'triton':
            continue
        m, n, kd, E = map(int, key.split(','))
        micro = (m - 128 * E) // (4096 * C_K)
        if QUICK and micro != 8:
            continue
        L = layout(E, micro * 4096, C_K, .10, seed=1); aq, sa, bq, sb = operands(L, E, n, kd, 7)
        for _ in range(3):
            run(cfg, aq, sa, bq, sb, L['tile_e']); triton_gmm(aq, sa, bq, sb, L['tile_e'])
        r = []
        for p in range(6):
            if p % 2 == 0:
                tq = tmed(lambda: run(cfg, aq, sa, bq, sb, L['tile_e'])); tt = tmed(lambda: triton_gmm(aq, sa, bq, sb, L['tile_e']))
            else:
                tt = tmed(lambda: triton_gmm(aq, sa, bq, sb, L['tile_e'])); tq = tmed(lambda: run(cfg, aq, sa, bq, sb, L['tile_e']))
            r.append(tt / tq)
        r.sort(); timing[key] = dict(config=cfg, speedup_median=r[3], speedups=r)
        del aq, sa, bq, sb
    res['U2_timing_selected_C'] = timing
    print(json.dumps(dict(timing=timing)), flush=True)

# ---------------- U3
def unit_U3():
    import moe_fp8 as M
    import fused_bwd_recompute_proto as FB
    from swiglu14 import gated_swiglu
    for (m, f) in ((75776, 768), (108544, 768), (1000, 1408), (257, 100)):
        h = (torch.randn(m, 2 * f, device=dev) * 2).bfloat16(); wp = torch.rand(m, 1, device=dev).bfloat16()
        wp[::7] = 0
        g = (torch.randn(m, f, device=dev) * .1).bfloat16()
        y, dh, dhq, s, dw = FB.fused_bwd_recompute(h, wp, g)
        y0 = gated_swiglu(h, wp); dh0, dhq0, s0, dw0 = M.swiglu_bwd_quant(h, wp, g)
        rec('U3_fused_bwd_recompute', f'{m}x{f}', all(bits_equal(*p) for p in ((y, y0), (dh, dh0), (dhq, dhq0), (s, s0), (dw, dw0))),
            y=bits_equal(y, y0), dh=bits_equal(dh, dh0), dhq=bits_equal(dhq, dhq0), scale=bits_equal(s, s0), dgate=bits_equal(dw, dw0))

# ---------------- U4
def unit_U4():
    import owner_cache_backend as OCB
    import exact_transpose_runtime as ETR
    import quack_c_runtime as QCR
    base = OCB.ProductionRuntime(); base.load()
    for rt_name, rt in (('ETR', ETR.ExactTransposeRuntime()), ('QCR_fusedTQ', QCR.QuackCRuntime())):
        for shp in ((80, 1536, 3072), (80, 3072, 768), (44, 2816, 3072)):
            e, o, i = shp
            master = (torch.randn(shp, device=dev) * .02).contiguous()
            def bundle():
                return (torch.empty(e * o, i, device=dev, dtype=torch.float8_e4m3fn), torch.empty(e * o, device=dev),
                        torch.empty(e * i, o, device=dev, dtype=torch.float8_e4m3fn), torch.empty(e * i, device=dev))
            b0, b1 = bundle(), bundle()
            base.quantize_into(master, b0); rt.quantize_into(master, b1)
            rec('U4_quantize_into', f'{rt_name}_{shp}', all(bits_equal(x, y) for x, y in zip(b0, b1)))


for _u in ('U1', 'U2', 'U3', 'U4'):
    if _u in UNITS:
        globals()['unit_' + _u]()

res['failures'] = fails; res['passed'] = not fails
json.dump(res, open(OUT, 'w'), indent=1)
print(json.dumps(dict(event='owner_units_done', passed=not fails, n_fail=len(fails), fails=fails[:20])), flush=True)
sys.exit(0 if not fails else 1)
