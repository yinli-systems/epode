#!/usr/bin/env python3
"""Microbenchmark & Bitwise/ULP Gate for Extreme-V2 SM103 Unmasked Vectorized Kernels on B300.

Tests 5 families of bottlenecks still accounting for ~1,150 ms/step in `deepopt_c` (`185,415 tok/s`):
  1. MoE `gather_quant` (`156.8 ms/step` in C1): `BD=4096, BR=1` -> `3x1024` unmasked vectorized chunks
  2. MoE `combine_rows` (`108.6 ms/step` + `69.6 ms/step` residual adds): `BD=128, R=8` -> `BD=1024, R=4` + fused `xm + (routed + sh)`
  3. MoE `swiglu_quant` + `bwd_recompute` (`97.5 ms/step`): `BF=1024` (25% dead) -> `3x256` unmasked chunks
  4. RMSNorm `fork_fwd` + `fork_bwd` (`411.4 ms/step`): `BD=4096` (25% dead) -> `3x1024` unmasked chunks + `NBF=1`
  5. Attention `_qk_backward_s` (`103.2 ms/step`): `BM=16` (`98,304` CTAs, `50 MB` pq/pk) -> persistent multi-row loop (`1,536` CTAs, `0.8 MB` pq/pk)
"""
import json
import os
import sys
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

EPS32 = float(torch.finfo(torch.float32).eps)


def bench_ms(fn, warmup=15, rep=60):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    e = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        s[i].record()
        fn()
        e[i].record()
    torch.cuda.synchronize()
    times = sorted(s[i].elapsed_time(e[i]) for i in range(rep))
    return round(times[rep // 2], 4)


# ==============================================================================
# 1. UNMASKED 3x1024 GATHER_QUANT (D = 3072 = 3 * 1024)
# ==============================================================================
@triton.jit
def _gather_quant_3x1024(X, SRC, XP, XQ, S, N, M, BR: tl.constexpr, KEEP_BF16: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = r < M
    src = tl.load(SRC + r, mask=rm, other=N)
    ok = rm & (src < N)
    src64 = src.to(tl.int64)[:, None] * 3072
    dst64 = r.to(tl.int64)[:, None] * 3072

    c0 = tl.arange(0, 1024)[None, :]
    c1 = 1024 + c0
    c2 = 2048 + c0

    x0 = tl.load(X + src64 + c0, mask=ok[:, None], other=0.).to(tl.float32)
    x1 = tl.load(X + src64 + c1, mask=ok[:, None], other=0.).to(tl.float32)
    x2 = tl.load(X + src64 + c2, mask=ok[:, None], other=0.).to(tl.float32)

    m0 = tl.max(tl.abs(x0), axis=1)
    m1 = tl.max(tl.abs(x1), axis=1)
    m2 = tl.max(tl.abs(x2), axis=1)
    s = tl.maximum(tl.maximum(tl.maximum(m0, m1), m2), 1e-12) / 448.0
    inv_s = 1.0 / s[:, None]   # Wait: check `x / s[:, None]` exact match below!

    if KEEP_BF16:
        tl.store(XP + dst64 + c0, x0.to(tl.bfloat16), mask=rm[:, None])
        tl.store(XP + dst64 + c1, x1.to(tl.bfloat16), mask=rm[:, None])
        tl.store(XP + dst64 + c2, x2.to(tl.bfloat16), mask=rm[:, None])
    tl.store(XQ + dst64 + c0, (x0 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(XQ + dst64 + c1, (x1 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(XQ + dst64 + c2, (x2 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(S + r, s, mask=rm)


# ==============================================================================
# 2. UNMASKED WIDE COMBINE_ROWS (+ OPTIONAL FUSED SHARED + RESIDUAL ADD)
# ==============================================================================
@triton.jit
def _combine_rows_wide(O, INV, SH, XM, Y, N, D: tl.constexpr, K: tl.constexpr,
                       R: tl.constexpr, BD: tl.constexpr, FUSE_ADD2: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    ok = row < N
    r64 = row.to(tl.int64)
    acc = tl.zeros((R, BD), tl.float32)
    for j in tl.static_range(K):
        src = tl.load(INV + r64 * K + j, mask=ok, other=0).to(tl.int64)
        acc += tl.load(O + src[:, None] * D + col[None, :], mask=ok[:, None], other=0.).to(tl.float32)
    out_off = r64[:, None] * D + col[None, :]
    y_bf = acc.to(tl.bfloat16)
    if FUSE_ADD2:
        sh = tl.load(SH + out_off, mask=ok[:, None], other=0.).to(tl.bfloat16)
        xm = tl.load(XM + out_off, mask=ok[:, None], other=0.).to(tl.bfloat16)
        # Exact match to `xm + (y + sh)` in BF16: (y_bf.float() + sh.float()).bfloat16(), then + xm
        ysh = (y_bf.to(tl.float32) + sh.to(tl.float32)).to(tl.bfloat16)
        res = (xm.to(tl.float32) + ysh.to(tl.float32)).to(tl.bfloat16)
        tl.store(Y + out_off, res, mask=ok[:, None])
    else:
        tl.store(Y + out_off, y_bf, mask=ok[:, None])


# ==============================================================================
# 3. UNMASKED 3x256 SWIGLU_QUANT & BWD_RECOMPUTE (Fd = 768 = 3 * 256)
# ==============================================================================
@triton.jit
def _swiglu_quant_3x256(H, W, YQ, S, M, BM: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    rm = r < M
    r64 = r.to(tl.int64)[:, None]
    w = tl.load(W + r, mask=rm, other=0.).to(tl.float32)[:, None]

    c0 = tl.arange(0, 256)[None, :]
    c1 = 256 + c0
    c2 = 512 + c0

    base = r64 * 1536
    a0 = tl.load(H + base + c0, mask=rm[:, None], other=0.).to(tl.float32)
    b0 = tl.load(H + base + 768 + c0, mask=rm[:, None], other=0.).to(tl.float32)
    y0 = a0 * tl.sigmoid(a0) * b0 * w

    a1 = tl.load(H + base + c1, mask=rm[:, None], other=0.).to(tl.float32)
    b1 = tl.load(H + base + 768 + c1, mask=rm[:, None], other=0.).to(tl.float32)
    y1 = a1 * tl.sigmoid(a1) * b1 * w

    a2 = tl.load(H + base + c2, mask=rm[:, None], other=0.).to(tl.float32)
    b2 = tl.load(H + base + 768 + c2, mask=rm[:, None], other=0.).to(tl.float32)
    y2 = a2 * tl.sigmoid(a2) * b2 * w

    m0 = tl.max(tl.abs(y0), axis=1)
    m1 = tl.max(tl.abs(y1), axis=1)
    m2 = tl.max(tl.abs(y2), axis=1)
    s = tl.maximum(tl.maximum(tl.maximum(m0, m1), m2), 1e-12) / 448.0

    ybase = r64 * 768
    tl.store(YQ + ybase + c0, (y0 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(YQ + ybase + c1, (y1 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(YQ + ybase + c2, (y2 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(S + r, s, mask=rm)


@triton.jit
def _bwd_recompute_3x256(H, W, G, Y, DH, DHQ, S, DW, M, BM: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    rm = r < M
    r64 = r.to(tl.int64)[:, None]
    w = tl.load(W + r, mask=rm, other=0.).to(tl.float32)[:, None]

    c0 = tl.arange(0, 256)[None, :]
    c1 = 256 + c0
    c2 = 512 + c0
    hbase = r64 * 1536
    gbase = r64 * 768

    a0 = tl.load(H + hbase + c0, mask=rm[:, None], other=0.).to(tl.float32)
    b0 = tl.load(H + hbase + 768 + c0, mask=rm[:, None], other=0.).to(tl.float32)
    g0 = tl.load(G + gbase + c0, mask=rm[:, None], other=0.).to(tl.float32)
    sg0 = tl.sigmoid(a0); sa0 = a0 * sg0
    tl.store(Y + gbase + c0, (sa0 * b0 * w).to(tl.bfloat16), mask=rm[:, None])
    dw0 = tl.sum(g0 * sa0 * b0, axis=1)
    gw0 = g0 * w
    da0 = gw0 * b0 * (sg0 + sa0 * (1.0 - sg0)); db0 = gw0 * sa0

    a1 = tl.load(H + hbase + c1, mask=rm[:, None], other=0.).to(tl.float32)
    b1 = tl.load(H + hbase + 768 + c1, mask=rm[:, None], other=0.).to(tl.float32)
    g1 = tl.load(G + gbase + c1, mask=rm[:, None], other=0.).to(tl.float32)
    sg1 = tl.sigmoid(a1); sa1 = a1 * sg1
    tl.store(Y + gbase + c1, (sa1 * b1 * w).to(tl.bfloat16), mask=rm[:, None])
    dw1 = tl.sum(g1 * sa1 * b1, axis=1)
    gw1 = g1 * w
    da1 = gw1 * b1 * (sg1 + sa1 * (1.0 - sg1)); db1 = gw1 * sa1

    a2 = tl.load(H + hbase + c2, mask=rm[:, None], other=0.).to(tl.float32)
    b2 = tl.load(H + hbase + 768 + c2, mask=rm[:, None], other=0.).to(tl.float32)
    g2 = tl.load(G + gbase + c2, mask=rm[:, None], other=0.).to(tl.float32)
    sg2 = tl.sigmoid(a2); sa2 = a2 * sg2
    tl.store(Y + gbase + c2, (sa2 * b2 * w).to(tl.bfloat16), mask=rm[:, None])
    dw2 = tl.sum(g2 * sa2 * b2, axis=1)
    gw2 = g2 * w
    da2 = gw2 * b2 * (sg2 + sa2 * (1.0 - sg2)); db2 = gw2 * sa2

    tl.store(DW + r, dw0 + dw1 + dw2, mask=rm)
    m0 = tl.maximum(tl.max(tl.abs(da0), axis=1), tl.max(tl.abs(db0), axis=1))
    m1 = tl.maximum(tl.max(tl.abs(da1), axis=1), tl.max(tl.abs(db1), axis=1))
    m2 = tl.maximum(tl.max(tl.abs(da2), axis=1), tl.max(tl.abs(db2), axis=1))
    s = tl.maximum(tl.maximum(tl.maximum(m0, m1), m2), 1e-12) / 448.0

    tl.store(DH + hbase + c0, da0.to(tl.bfloat16), mask=rm[:, None])
    tl.store(DH + hbase + c1, da1.to(tl.bfloat16), mask=rm[:, None])
    tl.store(DH + hbase + c2, da2.to(tl.bfloat16), mask=rm[:, None])
    tl.store(DH + hbase + 768 + c0, db0.to(tl.bfloat16), mask=rm[:, None])
    tl.store(DH + hbase + 768 + c1, db1.to(tl.bfloat16), mask=rm[:, None])
    tl.store(DH + hbase + 768 + c2, db2.to(tl.bfloat16), mask=rm[:, None])

    tl.store(DHQ + hbase + c0, (da0 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(DHQ + hbase + c1, (da1 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(DHQ + hbase + c2, (da2 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(DHQ + hbase + 768 + c0, (db0 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(DHQ + hbase + 768 + c1, (db1 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(DHQ + hbase + 768 + c2, (db2 / s[:, None]).to(tl.float8e4nv), mask=rm[:, None])
    tl.store(S + r, s, mask=rm)


# ==============================================================================
# 4. UNMASKED 3x1024 RMSNORM FORK FWD & BWD (D = 3072 = 3 * 1024)
# ==============================================================================
@triton.jit
def _fork_fwd_3x1024(X, A, W, XM, H32, HB1, HB2, RSTD, M, eps,
                     HAS_A: tl.constexpr, W32: tl.constexpr, NBF: tl.constexpr, BR: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = rows < M
    r64 = rows.to(tl.int64)[:, None] * 3072
    c0 = tl.arange(0, 1024)
    c1 = 1024 + c0
    c2 = 2048 + c0

    x0 = tl.load(X + r64 + c0[None, :], mask=rm[:, None], other=0.).to(tl.float32)
    x1 = tl.load(X + r64 + c1[None, :], mask=rm[:, None], other=0.).to(tl.float32)
    x2 = tl.load(X + r64 + c2[None, :], mask=rm[:, None], other=0.).to(tl.float32)
    if HAS_A:
        a0 = tl.load(A + r64 + c0[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        a1 = tl.load(A + r64 + c1[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        a2 = tl.load(A + r64 + c2[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        xm0 = (x0 + a0).to(tl.bfloat16)
        xm1 = (x1 + a1).to(tl.bfloat16)
        xm2 = (x2 + a2).to(tl.bfloat16)
        tl.store(XM + r64 + c0[None, :], xm0, mask=rm[:, None])
        tl.store(XM + r64 + c1[None, :], xm1, mask=rm[:, None])
        tl.store(XM + r64 + c2[None, :], xm2, mask=rm[:, None])
        x0 = xm0.to(tl.float32); x1 = xm1.to(tl.float32); x2 = xm2.to(tl.float32)

    ms = (tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) * (1.0 / 3072.0)
    r = libdevice.rsqrt(ms + eps)
    tl.store(RSTD + rows, r, mask=rm)

    w0 = tl.load(W + c0).to(tl.float32)[None, :]
    w1 = tl.load(W + c1).to(tl.float32)[None, :]
    w2 = tl.load(W + c2).to(tl.float32)[None, :]
    h0 = (x0 * r[:, None]) * w0
    h1 = (x1 * r[:, None]) * w1
    h2 = (x2 * r[:, None]) * w2
    if W32:
        tl.store(H32 + r64 + c0[None, :], h0, mask=rm[:, None])
        tl.store(H32 + r64 + c1[None, :], h1, mask=rm[:, None])
        tl.store(H32 + r64 + c2[None, :], h2, mask=rm[:, None])
    hb0 = h0.to(tl.bfloat16); hb1 = h1.to(tl.bfloat16); hb2 = h2.to(tl.bfloat16)
    if NBF >= 1:
        tl.store(HB1 + r64 + c0[None, :], hb0, mask=rm[:, None])
        tl.store(HB1 + r64 + c1[None, :], hb1, mask=rm[:, None])
        tl.store(HB1 + r64 + c2[None, :], hb2, mask=rm[:, None])
    if NBF >= 2:
        tl.store(HB2 + r64 + c0[None, :], hb0, mask=rm[:, None])
        tl.store(HB2 + r64 + c1[None, :], hb1, mask=rm[:, None])
        tl.store(HB2 + r64 + c2[None, :], hb2, mask=rm[:, None])


@triton.jit
def _fork_bwd_3x1024(X, W, RSTD, G1, G2, G32, GRES, DX, DWP, M,
                     NG16: tl.constexpr, HAS_G32: tl.constexpr, HAS_RES: tl.constexpr,
                     ROWS: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    c0 = tl.arange(0, 1024)
    c1 = 1024 + c0
    c2 = 2048 + c0
    w0 = tl.load(W + c0).to(tl.float32)[None, :]
    w1 = tl.load(W + c1).to(tl.float32)[None, :]
    w2 = tl.load(W + c2).to(tl.float32)[None, :]
    dw0 = tl.zeros([1024], dtype=tl.float32)
    dw1 = tl.zeros([1024], dtype=tl.float32)
    dw2 = tl.zeros([1024], dtype=tl.float32)

    for i in range(0, ROWS, BR):
        rows = pid * ROWS + i + tl.arange(0, BR)
        rm = rows < M
        r64 = rows.to(tl.int64)[:, None] * 3072
        r = tl.load(RSTD + rows, mask=rm, other=0.)[:, None]

        x0 = tl.load(X + r64 + c0[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        x1 = tl.load(X + r64 + c1[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        x2 = tl.load(X + r64 + c2[None, :], mask=rm[:, None], other=0.).to(tl.float32)

        g0 = tl.zeros([BR, 1024], dtype=tl.float32)
        g1_v = tl.zeros([BR, 1024], dtype=tl.float32)
        g2_v = tl.zeros([BR, 1024], dtype=tl.float32)
        if HAS_G32:
            g0 += tl.load(G32 + r64 + c0[None, :], mask=rm[:, None], other=0.)
            g1_v += tl.load(G32 + r64 + c1[None, :], mask=rm[:, None], other=0.)
            g2_v += tl.load(G32 + r64 + c2[None, :], mask=rm[:, None], other=0.)
        if NG16 >= 1:
            g0 += tl.load(G1 + r64 + c0[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            g1_v += tl.load(G1 + r64 + c1[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            g2_v += tl.load(G1 + r64 + c2[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        if NG16 >= 2:
            g0 += tl.load(G2 + r64 + c0[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            g1_v += tl.load(G2 + r64 + c1[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            g2_v += tl.load(G2 + r64 + c2[None, :], mask=rm[:, None], other=0.).to(tl.float32)

        xh0 = x0 * r; xh1 = x1 * r; xh2 = x2 * r
        gw0 = g0 * w0; gw1 = g1_v * w1; gw2 = g2_v * w2
        cdot = (tl.sum(gw0 * xh0, axis=1) + tl.sum(gw1 * xh1, axis=1) + tl.sum(gw2 * xh2, axis=1)) * (1.0 / 3072.0)
        dx0 = r * (gw0 - xh0 * cdot[:, None])
        dx1 = r * (gw1 - xh1 * cdot[:, None])
        dx2 = r * (gw2 - xh2 * cdot[:, None])
        if HAS_RES:
            dx0 += tl.load(GRES + r64 + c0[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            dx1 += tl.load(GRES + r64 + c1[None, :], mask=rm[:, None], other=0.).to(tl.float32)
            dx2 += tl.load(GRES + r64 + c2[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        tl.store(DX + r64 + c0[None, :], dx0.to(tl.bfloat16), mask=rm[:, None])
        tl.store(DX + r64 + c1[None, :], dx1.to(tl.bfloat16), mask=rm[:, None])
        tl.store(DX + r64 + c2[None, :], dx2.to(tl.bfloat16), mask=rm[:, None])
        dw0 += tl.sum(g0 * xh0, axis=0)
        dw1 += tl.sum(g1_v * xh1, axis=0)
        dw2 += tl.sum(g2_v * xh2, axis=0)

    p64 = pid.to(tl.int64) * 3072
    tl.store(DWP + p64 + c0, dw0)
    tl.store(DWP + p64 + c1, dw1)
    tl.store(DWP + p64 + c2, dw2)


# ==============================================================================
# 5. LOOPED PERSISTENT QK_BACKWARD_S (ELIMINATING 98,304 CTAs & 50 MB PQ/PK!)
# ==============================================================================
@triton.jit
def _qk_bwd_loop_one(X, W, C, S, R, G, DX, DW, pid, NR, H: tl.constexpr, T: tl.constexpr,
                     SX: tl.constexpr, SDX: tl.constexpr, D: tl.constexpr,
                     ROWS: tl.constexpr, BM: tl.constexpr):
    cols = tl.arange(0, D // 2)
    w0 = tl.load(W + cols).to(tl.float32)
    w1 = tl.load(W + cols + D // 2).to(tl.float32)
    dw0 = tl.zeros([D // 2], dtype=tl.float32)
    dw1 = tl.zeros([D // 2], dtype=tl.float32)
    for i in range(0, ROWS, BM):
        rows = pid * ROWS + i + tl.arange(0, BM)
        ok = rows < NR
        r64 = rows.to(tl.int64)
        xo = (r64 // H)[:, None] * SX + (r64 % H)[:, None] * D + cols[None, :]
        x0 = tl.load(X + xo, ok[:, None], 0).to(tl.float32)
        x1 = tl.load(X + xo + D // 2, ok[:, None], 0).to(tl.float32)
        go = r64[:, None] * D + cols[None, :]
        g0 = tl.load(G + go, ok[:, None], 0).to(tl.float32)
        g1 = tl.load(G + go + D // 2, ok[:, None], 0).to(tl.float32)
        ro = ((r64 // H) % T)[:, None] * (D // 2) + cols[None, :]
        co = tl.load(C + ro, ok[:, None], 0).to(tl.float32)
        si = tl.load(S + ro, ok[:, None], 0).to(tl.float32)
        dz0 = g0 * co + g1 * si
        dz1 = g1 * co - g0 * si
        r = tl.load(R + r64, ok, 0)
        du0, du1 = dz0 * w0[None, :], dz1 * w1[None, :]
        dot = tl.sum(du0 * x0 + du1 * x1, 1) / D
        corr = dot * r * r
        dx0 = r[:, None] * (du0 - x0 * corr[:, None])
        dx1 = r[:, None] * (du1 - x1 * corr[:, None])
        do = (r64 // H)[:, None] * SDX + (r64 % H)[:, None] * D + cols[None, :]
        tl.store(DX + do, dx0.to(tl.bfloat16), ok[:, None])
        tl.store(DX + do + D // 2, dx1.to(tl.bfloat16), ok[:, None])
        dw0 += tl.sum(dz0 * x0 * r[:, None], 0)
        dw1 += tl.sum(dz1 * x1 * r[:, None], 0)
    tl.store(DW + pid * D + cols, dw0)
    tl.store(DW + pid * D + cols + D // 2, dw1)


@triton.jit
def _qk_bwd_loop(Q, K, WQ, WK, C, S, RQ, RK, GQ, GK, DQ, DK, DWQ, DWK, NQ, NK,
                 HQ: tl.constexpr, HK: tl.constexpr, T: tl.constexpr,
                 SQ: tl.constexpr, SK: tl.constexpr, SDQ: tl.constexpr, SDK: tl.constexpr,
                 D: tl.constexpr, ROWS: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    nq = tl.cdiv(NQ, ROWS)
    if pid < nq:
        _qk_bwd_loop_one(Q, WQ, C, S, RQ, GQ, DQ, DWQ, pid, NQ, HQ, T, SQ, SDQ, D, ROWS, BM)
    else:
        _qk_bwd_loop_one(K, WK, C, S, RK, GK, DK, DWK, pid - nq, NK, HK, T, SK, SDK, D, ROWS, BM)


def main():
    torch.manual_seed(42)
    dev = 'cuda'
    import moe_fp8 as M
    import fused_bwd_recompute_proto as FBR
    import deepopt_fork as DF
    import deepopt_attn as DA
    import qk_norm_rope as QK

    report = {}
    N = 49152
    D = 3072
    E, k, Fd = 80, 2, 768
    Mp = N * k + 128 * E  # 108544

    # 1. gather_quant
    x = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
    src = torch.randint(0, N + 1, (Mp,), device=dev, dtype=torch.int64)
    xp_ref, xq_ref, s_ref = M.gather_quant(x, src, keep_bf16=True)
    base_gq_f = bench_ms(lambda: M.gather_quant(x, src, keep_bf16=False))
    base_gq_t = bench_ms(lambda: M.gather_quant(x, src, keep_bf16=True))

    best_gq = {}
    for br in (2, 4, 8):
        for nw in (4, 8):
            xp = torch.empty(Mp, D, device=dev, dtype=torch.bfloat16)
            xq = torch.empty(Mp, D, device=dev, dtype=torch.float8_e4m3fn)
            s = torch.empty(Mp, device=dev, dtype=torch.float32)
            _gather_quant_3x1024[(triton.cdiv(Mp, br),)](x, src, xp, xq, s, N, Mp, BR=br, KEEP_BF16=True, num_warps=nw)
            exact_xp = bool(torch.equal(xp, xp_ref))
            exact_xq = bool(torch.equal(xq.view(torch.uint8), xq_ref.view(torch.uint8)))
            exact_s = bool(torch.equal(s, s_ref))
            tf = bench_ms(lambda: _gather_quant_3x1024[(triton.cdiv(Mp, br),)](x, src, xq, xq, s, N, Mp, BR=br, KEEP_BF16=False, num_warps=nw))
            tt = bench_ms(lambda: _gather_quant_3x1024[(triton.cdiv(Mp, br),)](x, src, xp, xq, s, N, Mp, BR=br, KEEP_BF16=True, num_warps=nw))
            best_gq[f'br{br}_w{nw}'] = {'fwd_ms': tf, 'bwd_ms': tt, 'sum_ms': round(tf + tt, 4), 'exact': (exact_xp and exact_xq and exact_s)}
    report['gather_quant'] = {'base_fwd_ms': base_gq_f, 'base_bwd_ms': base_gq_t, 'base_sum_ms': round(base_gq_f + base_gq_t, 4), 'cands': best_gq}

    # 2. combine_rows (+ fused add2)
    o = torch.randn(Mp, D, device=dev, dtype=torch.bfloat16)
    inv = torch.randint(0, Mp, (N * k,), device=dev, dtype=torch.int64)
    sh = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
    xm = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
    y_ref = M.combine_rows(o, inv, N, k)
    add2_ref = xm + (y_ref + sh)
    base_comb = bench_ms(lambda: M.combine_rows(o, inv, N, k))
    base_comb_add2 = bench_ms(lambda: xm + (M.combine_rows(o, inv, N, k) + sh))

    best_comb = {}
    for R_t in (4, 8, 16):
        for BD_t in (512, 1024):
            if D % BD_t != 0:
                continue
            for nw in (4, 8):
                y = torch.empty_like(y_ref)
                _combine_rows_wide[(triton.cdiv(N, R_t), D // BD_t)](o, inv, sh, xm, y, N, D, k, R=R_t, BD=BD_t, FUSE_ADD2=False, num_warps=nw)
                ex1 = bool(torch.equal(y, y_ref))
                y2 = torch.empty_like(y_ref)
                _combine_rows_wide[(triton.cdiv(N, R_t), D // BD_t)](o, inv, sh, xm, y2, N, D, k, R=R_t, BD=BD_t, FUSE_ADD2=True, num_warps=nw)
                ex2 = bool(torch.equal(y2, add2_ref))
                tc = bench_ms(lambda: _combine_rows_wide[(triton.cdiv(N, R_t), D // BD_t)](o, inv, sh, xm, y, N, D, k, R=R_t, BD=BD_t, FUSE_ADD2=False, num_warps=nw))
                tca = bench_ms(lambda: _combine_rows_wide[(triton.cdiv(N, R_t), D // BD_t)](o, inv, sh, xm, y2, N, D, k, R=R_t, BD=BD_t, FUSE_ADD2=True, num_warps=nw))
                best_comb[f'R{R_t}_BD{BD_t}_w{nw}'] = {'plain_ms': tc, 'fuse_add2_ms': tca, 'exact_plain': ex1, 'exact_add2': ex2}
    report['combine_rows'] = {'base_plain_ms': base_comb, 'base_plus_eager_add2_ms': base_comb_add2, 'cands': best_comb}

    # 3. swiglu_quant & bwd_recompute
    h = torch.randn(Mp, 2 * Fd, device=dev, dtype=torch.bfloat16)
    wp = torch.randn(Mp, 1, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(Mp, Fd, device=dev, dtype=torch.bfloat16)
    yq_ref, sy_ref = M.swiglu_quant(h, wp)
    y_r, dh_r, dhq_r, sdh_r, dwp_r = FBR.fused_bwd_recompute(h, wp, dy)
    base_sq = bench_ms(lambda: M.swiglu_quant(h, wp))
    base_br = bench_ms(lambda: FBR.fused_bwd_recompute(h, wp, dy))

    best_sw = {}
    for bm in (2, 4, 8):
        for nw in (4, 8):
            yq = torch.empty_like(yq_ref); sy = torch.empty_like(sy_ref)
            _swiglu_quant_3x256[(triton.cdiv(Mp, bm),)](h, wp, yq, sy, Mp, BM=bm, num_warps=nw)
            ex_sq = bool(torch.equal(yq.view(torch.uint8), yq_ref.view(torch.uint8)) and torch.equal(sy, sy_ref))

            yb = torch.empty_like(y_r); dhb = torch.empty_like(dh_r); dhqb = torch.empty_like(dhq_r)
            sdhb = torch.empty_like(sdh_r); dwpb = torch.empty_like(dwp_r)
            _bwd_recompute_3x256[(triton.cdiv(Mp, bm),)](h, wp, dy, yb, dhb, dhqb, sdhb, dwpb, Mp, BM=bm, num_warps=nw)
            ex_br = bool(torch.equal(yb, y_r) and torch.equal(dhb, dh_r) and torch.equal(dhqb.view(torch.uint8), dhq_r.view(torch.uint8)) and torch.equal(sdhb, sdh_r))
            dwp_rel = float((dwpb - dwp_r).abs().max() / dwp_r.abs().max())

            tsq = bench_ms(lambda: _swiglu_quant_3x256[(triton.cdiv(Mp, bm),)](h, wp, yq, sy, Mp, BM=bm, num_warps=nw))
            tbr = bench_ms(lambda: _bwd_recompute_3x256[(triton.cdiv(Mp, bm),)](h, wp, dy, yb, dhb, dhqb, sdhb, dwpb, Mp, BM=bm, num_warps=nw))
            best_sw[f'bm{bm}_w{nw}'] = {'sq_ms': tsq, 'br_ms': tbr, 'sum_ms': round(tsq + tbr, 4), 'exact_sq': ex_sq, 'exact_br_tensors': ex_br, 'dwp_rel': dwp_rel}
    report['swiglu_pack'] = {'base_sq_ms': base_sq, 'base_br_ms': base_br, 'base_sum_ms': round(base_sq + base_br, 4), 'cands': best_sw}

    # 4. fork_fwd & fork_bwd
    w_norm = torch.randn(D, device=dev, dtype=torch.float32)
    a_in = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
    g1 = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
    g2 = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
    g32 = torch.randn(N, D, device=dev, dtype=torch.float32)
    gres = torch.randn(N, D, device=dev, dtype=torch.bfloat16)

    _, _, hb_ref2, rstd_ref2 = DF._launch_fwd(x, None, w_norm, 2, False)
    xm_ref3, h32_ref3, hb_ref3, rstd_ref3 = DF._launch_fwd(x, a_in, w_norm, 2, True)
    dx_ref2, dw_ref2 = DF._launch_bwd(x, w_norm, rstd_ref2, [g1, g2], None, None)
    dx_ref3, dw_ref3 = DF._launch_bwd(xm_ref3, w_norm, rstd_ref3, [g1, g2], g32, gres, DF.BWD3_ROWS, DF.BWD3_BR, DF.BWD3_WARPS)

    base_f2 = bench_ms(lambda: DF._launch_fwd(x, None, w_norm, 2, False))
    base_f3 = bench_ms(lambda: DF._launch_fwd(x, a_in, w_norm, 2, True))
    base_b2 = bench_ms(lambda: DF._launch_bwd(x, w_norm, rstd_ref2, [g1, g2], None, None))
    base_b3 = bench_ms(lambda: DF._launch_bwd(xm_ref3, w_norm, rstd_ref3, [g1, g2], g32, gres, DF.BWD3_ROWS, DF.BWD3_BR, DF.BWD3_WARPS))

    best_fork = {'fwd': {}, 'bwd2': {}, 'bwd3': {}}
    for br in (2, 4, 8):
        for nw in (4, 8):
            hb1 = torch.empty_like(x); hb2 = torch.empty_like(x); rstd = torch.empty(N, device=dev, dtype=torch.float32)
            xm_t = torch.empty_like(x); h32_t = torch.empty(N, D, device=dev, dtype=torch.float32)
            _fork_fwd_3x1024[(triton.cdiv(N, br),)](x, x, w_norm, x, rstd, hb1, hb2, rstd, N, EPS32, HAS_A=False, W32=False, NBF=1, BR=br, num_warps=nw)
            ulps_f2 = int((hb1.view(torch.int16) - hb_ref2[0].view(torch.int16)).abs().max().item())
            tf2_nbf1 = bench_ms(lambda: _fork_fwd_3x1024[(triton.cdiv(N, br),)](x, x, w_norm, x, rstd, hb1, hb2, rstd, N, EPS32, HAS_A=False, W32=False, NBF=1, BR=br, num_warps=nw))
            tf2_nbf2 = bench_ms(lambda: _fork_fwd_3x1024[(triton.cdiv(N, br),)](x, x, w_norm, x, rstd, hb1, hb2, rstd, N, EPS32, HAS_A=False, W32=False, NBF=2, BR=br, num_warps=nw))
            tf3_nbf1 = bench_ms(lambda: _fork_fwd_3x1024[(triton.cdiv(N, br),)](x, a_in, w_norm, xm_t, h32_t, hb1, hb2, rstd, N, EPS32, HAS_A=True, W32=True, NBF=1, BR=br, num_warps=nw))
            tf3_nbf2 = bench_ms(lambda: _fork_fwd_3x1024[(triton.cdiv(N, br),)](x, a_in, w_norm, xm_t, h32_t, hb1, hb2, rstd, N, EPS32, HAS_A=True, W32=True, NBF=2, BR=br, num_warps=nw))
            best_fork['fwd'][f'br{br}_w{nw}'] = {'f2_nbf1': tf2_nbf1, 'f2_nbf2': tf2_nbf2, 'f3_nbf1': tf3_nbf1, 'f3_nbf2': tf3_nbf2, 'max_ulp': ulps_f2}

    for rows_c in (16, 32, 64):
        for br in (1, 2, 4):
            if br > rows_c:
                continue
            for nw in (4, 8):
                nprog = triton.cdiv(N, rows_c)
                dx = torch.empty_like(x); dwp = torch.empty((nprog, D), device=dev, dtype=torch.float32)
                _fork_bwd_3x1024[(nprog,)](x, w_norm, rstd_ref2, g1, g2, rstd_ref2, x, dx, dwp, N, NG16=2, HAS_G32=False, HAS_RES=False, ROWS=rows_c, BR=br, num_warps=nw)
                ulp2 = int((dx.view(torch.int16) - dx_ref2.view(torch.int16)).abs().max().item())
                tb2 = bench_ms(lambda: (_fork_bwd_3x1024[(nprog,)](x, w_norm, rstd_ref2, g1, g2, rstd_ref2, x, dx, dwp, N, NG16=2, HAS_G32=False, HAS_RES=False, ROWS=rows_c, BR=br, num_warps=nw), dwp.sum(0)))
                tb3 = bench_ms(lambda: (_fork_bwd_3x1024[(nprog,)](xm_ref3, w_norm, rstd_ref3, g1, g2, g32, gres, dx, dwp, N, NG16=2, HAS_G32=True, HAS_RES=True, ROWS=rows_c, BR=br, num_warps=nw), dwp.sum(0)))
                best_fork['bwd2'][f'R{rows_c}_br{br}_w{nw}'] = {'b2_ms': tb2, 'b3_ms': tb3, 'sum_ms': round(tb2 + tb3, 4), 'max_ulp': ulp2}
    report['fork'] = {'base_f2': base_f2, 'base_f3': base_f3, 'base_b2': base_b2, 'base_b3': base_b3, 'cands': best_fork}

    # 5. QK backward loop
    HQ, HK, hd, T = 24, 8, 128, 4096
    qg2 = torch.randn(N, 2 * HQ * hd, device=dev, dtype=torch.bfloat16)
    kv2 = torch.randn(N, 2 * HK * hd, device=dev, dtype=torch.bfloat16)
    wq = torch.randn(hd, device=dev, dtype=torch.float32)
    wk = torch.randn(hd, device=dev, dtype=torch.float32)
    cos = torch.randn(T, hd // 2, device=dev, dtype=torch.float32)
    sin = torch.randn(T, hd // 2, device=dev, dtype=torch.float32)
    rq = torch.rand(N * HQ, device=dev, dtype=torch.float32) + 0.5
    rk = torch.rand(N * HK, device=dev, dtype=torch.float32) + 0.5
    gq = torch.randn(N * HQ, hd, device=dev, dtype=torch.bfloat16)
    gk = torch.randn(N * HK, hd, device=dev, dtype=torch.bfloat16)
    dqg_ref = torch.zeros_like(qg2); dkv_ref = torch.zeros_like(kv2)
    nq, nk = N * HQ, N * HK

    def run_base_qk_bwd():
        pq = torch.empty((triton.cdiv(nq, 16), hd), device=dev, dtype=torch.float32)
        pk = torch.empty((triton.cdiv(nk, 16), hd), device=dev, dtype=torch.float32)
        DA._qk_backward_s[(pq.shape[0] + pk.shape[0],)](qg2, kv2, wq, wk, cos, sin, rq, rk, gq, gk, dqg_ref, dkv_ref, pq, pk, nq, nk, HQ, HK, T, 2*HQ*hd, 2*HK*hd, 2*HQ*hd, 2*HK*hd, hd, 16, num_warps=4)
        return QK._reduce_dw(pq, wq), QK._reduce_dw(pk, wk)

    dwq_ref, dwk_ref = run_base_qk_bwd()
    base_qk = bench_ms(run_base_qk_bwd)

    best_qk = {}
    for rows_c in (128, 256, 512, 1024):
        for bm in (16, 32, 64):
            if bm > rows_c:
                continue
            for nw in (4, 8):
                dqg_t = torch.zeros_like(qg2); dkv_t = torch.zeros_like(kv2)
                pq = torch.empty((triton.cdiv(nq, rows_c), hd), device=dev, dtype=torch.float32)
                pk = torch.empty((triton.cdiv(nk, rows_c), hd), device=dev, dtype=torch.float32)
                _qk_bwd_loop[(pq.shape[0] + pk.shape[0],)](qg2, kv2, wq, wk, cos, sin, rq, rk, gq, gk, dqg_t, dkv_t, pq, pk, nq, nk, HQ, HK, T, 2*HQ*hd, 2*HK*hd, 2*HQ*hd, 2*HK*hd, hd, ROWS=rows_c, BM=bm, num_warps=nw)
                ex_dq = bool(torch.equal(dqg_t, dqg_ref) and torch.equal(dkv_t, dkv_ref))
                dwq_t = pq.sum(0); dwk_t = pk.sum(0)
                dw_rel = float(max((dwq_t - dwq_ref).abs().max() / dwq_ref.abs().max(), (dwk_t - dwk_ref).abs().max() / dwk_ref.abs().max()))
                tqk = bench_ms(lambda: (
                    _qk_bwd_loop[(pq.shape[0] + pk.shape[0],)](qg2, kv2, wq, wk, cos, sin, rq, rk, gq, gk, dqg_t, dkv_t, pq, pk, nq, nk, HQ, HK, T, 2*HQ*hd, 2*HK*hd, 2*HQ*hd, 2*HK*hd, hd, ROWS=rows_c, BM=bm, num_warps=nw),
                    pq.sum(0), pk.sum(0)
                ))
                best_qk[f'R{rows_c}_bm{bm}_w{nw}'] = {'ms': tqk, 'exact_dx': ex_dq, 'dw_rel': dw_rel}
    report['qk_bwd'] = {'base_ms': base_qk, 'cands': best_qk}

    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
