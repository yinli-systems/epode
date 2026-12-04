#!/usr/bin/env python3
"""port_np2.py SRC DST.
Ports the autoopt np2 patch (pretrain_next/autoopt/np2/np2.diff, validated 12-02 on Note / Verse / Canto: 2.8-4x faster, lm-eval
per-question no regression) onto the flagship engine copy (saga_expand20b/engine/modeling_epode.py, md5 622945a1):
  * row kernels _k_rms / _k_embed_rms / _k_combine: DP = next power of two >= D, lanes >= D masked (load 0, no store), so the
    sums are the same for any D (flagship d = 3072)
  * _k_flash: when G = HQ/HK does not divide BM (flagship G = 6), the last BM - BT*G rows belong to no token -> masked
  * _moe_grouped_triton: column tiles halved until they divide the widths (exp_ff 768, d 3072 already divide; kept as a guard)
Every edit must apply exactly the expected number of times, else the script stops."""
import re, sys
src, dst = sys.argv[1:3]; s = open(src).read()
def sub(old, new, n=1):
    global s
    c = s.count(old); assert c == n, (c, n, old[:80]); s = s.replace(old, new)
s = '"""[np2 port 2026-12-04: row kernels take DP = next pow2 of D with masks; _k_flash masks rows past BT*G]\n' + s[3:]
# _k_rms
sub("def _k_rms(X, A, W, XO, H32, H16, eps, D: tl.constexpr, HAS_A: tl.constexpr, OUT32: tl.constexpr, OUT16: tl.constexpr):",
    "def _k_rms(X, A, W, XO, H32, H16, eps, D: tl.constexpr, HAS_A: tl.constexpr, OUT32: tl.constexpr, OUT16: tl.constexpr,\n               DP: tl.constexpr):")
sub("""        r = tl.program_id(0).to(tl.int64) * D
        o = tl.arange(0, D)
        x = tl.load(X + r + o)
        if HAS_A:
            x = x + tl.load(A + r + o).to(tl.float32)
            tl.store(XO + r + o, x)
        h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o)
        if OUT32:
            tl.store(H32 + r + o, h)
        if OUT16:
            tl.store(H16 + r + o, h.to(tl.bfloat16))""",
"""        r = tl.program_id(0).to(tl.int64) * D
        o = tl.arange(0, DP)                     # np2: DP = next power of two >= D, lanes >= D masked: same sums for any D
        m = o < D
        x = tl.load(X + r + o, mask=m, other=0.0)
        if HAS_A:
            x = x + tl.load(A + r + o, mask=m, other=0.0).to(tl.float32)
            tl.store(XO + r + o, x, mask=m)
        h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o, mask=m, other=0.0)
        if OUT32:
            tl.store(H32 + r + o, h, mask=m)
        if OUT16:
            tl.store(H16 + r + o, h.to(tl.bfloat16), mask=m)""")
# _k_embed_rms
sub("def _k_embed_rms(TOK, EMB, W, XO, H16, scale, eps, D: tl.constexpr):",
    "def _k_embed_rms(TOK, EMB, W, XO, H16, scale, eps, D: tl.constexpr, DP: tl.constexpr):")
sub("""        o = tl.arange(0, D)
        x = tl.load(EMB + tl.load(TOK + b).to(tl.int64) * D + o).to(tl.float32) * scale
        tl.store(XO + b * D + o, x)
        h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o)
        tl.store(H16 + b * D + o, h.to(tl.bfloat16))""",
"""        o = tl.arange(0, DP)
        m = o < D
        x = tl.load(EMB + tl.load(TOK + b).to(tl.int64) * D + o, mask=m, other=0.0).to(tl.float32) * scale
        tl.store(XO + b * D + o, x, mask=m)
        h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o, mask=m, other=0.0)
        tl.store(H16 + b * D + o, h.to(tl.bfloat16), mask=m)""")
# _k_combine
sub("""    def _k_combine(OUT, WT, SH, X, W, XO, H16, Y, INV, eps, D: tl.constexpr, K: tl.constexpr, RESID: tl.constexpr,
                   HAS_INV: tl.constexpr):""",
"""    def _k_combine(OUT, WT, SH, X, W, XO, H16, Y, INV, eps, D: tl.constexpr, K: tl.constexpr, RESID: tl.constexpr,
                   HAS_INV: tl.constexpr, DP: tl.constexpr):""")
sub("""        o = tl.arange(0, D)
        y = tl.zeros([D], dtype=tl.float32)""", """        o = tl.arange(0, DP)
        m = o < D
        y = tl.zeros([DP], dtype=tl.float32)""")
sub("""            y += tl.load(WT + t * K + j) * tl.load(OUT + row * D + o).to(tl.float32)
        y = y + tl.load(SH + t * D + o).to(tl.float32)
        if RESID:
            x = tl.load(X + t * D + o) + y
            tl.store(XO + t * D + o, x)
            h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o)
            tl.store(H16 + t * D + o, h.to(tl.bfloat16))
        else:
            tl.store(Y + t * D + o, y)""",
"""            y += tl.load(WT + t * K + j) * tl.load(OUT + row * D + o, mask=m, other=0.0).to(tl.float32)
        y = y + tl.load(SH + t * D + o, mask=m, other=0.0).to(tl.float32)
        if RESID:
            x = tl.load(X + t * D + o, mask=m, other=0.0) + y
            tl.store(XO + t * D + o, x, mask=m)
            h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o, mask=m, other=0.0)
            tl.store(H16 + t * D + o, h.to(tl.bfloat16), mask=m)
        else:
            tl.store(Y + t * D + o, y, mask=m)""")
# _k_flash rows past BT*G
sub("""        h = hk * G + r % G
        mm = t < T
        qs = past + t""", """        h = hk * G + r % G
        mm = (t < T) & (r < BT * G)   # np2: when G does not divide BM, the last BM - BT*G rows belong to no token
        qs = past + t""")
# grouped GEMM tiles divide the widths
sub("""    T, D, FF, E, K = h32.size(0), c.d, c.exp_ff, c.n_exp, c.moe_top_k
    dev, BM = h32.device, g['BM']""", """    T, D, FF, E, K = h32.size(0), c.d, c.exp_ff, c.n_exp, c.moe_top_k
    dev, BM = h32.device, g['BM']
    for key, width in (('BNU', FF), ('BND', D)):   # np2: the grid has FF // BNU and D // BND column tiles
        while width % g[key]:
            g[key] //= 2
    if FF % g['BK'] or D % g['BK']:
        raise ValueError(f'BK {g["BK"]} does not divide F={FF} / D={D}')""")
# call sites: add DP=_np2(<D expr>) next to D=<D expr>
n = 0
out = []
for line in s.split("\n"):
    if re.search(r"_k_(rms|combine|embed_rms)\[", line):
        line, k = re.subn(r"\bD=(c\.d|D|shp\[-1\])([,)])", r"D=\1, DP=_np2(\1)\2", line); assert k == 1, line; n += 1
    out.append(line)
s = "\n".join(out); assert n == 13, n   # combine 4, rms 8, embed 1
open(dst, "w").write(s); print("NP2_PORT_OK call sites", n)
