"""REBUILT 2026-11-30 (original lost in the /opt wipe; interface and acceptance from the records:
deepopt/tools/test_tq_gpu.py, deepopt/results/dp_unit_tq.json, exact_transpose_runtime.py).

Fused transpose + row-wise FP8 quantisation of an expert weight, bit-identical to the unfused path
    wt = w.transpose(1, 2).contiguous()                  # (E, I, O)
    q, s = fp8_grouped.quant_rows(wt.reshape(E * I, O))  # q (E*I, O) e4m3, s (E*I,) fp32
quant_rows per output row: amax = max |x| (fp32, a max -> order independent), s = max(amax, 1e-12) / 448.0,
q = (x_fp32 / s).to(e4m3) (round-to-nearest-even, saturating cast as Triton's .to(tl.float8e4nv)).
This kernel evaluates exactly the same expressions on the same fp32 values; only the memory walk differs.

quant_transpose(w (E, O, I) bf16 contiguous, tile) -> (q (E, I, O) float8_e4m3fn, s (E, I) float32)
tile names: i<BI>_o<BO>_w<num_warps>: BI output rows (= input columns) per program, O walked in BO chunks.
"""
import torch
import triton
import triton.language as tl

TILES = ('i16_o512_w8', 'i32_o256_w8')


def _parse(tile):
    if tile not in TILES:
        raise ValueError('unknown_tile:' + str(tile))
    i, o, w = tile.split('_')
    return int(i[1:]), int(o[1:]), int(w[1:])


@triton.jit
def _tq(W, Q, S, O, I, BI: tl.constexpr, BO: tl.constexpr):
    e = tl.program_id(0)
    i = tl.program_id(1) * BI + tl.arange(0, BI)
    im = i < I
    base = e.to(tl.int64) * O * I
    amax = tl.zeros((BI,), dtype=tl.float32)
    for o0 in range(0, O, BO):
        o = o0 + tl.arange(0, BO)
        m = im[:, None] & (o[None, :] < O)
        x = tl.load(W + base + o[None, :].to(tl.int64) * I + i[:, None], mask=m, other=0.).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
    s = tl.maximum(amax, 1e-12) / 448.0
    tl.store(S + e.to(tl.int64) * I + i, s, mask=im)
    for o0 in range(0, O, BO):
        o = o0 + tl.arange(0, BO)
        m = im[:, None] & (o[None, :] < O)
        x = tl.load(W + base + o[None, :].to(tl.int64) * I + i[:, None], mask=m, other=0.).to(tl.float32)
        tl.store(Q + base + i[:, None].to(tl.int64) * O + o[None, :], (x / s[:, None]).to(tl.float8e4nv), mask=m)


def quant_transpose(w, tile='i32_o256_w8'):
    if w.dtype != torch.bfloat16 or w.ndim != 3 or not w.is_contiguous():
        raise ValueError('quant_transpose_requires_contiguous_bf16_EOI')
    BI, BO, NW = _parse(tile)
    E, O, I = w.shape
    q = torch.empty((E, I, O), device=w.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((E, I), device=w.device, dtype=torch.float32)
    _tq[(E, triton.cdiv(I, BI))](w, q, s, O, I, BI=BI, BO=BO, num_warps=NW)
    return q, s
