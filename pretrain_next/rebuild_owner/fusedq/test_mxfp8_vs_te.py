#!/usr/bin/env python3
"""Bit-exactness of fusedq/mxfp8_triton.quantize vs TE 2.21 MXFP8Quantizer (compact scales), row and column, on
random, heavy-tailed, all-zero blocks, exact powers of two, values at the e4m3 rounding boundaries, tiny/subnormal BF16."""
import json, sys, torch
sys.path.insert(0, '/opt/pretrain_next/rebuild_owner/fusedq')
import mxfp8_triton as MT
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
q = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
def cases():
    g = torch.Generator(device='cuda').manual_seed(0)
    M, K = 512, 3072
    yield 'randn', torch.randn(M, K, device='cuda', generator=g).bfloat16()
    yield 'heavy', (torch.randn(M, K, device='cuda', generator=g) * torch.exp(torch.randn(M, K, device='cuda', generator=g) * 3)).bfloat16()
    z = torch.randn(M, K, device='cuda', generator=g).bfloat16(); z[:64] = 0; z[:, :32] = 0; yield 'zeros', z
    p = torch.exp2(torch.randint(-20, 20, (M, K), device='cuda', generator=g).float()).bfloat16(); yield 'pow2', p
    b = torch.randn(M, K, device='cuda', generator=g).bfloat16() * 448.0; yield 'x448', b
    t = (torch.randn(M, K, device='cuda', generator=g) * 1e-38).bfloat16(); yield 'tiny', t
    m = torch.randn(M, K, device='cuda', generator=g).bfloat16(); m[::7] *= 1e30; m[1::7] *= 1e-30; yield 'mixed', m
    for s in range(8):
        yield f'act{s}', (torch.randn(14 * 4096 // 8, K, device='cuda', generator=g) * (0.05 * (s + 1))).bfloat16()
res, ok = {}, True
for name, x in cases():
    t = q(x); mine = MT.quantize(x, rowwise=True, columnwise=True)
    M, K = x.shape
    def u8(a): return a.view(torch.uint8) if a.dtype != torch.uint8 else a
    rd = torch.equal(u8(mine['row'][0]), u8(t._rowwise_data)); rs = torch.equal(mine['row'][1], t._rowwise_scale_inv[:M, :K // 32])
    cd = torch.equal(u8(mine['col'][0]), u8(t._columnwise_data)); cs = torch.equal(mine['col'][1], t._columnwise_scale_inv[:M // 32, :K])
    res[name] = dict(row_data=rd, row_scale=rs, col_data=cd, col_scale=cs,
                     te_row_scale_shape=list(t._rowwise_scale_inv.shape), te_col_scale_shape=list(t._columnwise_scale_inv.shape))
    ok &= rd and rs and cd and cs
    print(json.dumps({name: res[name]}), flush=True)
print(json.dumps(dict(event='mxfp8_bitexact_done', passed=ok)))
