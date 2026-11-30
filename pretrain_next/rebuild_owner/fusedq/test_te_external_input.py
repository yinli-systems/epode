#!/usr/bin/env python3
"""Does te.Linear (TE 2.21, MXFP8BlockScaling, the te_hook path) give bit-identical y / dx / dW when its input arrives
already quantized by fusedq.mxfp8_triton (compact scales) instead of BF16? Cases: full MXFP8 (qg/sw13 style: needs
row+col) and mxfp8_fwd (o/sw2 style: backward_override high_precision -> BF16 input must still be available).
Also times TE's own path vs external-input path (quantize excluded)."""
import json, sys, torch
sys.path.insert(0, '/opt/pretrain_next/rebuild_owner/fusedq')
import mxfp8_triton as MT
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.common import recipe as R
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor, MXFP8Quantizer
torch.manual_seed(0)
res = {}
for name, rec_ in (('mxfp8', R.MXFP8BlockScaling()), ('mxfp8_fwd', R.MXFP8BlockScaling(backward_override='high_precision'))):
    for (K, N) in ((3072, 3072), (1536, 3072)):
        M = 14 * 4096 // 4
        lin = te.Linear(K, N, bias=False, params_dtype=torch.bfloat16, device='cuda')
        x = (torch.randn(M, K, device='cuda') * .5).bfloat16(); gy = (torch.randn(M, N, device='cuda') * 1e-2).bfloat16()
        def run(inp):
            lin.weight.grad = None
            xi = inp.detach().requires_grad_(True) if not isinstance(inp, MXFP8Tensor) else inp
            with te.autocast(enabled=True, recipe=rec_):
                y = lin(xi, is_first_microbatch=True)
            y.backward(gy)
            return y.detach(), (xi.grad if isinstance(xi, torch.Tensor) and not isinstance(xi, MXFP8Tensor) else None), lin.weight.grad.detach().clone()
        y0, dx0, dw0 = run(x)
        qd = MT.quantize(x, rowwise=True, columnwise=True)
        try:
            xq = MXFP8Tensor(shape=x.shape, dtype=torch.bfloat16, rowwise_data=qd['row'][0].view(torch.uint8), rowwise_scale_inv=qd['row'][1],
                             columnwise_data=qd['col'][0].view(torch.uint8), columnwise_scale_inv=qd['col'][1],
                             fp8_dtype=tex.DType.kFloat8E4M3, quantizer=MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3), with_gemm_swizzled_scales=False,
                             requires_grad=True)
            y1, dx1, dw1 = run(xq)
            dx1 = xq.grad
            r = dict(y=torch.equal(y0.view(torch.int16), y1.view(torch.int16)), dw=torch.equal(dw0, dw1),
                     dx=(dx1 is not None and torch.equal(dx0.view(torch.int16), dx1.view(torch.int16))))
        except Exception as e:
            r = dict(error=repr(e)[:300])
        res[f'{name}_K{K}_N{N}'] = r
        print(json.dumps({f'{name}_K{K}_N{N}': r}), flush=True)
