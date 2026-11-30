import torch, inspect
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor
print(inspect.signature(MXFP8Quantizer.__init__))
q = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
print({k: v for k, v in vars(q).items() if not k.startswith('__')})
x = torch.randn(256, 3072, device='cuda').bfloat16()
t = q(x)
for k in ('_rowwise_data', '_rowwise_scale_inv', '_columnwise_data', '_columnwise_scale_inv'):
    v = getattr(t, k, None); print(k, None if v is None else (tuple(v.shape), v.dtype, v.stride()))
print([a for a in dir(t) if 'swizz' in a.lower() or 'gemm' in a.lower()])
print(getattr(t, '_with_gemm_swizzled_scales', 'n/a'), getattr(q, 'optimize_for_gemm', 'n/a'))
print(inspect.signature(MXFP8Tensor.__new__))
