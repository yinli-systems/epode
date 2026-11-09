"""fp32 += bf16 at memory bandwidth. torch's mixed-dtype add_ takes the unvectorized type-promotion path (~40% of
bandwidth on B300); this kernel loads 16-byte vectors of both and converts in registers."""
import torch, triton
import triton.language as tl


@triton.jit
def _add_bf16_into_f32(O, G, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(O + i, tl.load(O + i, mask=m) + tl.load(G + i, mask=m).to(tl.float32), mask=m)


def add_bf16_into_f32_(out, g):
    assert out.dtype == torch.float32 and g.dtype == torch.bfloat16 and out.is_contiguous() and g.is_contiguous() and out.numel() == g.numel()
    n = out.numel(); B = 8192
    _add_bf16_into_f32[(triton.cdiv(n, B),)](out, g, n, BLOCK=B, num_warps=8)
    return out
