"""CPU exchange fusion with explicitly controlled floating-point contraction.

Native PyTorch add_(alpha=...) contracts multiply-add. Decode/local must use FMA
as well; quantization must keep divide-by-127 dynamic and contraction disabled.
Tests require bitwise equality of output, int8 bytes, scales and error residual.
"""
import torch

@torch.compile(options={'cpp.enable_floating_point_contract_flag':'fast'})
def accumulate_local(out,source,weight):
    out.add_(source.float()*weight)

@torch.compile(options={'cpp.enable_floating_point_contract_flag':'fast'})
def accumulate_node(out,q,scale,weight):
    expanded=(q.float().view(-1,256)*scale[:,None]).view(-1)
    out.add_(expanded[:out.numel()]*weight)

@torch.compile(options={'cpp.enable_floating_point_contract_flag':'off'})
def quantize_node(g,divisor):
    blocks=g.view(-1,256)
    scales=blocks.abs().amax(1).clamp(min=1e-30)/divisor
    q=torch.round(blocks/scales[:,None]).clamp(-127,127).to(torch.int8)
    residual=g-(q.float()*scales[:,None]).view(-1)
    return q.reshape(-1),scales,residual
