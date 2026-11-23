"""Specialized softcapped hard-label CE; BF16 logits become dlogits in place.

No ignore labels, smoothing, or higher-order derivatives. FP32 online reductions
avoid a full FP32 logits/softmax tensor. Used only through the opt-in CE autograd.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import tanh

@triton.jit
def _ce(Z, TARGET, LOSS, V:tl.constexpr, CAP:tl.constexpr, TILE:tl.constexpr):
    row=tl.program_id(0)
    cols=tl.arange(0,TILE)
    ptr=Z+row.to(tl.int64)*V
    target=tl.load(TARGET+row)
    target_logit=tl.load(ptr+target).to(tl.float32)
    maxval=tl.full((),-float('inf'),tl.float32)
    denom=tl.full((),0.,tl.float32)
    for offset in range(tl.cdiv(V,TILE)):
        idx=offset*TILE+cols
        raw=tl.load(ptr+idx,idx<V,0).to(tl.float32)
        z=tl.where(idx<V,CAP*tanh(raw/CAP),-float('inf'))
        newmax=tl.maximum(maxval,tl.max(z,0))
        denom=denom*tl.exp(maxval-newmax)+tl.sum(tl.exp(z-newmax),0)
        maxval=newmax
    tl.store(LOSS+row,maxval+tl.log(denom)-CAP*tanh(target_logit/CAP))
    for offset in range(tl.cdiv(V,TILE)):
        idx=offset*TILE+cols
        raw=tl.load(ptr+idx,idx<V,0).to(tl.float32)
        u=tanh(raw/CAP)
        grad=(tl.exp(CAP*u-maxval)/denom-(idx==target).to(tl.float32))*(1-u*u)
        tl.store(ptr+idx,grad,idx<V)


def softcap_loss_grad_inplace(logits,targets,cap):
    assert logits.is_contiguous() and targets.is_contiguous()
    losses=torch.empty(len(logits),device=logits.device,dtype=torch.float32)
    _ce[(len(logits),)](logits,targets,losses,logits.shape[1],cap,16384,num_warps=16)
    return losses.sum(),logits
