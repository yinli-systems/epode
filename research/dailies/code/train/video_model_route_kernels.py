"""Coalesced gather/reduce kernels, preserving dropless padded expert layout.

Lanes span hidden dimensions; the eight expert slots are the reduction axis.
This avoids assigning adjacent lanes to unrelated expert rows.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _reduce(X, INDEX, Y, N:tl.constexpr, D:tl.constexpr, K:tl.constexpr, BLOCK:tl.constexpr):
    flat=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    token=flat//D
    col=flat%D
    slot=tl.arange(0,K)
    row=tl.load(INDEX+token[None,:]*K+slot[:,None],token[None,:]<N,0)
    vals=tl.load(X+row*D+col[None,:],token[None,:]<N,0).to(tl.float32)
    result=tl.sum(vals,axis=0)
    tl.store(Y+flat,result,flat<N*D)

@triton.jit
def _gather(X, SRC, Y, N:tl.constexpr, M:tl.constexpr, D:tl.constexpr, BLOCK:tl.constexpr):
    flat=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=flat//D
    col=flat%D
    source=tl.load(SRC+row,row<M,N)
    val=tl.load(X+source*D+col,(row<M)&(source<N),0)
    tl.store(Y+flat,val,flat<M*D)


def gather_reduce(x,index,k):
    n=index.numel()//k;d=x.shape[1]
    # Baseline Inductor keeps the reduction in FP32 through the residual/shared sum.
    # Rounding this intermediate to BF16 introduces an extra rounding boundary.
    out=torch.empty((n,d),device=x.device,dtype=torch.float32)
    _reduce[(triton.cdiv(n*d,1024),)](x,index,out,n,d,k,1024,num_warps=4)
    return out


def gather_pad(x,source,dtype=None):
    n,d=x.shape;m=source.numel()
    out=torch.empty((m,d),device=x.device,dtype=x.dtype if dtype is None else dtype)
    _gather[(triton.cdiv(m*d,1024),)](x,source,out,n,m,d,1024,num_warps=4)
    return out
