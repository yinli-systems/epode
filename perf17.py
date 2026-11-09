"""Throughput patches for the take5_v4 trainer (opt-in, same math):
  fast_add: Shadow's per-parameter gradient hook adds the bf16 grad into the fp32 master grad with a vectorized
            Triton kernel (2.1x faster than torch's mixed-dtype add_, bit-identical result).
usage: import perf17; perf17.install()
"""
import keyframe_train_take5_v4 as K
from fast_add import add_bf16_into_f32_


def _hook(master):
    def h(t):
        g = t.grad
        if g.dtype == K.torch.bfloat16 and g.is_contiguous() and master.grad.is_contiguous():
            add_bf16_into_f32_(master.grad, g)
        else:
            master.grad.add_(g)
        t.grad = None
    return h


def install():
    K.Shadow._hook = staticmethod(_hook)
