"""Attention-only benchmark on the B300 (2026-11-26): cuDNN BF16 vs FP8 SDPA (fp8_dpa) for the dense 7B shape
(micro 8 x 4096, 32 heads, GQA 8, head dim 128, causal). The NVFP4 recipe has no FP8 attention backend in TE 2.21, so this checks
whether FP8 attention under an FP8 recipe (current / delayed scaling) is worth a custom FP4-linear + FP8-attention layer.
usage: attn_bench.py   prints ATTN {json} per variant"""
import json, time, torch
import transformer_engine.pytorch as te
from transformer_engine.common import recipe as R
B, S, H, KV, D = 8, 4096, 32, 8, 128
dpa = te.DotProductAttention(H, D, num_gqa_groups=KV, attention_dropout=0.0, attn_mask_type='causal', qkv_format='bshd').cuda()
q = torch.randn(B, S, H, D, device='cuda', dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(B, S, KV, D, device='cuda', dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(B, S, KV, D, device='cuda', dtype=torch.bfloat16, requires_grad=True)
g = torch.randn(B, S, H * D, device='cuda', dtype=torch.bfloat16)
for name, rec in [('bf16', None), ('fp8_current', lambda: R.Float8CurrentScaling(fp8_dpa=True)),
                  ('fp8_delayed', lambda: R.DelayedScaling(fp8_dpa=True)), ('mxfp8', lambda: R.MXFP8BlockScaling(fp8_dpa=True))]:
    try:
        r = rec() if rec else None

        def it():
            if r is None: o = dpa(q, k, v)
            else:
                with te.fp8_autocast(enabled=True, fp8_recipe=r): o = dpa(q, k, v)
            o.backward(g); q.grad = k.grad = v.grad = None
        for _ in range(3): it()
        torch.cuda.synchronize(); a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
        for _ in range(10): it()
        b.record(); torch.cuda.synchronize(); ms = a.elapsed_time(b) / 10
        print('ATTN', json.dumps(dict(variant=name, fwd_bwd_ms=round(ms, 2), per_layer_share_of_dense_step=None)), flush=True)
    except Exception as e:
        print('ATTN', json.dumps(dict(variant=name, err=f'{type(e).__name__}: {str(e)[:200]}')), flush=True)
