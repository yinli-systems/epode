#!/usr/bin/env python3
"""Logic test of the MoE Triton kernels in hf/modeling_epode.py without a GPU: TRITON_INTERPRET=1 runs them on CPU tensors.
A tiny random model (8 experts, top-2) checks route / align / up / down / combine / SwiGLU against the dense torch experts
and the prefill attention prep + gate kernels against Attn.forward. Expect ~1e-2 relative: the interpreter (triton 3.6)
truncates fp32 -> bf16 where torch and Triton on the GPU round to nearest even (measured: 50% of casts differ), and its
bf16 tl.dot is broken (the kernels use exact fp32 dots there). The decoder and flash kernels loop over runtime bounds,
which the interpreter cannot run; check_fused.py checks everything on the GPU against the torch paths.
usage: TRITON_INTERPRET=1 python check_fused_cpu.py <port dir>"""
import os, sys
assert os.environ.get('TRITON_INTERPRET') == '1', 'set TRITON_INTERPRET=1'
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME
import torch
torch.manual_seed(0)
cfg = ME.EpodeConfig(vocab_size=512, d=256, n_layer=4, n_head=4, n_kv=2, head_dim=64, n_dense=1, dense_ff=512, n_exp=8,
                     moe_top_k=2, exp_ff=128, shared_ff=256, seq=128, window=16, global_every=2)
torch.set_default_dtype(torch.bfloat16)
m = ME.EpodeForCausalLM(cfg)
torch.set_default_dtype(torch.float32)
for n, p in m.named_parameters():
    p.data.normal_(0, 0.05 if p.dim() > 1 else 0.2)
    if p.dim() < 2 or n.endswith('router'):
        p.data = (p.data.float() + (1.0 if n.endswith('weight') and p.dim() == 1 else 0.0))
for b in m.blocks:
    if b.attn.lam is not None:
        b.attn.lam.data = torch.tensor(0.3 if b.attn.layer % 2 else 0.7)
    if b.is_moe:
        b.ffn.bias.data = torch.randn(cfg.n_exp) * 0.01
m.eval()
ok = True
with torch.no_grad():
    # MoE layer: fused vs dense torch experts
    blk = m.blocks[1]
    x = torch.randn(37, cfg.d)
    sc = torch.sigmoid(torch.nn.functional.linear(x, blk.ffn.router.float()))
    idx = torch.topk(sc + blk.ffn.bias.float(), cfg.moe_top_k, -1).indices
    w = sc.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
    ref = blk.ffn._experts_dense(x.to(torch.bfloat16), idx, w) + blk.ffn.shared(x).float()
    out, wt = ME._moe_routed(blk.ffn, x.contiguous(), x.to(torch.bfloat16))
    sh = ME._mlp_fused(blk.ffn.shared, x.to(torch.bfloat16))
    y = torch.empty_like(x)
    ME._k_combine[(x.size(0),)](out, wt, sh, y, y, y, y, y, wt, ME._EPS, D=cfg.d, K=cfg.moe_top_k, RESID=False, HAS_INV=False)
    rel = ((y - ref).norm() / ref.norm()).item()
    print('MOE rel diff fused vs dense %.2e (interpreter truncates bf16 casts: ~1e-2)' % rel); ok &= rel < 1e-2
    # prefill attention prep + gate (_k_prep_seq, _k_gate_seq) through Attn._forward_fused with SDPA, vs Attn.forward
    B, T = 2, 9
    am = torch.ones(B, T, dtype=torch.long); am[1, :3] = 0
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    mg, ml = m._masks(am, B, T, 0, 'cpu')
    inv = ME._rope(cfg, cfg.rope_theta, 'cpu')
    v1r = v1f = None
    for layer in (0, 1):
        a = m.blocks[layer].attn
        x = torch.randn(B, T, cfg.d)
        yr, v1r_ = a.forward(x, pos, inv, ml, v1r, None)
        yf, v1f_ = a._forward_fused(x, pos, inv, ml, v1f, None)
        rel = ((yf.float() - yr).norm() / yr.norm()).item()
        print('ATTN layer %d fused prep+gate vs torch: rel %.2e' % (layer, rel)); ok &= rel < 2e-2
        v1r, v1f = v1r_, v1f_
print('CPU_CHECK', 'OK' if ok else 'FAIL')
