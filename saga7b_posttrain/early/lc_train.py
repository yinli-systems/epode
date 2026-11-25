"""Wrapper around saga_deep_train_sft.py: train at LC_SEQ (default 16384) with rope buffers rebuilt for that length,
optional activation checkpointing of the first LC_CKPT blocks. Same CLI as saga_deep_train_sft.py."""
import os, torch
from torch.utils.checkpoint import checkpoint
import saga_deep_train_sft as S
SEQ = int(os.environ.get('LC_SEQ', '16384')); NCK = int(os.environ.get('LC_CKPT', '0'))
K = S.TC.K; _orig = S.TC.load
for _p in filter(None, os.environ.get('LC_FP8', '').split(',')): K.FP8[_p] = True
if any(K.FP8.values()): print('LC_FP8', K.FP8, flush=True)
# LC_FAST (opt-in, comma list): drop-in B300 kernels from /opt/b300-deepopt-20261120-0830, all patching the same
# keyframe_train_take5_v4 module this trainer uses (its copies of the shared modules are byte-identical to ours, so it is
# appended to sys.path and only its own patch modules load from there). Install order follows train_text13_experiment.py.
#   swiglu: fused SwiGLU (moe14)   perf17: vectorized fp32+=bf16 Shadow hook   moe_fp8: Triton FP8 experts (fwd+dgrad, bf16 wgrad)
#   pack_tune: tuned FP8 pack tiles   route_tune: tuned gather / gated SwiGLU launches   qk: fused QK-norm+RoPE
#   bwd_recompute: FP8 backward recompute (memory)   bf16resid: bf16 residual stream (embedding output cast)
#   ce: fused weighted CE (fused_wce.py, this directory)
FAST = set(filter(None, os.environ.get('LC_FAST', '').split(',')))
if FAST:
    import sys
    _B = '/opt/b300-deepopt-20261120-0830'
    for _d in (_B, _B + '/kern'):
        if _d not in sys.path: sys.path.append(_d)
    if 'swiglu' in FAST:
        import moe14; moe14.install()
    if 'perf17' in FAST:
        import perf17; perf17.install()
    if 'moe_fp8' in FAST:
        import moe_fp8; moe_fp8.install()
    if 'pack_tune' in FAST:
        os.environ.setdefault('KF_FP8_PACK_TUNING_MAP', _B + '/results/fp8_pack_8_16_24_map.json')
        import fp8_pack_tuning; print('LC_FAST pack_tune', fp8_pack_tuning.install(), flush=True)
    if 'route_tune' in FAST:
        os.environ['KF_ROUTE_TUNE'] = '1'; os.environ['KF_SWIGLU_TUNE'] = '1'
        import kernel_tuning; print('LC_FAST route_tune', kernel_tuning.install(), flush=True)
    if 'qk' in FAST:
        import qk_norm_rope; qk_norm_rope.install(eps=1.1920928955078125e-7, packed=False, round_norm=False, round_grad=False)
    if 'bwd_recompute' in FAST:
        import fp8_bwd_recompute; print('LC_FAST bwd_recompute', fp8_bwd_recompute.install(), flush=True)
    if 'ce' in FAST:   # fused weighted softcap CE + copy unlikelihood, same math (fused_wce.py, parity: test_fused_wce.py)
        import fused_wce; S.weighted_ce_and_copy_ul = fused_wce.weighted_ce_and_copy_ul
    print('LC_FAST', sorted(FAST), flush=True)
def load(kind, path):
    model, c, meta = _orig(kind, path)
    if 'bf16resid' in FAST:
        _ef = model.emb.forward; model.emb.forward = lambda ids: _ef(ids).bfloat16()
    c.seq = SEQ
    TG = float(os.environ.get('LC_THETA_G', '0') or 0)
    if TG: K.ROPE['theta_global'] = TG; meta['rope'] = {'theta_global': TG}
    cos, sin = K.rope_cache(c); dev = model.cos.device
    model.cos, model.sin = cos.to(dev), sin.to(dev)
    tg = K.ROPE['theta_global'] or c.rope_theta
    cg, sg = (cos, sin) if tg == c.rope_theta else K.rope_cache(c, tg)
    model.cos_g, model.sin_g = cg.to(dev), sg.to(dev)
    meta['cfg'] = dict(meta['cfg'], seq=SEQ) if isinstance(meta.get('cfg'), dict) else vars(c)
    print('LC_LOAD seq', SEQ, 'theta_g', K.ROPE['theta_global'], 'rope', tuple(model.cos.shape), 'ckpt_layers', NCK, flush=True)
    return model, c, meta
S.TC.load = load
if NCK:
    def fwd(model, idx, masks):
        x = model.emb(idx); v1 = None; aux = x.new_zeros((), dtype=torch.float32)
        for i, b in enumerate(model.blocks):
            m = masks[1] if b.is_global else masks[0]
            x, v1, a = (checkpoint(b, x, *model._rope(b), m, v1, use_reentrant=False) if i < NCK else b(x, *model._rope(b), m, v1))
            aux = aux + a
        return model.norm(x), aux
    S.forward_hidden_and_aux = fwd
S.main()
