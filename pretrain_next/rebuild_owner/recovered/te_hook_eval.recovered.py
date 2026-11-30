"""Per-layer Transformer Engine low-precision linears for train_text13_pair.py (run in /opt/te-venv, see deps/te_env.sh).

Every selected projection gets a te.Linear whose `weight` IS the trainer's bf16 working copy (the Shadow / PairShadow
parameter), so the optimizer, the sharding, checkpoints and the fp32 master-gradient hook are unchanged; only the GEMMs of
that projection run in TE. Weights are quantised once per optimizer step: the trainer sets FIRST_MICRO before every
micro-batch (TE's is_first_microbatch), so later micro-batches reuse the cached quantised weights.

Spec (env KF_TE_SPEC), comma separated role=precision, precision in {bf16, mxfp8, mxfp8_fwd, nvfp4, nvfp4_fwd}
  roles: qg, kv, o (attention), sw13, sw2 (shared expert), dw13, dw2 (dense FFN of the first n_dense blocks)
  default (measured best per layer, bench/RESULTS_zh.md round 7):
      qg=mxfp8,kv=bf16,o=mxfp8_fwd,sw13=mxfp8,sw2=mxfp8_fwd,dw13=mxfp8,dw2=mxfp8
  *_fwd = backward_override='high_precision' (low precision forward only, BF16 dgrad and wgrad).
KF_TE_SKIP_LAST=n keeps the last n blocks entirely in BF16 (default 0).
KF_TE_FUSE_WGRAD=1 (bench round 10, opt-in): TE's fuse_wgrad_accumulation -- the weight-gradient GEMM writes / accumulates its
fp32 output straight into the fp32 master gradient (weight.main_grad = master.grad, a view of the flat buffer) instead of
producing a bf16 dW that the Shadow hook then adds (same idea as KF_DG_WGRAD for the experts): no bf16 rounding of dW, no
separate add kernel, no per-parameter hook call on the CPU. On the first local micro-batch TE overwrites (beta=0) instead of
accumulating; the buffer is zero there (attach() zeroes it every step), so the sum is the same.
"""
import os

import torch

import keyframe_train_take5_v4 as K

DEFAULT_SPEC = 'qg=mxfp8,kv=bf16,o=mxfp8_fwd,sw13=mxfp8,sw2=mxfp8_fwd,dw13=mxfp8,dw2=mxfp8'
FIRST_MICRO = [True]
_MAP = {}            # id(bf16 working-copy parameter) -> (te.Linear, recipe)


def _recipe(prec):
    from transformer_engine.common import recipe as R
    if prec == 'mxfp8':
        return R.MXFP8BlockScaling()
    if prec == 'mxfp8_fwd':
        return R.MXFP8BlockScaling(backward_override='high_precision')
    if prec == 'nvfp4':
        return R.NVFP4BlockScaling()
    if prec == 'nvfp4_fwd':
        return R.NVFP4BlockScaling(backward_override='high_precision')
    raise ValueError(prec)


def _roles(block):
    """(role, module holding the weight, parameter name) of one block's dense projections."""
    out = [('qg', block.attn.wqg, 'weight'), ('kv', block.attn.wkv, 'weight'), ('o', block.attn.wo, 'weight')]
    f = block.ffn
    if getattr(block, 'is_moe', False):
        out += [('sw13', f.shared.w13, 'weight'), ('sw2', f.shared.w2, 'weight')]
    else:
        out += [('dw13', f.w13, 'weight'), ('dw2', f.w2, 'weight')]
    return out


def install(model, shadow, emit=print):
    """Bind te.Linear objects to the selected working copies and patch K.lin. Call after the shadow exists."""
    import transformer_engine.pytorch as te
    # lin() below is compiled once per distinct weight (the TE call is a graph break); with ~130 dense weights the
    # trainer's recompile limit of 64 would silently send the rest to eager mode
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 1024)
    torch._dynamo.config.cache_size_limit = max(getattr(torch._dynamo.config, 'cache_size_limit', 0), 1024)
    spec = dict(x.split('=') for x in os.environ.get('KF_TE_SPEC', DEFAULT_SPEC).split(',') if x)
    skip_last = int(os.environ.get('KF_TE_SKIP_LAST', '0') or 0)
    work = {(id(mod), n): sh for mod, n, p, sh in shadow.slots}
    master_of = {id(sh): p for mod, n, p, sh in shadow.slots}
    fuse = os.environ.get('KF_TE_FUSE_WGRAD') == '1'
    # with fuse the trainer has already made the Shadow hook tolerate None weight grads (moe_dg_wgrad.patch_shadow_hook,
    # which must run before the Shadow exists)
    counts = {}
    n_blocks = len(model.blocks)
    for i, b in enumerate(model.blocks):
        if i >= n_blocks - skip_last:
            continue
        for role, mod, pname in _roles(b):
            prec = spec.get(role, 'bf16')
            if prec == 'bf16':
                continue
            sh = work[(id(mod), pname)]
            N, Kd = sh.shape
            lin = te.Linear(Kd, N, bias=False, params_dtype=torch.bfloat16, device='cuda', fuse_wgrad_accumulation=fuse)
            del lin.weight
            lin.weight = sh                                   # same Parameter object: gradients flow to the shadow hook
            _MAP[id(sh)] = (lin, _recipe(prec), master_of[id(sh)] if fuse else None)
            counts[f'{role}:{prec}'] = counts.get(f'{role}:{prec}', 0) + 1
    orig = K.lin

    @torch.compiler.disable
    def te_call(x, w):
        lin, rec, master = _MAP[id(w)]
        if master is not None and torch.is_grad_enabled():
            w.main_grad = master.grad                        # fp32 view of the flat gradient buffer (TE accumulates into it)
        shp = x.shape
        with te.autocast(enabled=True, recipe=rec):
            y = lin(x.reshape(-1, shp[-1]).bfloat16().contiguous(), is_first_microbatch=FIRST_MICRO[0] if torch.is_grad_enabled() else None)
        return y.view(*shp[:-1], w.size(0))

    def lin(x, w):
        if id(w) in _MAP:
            return te_call(x, w)
        return orig(x, w)
    K.lin = lin
    emit(dict(event='te_hook', layers=counts, skip_last=skip_last, spec=spec, fuse_wgrad=fuse))
    return counts
