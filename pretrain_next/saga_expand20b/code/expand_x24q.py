"""x24q (6.93B / 1.39B) -> expanded MoE, function-preserving at step 0.

Design D ("dup3_top12_sh6144", 19.66B total / 3.05B active):
  * every routed expert is copied 3x (copy 0 = the original, copies 1 and 2 = trainable twins), router rows and balancing
    bias copied 3x, top-4 -> top-12. With identical router rows the three copies of an expert tie, so top-12 selects
    exactly the 4 original groups; the gate weights are normalised over the 12 picks, so every copy gets w/3 and the
    sum equals the original expert's w * f(x).
  * symmetry breaking: antithetic noise on the down projection only, copy1 W2 = W2 + eps, copy2 W2 = W2 - eps
    (eps = SIGMA * rms(W2 of that expert) * N(0,1)). The three copies share the same hidden activation h at step 0, so
    (W2 h + (W2+eps) h + (W2-eps) h) / 3 = W2 h exactly (up to bf16 rounding). Gradients differ through eps, so the
    twins (and their router rows) diverge from step 1.
  * shared expert 2048 -> 6144: 4096 new SwiGLU units, W13 rows random (std = rms of the old shared W13), W2 columns zero.
Layout of the expanded experts: index e + 44*j is copy j of original expert e.

Two views of the same weights:
  standard_sd(...)  -> a plain Model12 / EpodeForCausalLM state dict for cfg n_exp=132, top_k=12, shared_ff=6144 (eval)
  the trainer keeps copy 0, the old shared units and everything else frozen in bf16 (moe_expand_train.py) and trains
  copies 1-2, the new shared units and the routers. Its delta file (trainable tensors only) plus x24q rebuilds the model.
"""
import json
import torch

X24Q = '/opt/saga_import/x24q/x24q.f16.pt'
BASE_CFG = dict(vocab=65536, d=2048, n_layer=24, n_head=16, n_kv=4, head_dim=128, n_dense=2, dense_ff=6144, n_exp=44, top_k=4,
                exp_ff=1024, shared_ff=2048, seq=4096, window=1024, global_every=4, rope_theta=100000.0, softcap=30.0, aux_alpha=0.0001)
SPEC_D = dict(name='dup3_top12_sh6144', copies=3, shared_ff=6144, sigma=0.1, seed=20261129)


def expanded_cfg(spec, base=BASE_CFG):
    c = dict(base)
    c['n_exp'] = base['n_exp'] * spec['copies']
    c['top_k'] = base['top_k'] * spec['copies']
    c['shared_ff'] = spec['shared_ff']
    return c


def moe_layers(base=BASE_CFG):
    return list(range(base['n_dense'], base['n_layer']))


def layer_parts(sd, i, spec, base=BASE_CFG):
    """New tensors of MoE layer i, fp32: dict(router, bias, w13_twins, w2_twins, sh_w13_new, sh_w2_new).
    Deterministic in (seed, layer)."""
    p = f'blocks.{i}.ffn.'
    E, C = base['n_exp'], spec['copies']
    g = torch.Generator().manual_seed(spec['seed'] * 1000 + i)
    w13 = sd[p + 'w13'].float()                     # (E, 2h, d)
    w2 = sd[p + 'w2'].float()                       # (E, d, h)
    rms = w2.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
    twins13, twins2 = [], []
    n_noisy = C - 1                                 # copies 1..C-1; noise antithetic in pairs, zero-sum over the copies
    eps = [torch.randn(w2.shape, generator=g) * rms * spec['sigma'] for _ in range(n_noisy // 2)]
    signs = []
    for e_ in eps:
        signs += [(e_, 1.), (e_, -1.)]
    if n_noisy % 2:                                 # odd number of twins: the last one has no noise
        signs.append((None, 0.))
    for e_, s in signs:
        twins13.append(w13.clone())
        twins2.append(w2 + s * e_ if e_ is not None else w2.clone())
    shw13 = sd[p + 'shared.w13.weight'].float()     # (2*ff_old, d) = [a; b]
    ff_old, ff_new = shw13.shape[0] // 2, spec['shared_ff'] - shw13.shape[0] // 2
    srms = shw13.pow(2).mean().sqrt()
    empty13, empty2 = w13[:0], w2[:0]
    return dict(router=sd[p + 'router'].float().repeat(C, 1), bias=sd[p + 'bias'].float().repeat(C),
                w13_twins=torch.cat(twins13) if twins13 else empty13, w2_twins=torch.cat(twins2) if twins2 else empty2,
                sh_w13_new=torch.randn(2 * ff_new, base['d'], generator=g) * srms,
                sh_w2_new=torch.zeros(base['d'], ff_new), ff_old=ff_old, ff_new=ff_new)


def shared_combined(w13_old, w2_old, w13_new, w2_new):
    """One MLP equal to old + new: W13 = [a_old; a_new; b_old; b_new], W2 = [w2_old | w2_new]."""
    fo, fn = w13_old.shape[0] // 2, w13_new.shape[0] // 2
    a = torch.cat([w13_old[:fo], w13_new[:fn]]); b = torch.cat([w13_old[fo:], w13_new[fn:]])
    return torch.cat([a, b]), torch.cat([w2_old, w2_new], 1)


def standard_sd(spec=SPEC_D, src=X24Q, delta=None, dtype=torch.bfloat16, base=BASE_CFG):
    """Plain state dict of the expanded model (Model12 key names; `emb.base.weight`, `head.weight` tied).
    delta: path or dict of trained tensors from train_text13_expand.py (keys blocks.{i}.ffn.{router,bias,w13,w2,shared_new.*}),
    overriding the step-0 values."""
    sd = torch.load(src, map_location='cpu', mmap=True, weights_only=False)['model']
    if isinstance(delta, str):
        delta = torch.load(delta, map_location='cpu', mmap=True, weights_only=False)
        delta = delta.get('trainable', delta)
    out = {}
    for k, v in sd.items():
        if '.ffn.' in k and int(k.split('.')[1]) in moe_layers(base):
            continue
        out[k] = v.to(dtype) if v.dim() >= 2 else v.float()
    for i in moe_layers(base):
        p = f'blocks.{i}.ffn.'
        if delta is not None:
            d = {n: delta[p + n].float() for n in ('router', 'bias', 'w13', 'w2', 'shared_new.w13.weight', 'shared_new.w2.weight')}
            router, bias, t13, t2, n13, n2 = (d[n] for n in ('router', 'bias', 'w13', 'w2', 'shared_new.w13.weight', 'shared_new.w2.weight'))
        else:
            L = layer_parts(sd, i, spec, base)
            router, bias, t13, t2, n13, n2 = L['router'], L['bias'], L['w13_twins'], L['w2_twins'], L['sh_w13_new'], L['sh_w2_new']
        out[p + 'router'] = router.float()
        out[p + 'bias'] = bias.float()
        out[p + 'w13'] = torch.cat([sd[p + 'w13'].to(dtype), t13.to(dtype)])
        out[p + 'w2'] = torch.cat([sd[p + 'w2'].to(dtype), t2.to(dtype)])
        s13, s2 = shared_combined(sd[p + 'shared.w13.weight'].float(), sd[p + 'shared.w2.weight'].float(), n13, n2)
        out[p + 'shared.w13.weight'] = s13.to(dtype); out[p + 'shared.w2.weight'] = s2.to(dtype)
    return out


def load_spec(path):
    """Virtual checkpoint for the eval harness: JSON {"spec": {...} | null, "delta": path | null, "src": x24q path}."""
    j = json.load(open(path))
    return j


if __name__ == '__main__':                          # sanity: shapes and parameter count of the standard view
    import sys
    sd = standard_sd()
    n = sum(v.numel() for k, v in sd.items() if k != 'head.weight' and not k.endswith('.bias') and v.dim() >= 1)
    print(json.dumps(dict(cfg=expanded_cfg(SPEC_D), params=n, tensors=len(sd))), flush=True)
