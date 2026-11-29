#!/usr/bin/env python3
"""检查点权重体检（CPU，只读，mmap）：嵌入行范数（特殊 token / 按 id 分段）、每层矩阵 RMS、专家间范数离散度、
router 范数和偏置、RMSNorm 增益、value-residual λ。和初始化比（矩阵 std 0.02、嵌入 1/sqrt(d)、zero-init 的 wo/w2）。
用法: python weight_stats_ckpt.py CKPT [OUT.json]"""
import json, sys, math, torch
sd = torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)
m = sd['model'] if 'model' in sd else sd
rms = lambda t: float(t.float().pow(2).mean().sqrt())
out = dict(ckpt=sys.argv[1], meta={k: (sd[k] if not torch.is_tensor(sd[k]) else None) for k in sd if k != 'model'})
E = m['emb.base.weight'].float(); V, d = E.shape
rn = E.norm(dim=1)
q = lambda x, p: float(torch.quantile(x, p))
out['emb'] = dict(V=V, d=d, init_row_norm=1.0, row_norm_p01=q(rn, .01), p50=q(rn, .5), p99=q(rn, .99), max=float(rn.max()),
                  special={i: round(float(rn[i]), 3) for i in range(32)},
                  by_id_band={f'{a}-{b}': round(float(rn[a:b].median()), 3) for a, b in [(32, 300), (300, 2000), (2000, 8000), (8000, 20000), (20000, 40000), (40000, 60000), (60000, V)]})
layers = sorted({int(k.split('.')[1]) for k in m if k.startswith('blocks.')})
L = []
for i in layers:
    p = f'blocks.{i}.'; r = dict(layer=i)
    for k in ['n1.weight', 'n2.weight', 'attn.qn.weight', 'attn.kn.weight']:
        t = m[p + k].float(); r[k.split('.')[-2] + '_gain_mean'] = round(float(t.mean()), 4); r[k.split('.')[-2] + '_gain_absmax'] = round(float(t.abs().max()), 3)
    if p + 'attn.lam' in m: r['lam'] = round(float(m[p + 'attn.lam']), 4)
    wqg = m[p + 'attn.wqg.weight']; h = wqg.shape[0] // 2
    r['wq_rms'] = rms(wqg[:h]); r['wgate_rms'] = rms(wqg[h:])
    wkv = m[p + 'attn.wkv.weight']; h = wkv.shape[0] // 2
    r['wk_rms'] = rms(wkv[:h]); r['wv_rms'] = rms(wkv[h:]); r['wo_rms'] = rms(m[p + 'attn.wo.weight'])
    if p + 'ffn.router' in m:
        w13 = m[p + 'ffn.w13'].float(); w2 = m[p + 'ffn.w2'].float()
        en13 = w13.flatten(1).pow(2).mean(1).sqrt(); en2 = w2.flatten(1).pow(2).mean(1).sqrt()
        r['exp_w13_rms_mean'] = float(en13.mean()); r['exp_w13_rms_cv'] = float(en13.std() / en13.mean())
        r['exp_w2_rms_mean'] = float(en2.mean()); r['exp_w2_rms_cv'] = float(en2.std() / en2.mean())
        ro = m[p + 'ffn.router'].float(); rnorm = ro.norm(dim=1)
        r['router_row_norm_mean'] = float(rnorm.mean()); r['router_row_norm_cv'] = float(rnorm.std() / rnorm.mean())
        b = m[p + 'ffn.bias'].float(); r['bias_min'] = float(b.min()); r['bias_max'] = float(b.max()); r['bias_std'] = float(b.std())
        r['shared_w13_rms'] = rms(m[p + 'ffn.shared.w13.weight']); r['shared_w2_rms'] = rms(m[p + 'ffn.shared.w2.weight'])
    else:
        r['dense_w13_rms'] = rms(m[p + 'ffn.w13.weight']); r['dense_w2_rms'] = rms(m[p + 'ffn.w2.weight'])
    L.append({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
out['layers'] = L
out['final_norm_gain_mean'] = float(m['norm.weight'].float().mean()) if 'norm.weight' in m else None
out['final_norm_gain_absmax'] = float(m['norm.weight'].float().abs().max()) if 'norm.weight' in m else None
s = json.dumps(out, indent=1)
open(sys.argv[2], 'w').write(s) if len(sys.argv) > 2 else print(s)
print('WEIGHT_STATS_DONE', file=sys.stderr)
