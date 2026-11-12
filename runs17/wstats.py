"""Weight statistics of exported models, and the distance between consecutive ones.
usage: wstats.py a.f16.pt b.f16.pt ..."""
import sys, re, json, collections, torch
torch.set_num_threads(8)
def grp(k, v):
    if v.dim() < 2:
        if '.qn.' in k: return 'q-norm gain'
        if '.kn.' in k: return 'k-norm gain'
        if k.endswith('.lam'): return 'value-residual lam'
        if '.n1.' in k or '.n2.' in k: return 'block norm gain'
        if k.startswith('norm'): return 'final norm gain'
        if k.endswith('ffn.bias'): return 'moe balance bias'
        return 'other vector'
    if k.endswith('router'): return 'router'
    if k.startswith('emb'): return 'embedding'
    if '.attn.wqg' in k: return 'attn q+gate'
    if '.attn.wkv' in k: return 'attn k+v'
    if '.attn.wo' in k: return 'attn out'
    if '.ffn.shared' in k: return 'shared expert'
    if '.ffn.w13' in k or '.ffn.w2' in k: return 'experts'
    return 'dense mlp'
prev = None
for f in sys.argv[1:]:
    sd = torch.load(f, map_location='cpu', weights_only=False, mmap=True)['model']
    g = collections.defaultdict(lambda: [0.0, 0, 0.0])
    qk = []
    for k, v in sd.items():
        if not v.is_floating_point(): continue
        x = v.float(); s = g[grp(k, v)]; s[0] += float(x.pow(2).sum()); s[1] += x.numel(); s[2] = max(s[2], float(x.abs().max()))
        m = re.match(r'blocks\.(\d+)\.attn\.qn\.weight', k)
        if m:
            kn = sd[k.replace('.qn.', '.kn.')].float(); qk.append((int(m.group(1)), float((x * kn).abs().max()), float(x.abs().mean() * kn.abs().mean())))
    out = {n: (round((s[0] / s[1]) ** .5, 5), round(s[2], 3)) for n, s in sorted(g.items())}
    qk.sort(); print('##', f.split('/')[-1]); [print(f'   {n:20s} rms {r:.5f}  absmax {m}') for n, (r, m) in out.items()]
    print('   q*k gain per layer (max |qn*kn|):', [round(a, 2) for _, a, _ in qk])
    if prev is not None:
        d2 = n2 = 0.0; dg = collections.defaultdict(lambda: [0.0, 0.0])
        for k, v in sd.items():
            if not v.is_floating_point(): continue
            a, b = prev[k].float(), v.float(); dd = float((a - b).pow(2).sum()); nn = float(a.pow(2).sum())
            d2 += dd; n2 += nn; e = dg[grp(k, v)]; e[0] += dd; e[1] += nn
        print(f'   distance from previous: all {(d2 / n2) ** .5:.4f}', {n: round((e[0] / max(e[1], 1e-12)) ** .5, 4) for n, e in sorted(dg.items())})
    prev = sd
