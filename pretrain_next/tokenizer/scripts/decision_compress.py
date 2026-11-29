"""DECISION step (a): bytes/token per planned-1T-mix group from held-out caches (cache/lm/<name>/held.npz). Byte-weighted:
group bpt = sum bytes / sum tokens over its domains (each domain equal bytes weight within group); overall = harmonic by mix byte share."""
import json, numpy as np
R = '/opt/pretrain_next/tokenizer'
NAMES = {'tok17': 'tok17_65k', 'tok17x': 'tok17x_128k_r3', 'qwen3': 'qwen3', 'qwen3.8': 'qwen3.8_teacher'}
G = {'en': (0.40, ['en_web', 'v12_edu_en']), 'zh': (0.15, ['zh_web']), 'code': (0.20, None),
     'math': (0.15, ['math_arxiv', 'math_owm', 'math_fine', 'v12_math', 'v12_math_web', 'num_gsm8k']),
     'ref': (0.05, ['en_wiki', 'v12_wiki_en', 'zh_wiki', 'v12_wiki_zh']), 'ar': (0.05, ['ar_web', 'ar_wiki', 'ar_books', 'ar_news'])}
out = {}
for k, n in NAMES.items():
    h = np.load(f'{R}/cache/lm/{n}/held.npz'); dom = {}
    for f in h.files:
        if f.endswith('__ids'):
            d = f[:-5]; dom[d] = h[d + '__bytes'].sum() / max(1, h[f].size)
    grp = {}
    for g, (w, ds) in G.items():
        ds = ds or [d for d in dom if d.startswith('code_') or d.startswith('v12_code')]
        grp[g] = float(len(ds) / sum(1 / dom[d] for d in ds))   # equal bytes per domain
    overall = 1 / sum(w / grp[g] for g, (w, _) in G.items())
    out[k] = dict(groups={g: round(v, 3) for g, v in grp.items()}, overall=round(overall, 3), domains={d: round(float(v), 3) for d, v in sorted(dom.items())})
    print(k, out[k]['groups'], 'overall', out[k]['overall'])
json.dump(dict(mix={g: w for g, (w, _) in G.items()}, res=out), open(f'{R}/results/decision_compress.json', 'w'), indent=1)
