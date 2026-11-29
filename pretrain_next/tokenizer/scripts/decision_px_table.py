"""DECISION (b): per-slice and mix-weighted bits-per-byte from results/decision_px_*.json (equal-bytes C proxies)."""
import glob, json, os, sys
R = sys.argv[1] if len(sys.argv) > 1 else '/opt/pretrain_next/tokenizer/results'
S = {'en': ['en_web', 'v12_edu_en'], 'zh': ['zh_web', 'zh_wiki', 'v12_wiki_zh'], 'code': None,
     'math': ['math_arxiv', 'math_owm', 'math_fine', 'v12_math', 'v12_math_web', 'num_gsm8k'], 'ref': ['en_wiki', 'v12_wiki_en'],
     'ar': ['ar_web', 'ar_wiki', 'ar_books', 'ar_news'], 'chat': ['chat_tulu', 'chat_aya']}
W = {'en': .40, 'zh': .15, 'code': .20, 'math': .15, 'ref': .05, 'ar': .05}
out = {}
for f in sorted(glob.glob(f'{R}/decision_px_*.json')):
    d = json.load(open(f)); b = d['bpb']; k = os.path.basename(f)[12:-5]
    g = {s: sum(b[x] for x in (ds or [x for x in b if x.startswith(('code_', 'v12_code'))])) / len(ds or [x for x in b if x.startswith(('code_', 'v12_code'))]) for s, ds in S.items()}
    g['mix'] = sum(W[s] * g[s] for s in W)
    out[k] = {s: round(v, 4) for s, v in g.items()}
base = out.get('px_tok17')
print('run', *S, 'mix', sep='\t')
for k, g in out.items():
    print(k, *[f"{g[s]:.4f}" for s in list(S) + ['mix']], f"({(g['mix'] / base['mix'] - 1) * 100:+.2f}%)" if base else '', sep='\t')
json.dump(out, open(f'{R}/decision_px_table.json', 'w'), indent=1)
