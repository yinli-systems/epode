"""DECISION: proxy / full C configs with only vocab changed (+ active-budget rebalanced variants with fewer layers)."""
import json, os
E = '/opt/pretrain_next/epic15a19_20261129/configs'; O = '/opt/pretrain_next/tokenizer/decision/configs'; os.makedirs(O, exist_ok=True)
px = json.load(open(f'{E}/proxy_C_d1536_L9_e80x384k2.json')); fu = json.load(open(f'{E}/full_C_d3072_L26_e80x768k2.json'))
V = {'tok17': 65536, 'tok17x': 131072, 'qwen3': 151936, 'qwen38': 248192}
for k, v in V.items():
    json.dump(dict(px, vocab=v), open(f'{O}/proxy_C_{k}.json', 'w'), indent=1)
    json.dump(dict(fu, vocab=v), open(f'{O}/full_C_{k}.json', 'w'), indent=1)
json.dump(dict(px, vocab=151936, n_layer=8), open(f'{O}/proxy_C_qwen3_L8.json', 'w'), indent=1)
json.dump(dict(px, vocab=248192, n_layer=6), open(f'{O}/proxy_C_qwen38_L6.json', 'w'), indent=1)
json.dump(dict(fu, vocab=151936, n_layer=22), open(f'{O}/full_C_qwen3_L22.json', 'w'), indent=1)
json.dump(dict(fu, vocab=248192, n_layer=18), open(f'{O}/full_C_qwen38_L18.json', 'w'), indent=1)
print(sorted(os.listdir(O)))
