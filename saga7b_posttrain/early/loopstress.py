"""Loop stress test: first user turns of empathy_zh / zh_chat / empathy_en (x8 samples) + mt_bench (x4) at T=0.9, top_p 0.95,
up to 768 new tokens. Reports % of replies with a degenerate loop (8-unit gram x3, or same char x8 in a row) and truncation.
usage: loopstress.py HFX OUT.json"""
import json, re, sys
from collections import Counter
from vllm import LLM, SamplingParams
import chat_format as CF
H, OUT = sys.argv[1], sys.argv[2]
enc = CF.encoder('saga7b'); stop = [CF.END_ID['saga7b'], CF.EOT_ID['saga7b']]
P = []
for s, k in [('empathy_zh', 8), ('zh_chat', 8), ('empathy_en', 8), ('mt_bench', 4)]:
    for l in open(f'/opt/chat17/evalsets/{s}.jsonl'):
        u = json.loads(l)['users'][0]; P += [(s, u)] * k
llm = LLM(H, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.12, attention_backend='TRITON_ATTN', seed=21)
tok = llm.get_tokenizer()
outs = llm.generate([{'prompt_token_ids': CF.prompt_ids('saga7b', [{'role': 'user', 'content': u}], enc)} for _, u in P],
                    [SamplingParams(temperature=0.9, top_p=0.95, max_tokens=768, seed=1000 + i, stop_token_ids=stop) for i in range(len(P))])
def units(s): return re.findall(r'[一-鿿]|[A-Za-z0-9\']+', s)
def loop(s):
    if re.search(r'(.)\1{7,}', s): return True
    u = units(s); g = Counter(tuple(u[i:i+8]) for i in range(len(u) - 7))
    return bool(g) and max(g.values()) >= 3
by = {}
for (s, _), o in zip(P, outs):
    t = tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True)
    b = by.setdefault(s, [0, 0, 0]); b[0] += 1; b[1] += loop(t); b[2] += o.outputs[0].finish_reason == 'length'
res = {s: dict(n=a, loop_pct=round(100 * l / a, 2), trunc_pct=round(100 * t / a, 2)) for s, (a, l, t) in by.items()}
n = sum(v[0] for v in by.values()); res['all'] = dict(n=n, loop_pct=round(100 * sum(v[1] for v in by.values()) / n, 2), trunc_pct=round(100 * sum(v[2] for v in by.values()) / n, 2))
json.dump(res, open(OUT, 'w'), indent=1); print('LOOPSTRESS', json.dumps(res))
