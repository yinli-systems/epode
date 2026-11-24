"""chat_eval gen with FastChat MT-Bench per-category temperatures (writing/roleplay 0.7; reasoning/math/coding/extraction 0.0 greedy;
stem/humanities 0.1). Other suites (empathy_en/zh, zh_chat, rewrite) keep 0.7/top_p 0.9. Output /opt/chat17/chat_eval/<NAME>.jsonl
usage: chat_eval_ft.py NAME HFX [--util U] [--hf]"""
import argparse, json, os, sys
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
from vllm import LLM, SamplingParams
O = '/opt/chat17/chat_eval'; SUITES = ['mt_bench', 'empathy_en', 'empathy_zh', 'zh_chat', 'rewrite']
TEMP = dict(writing=0.7, roleplay=0.7, extraction=0.0, math=0.0, coding=0.0, reasoning=0.0, stem=0.1, humanities=0.1)
ap = argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('model'); ap.add_argument('--util', type=float, default=0.12); ap.add_argument('--hf', action='store_true'); a = ap.parse_args()
rows = []
for s in SUITES:
    for l in open(f'/opt/chat17/evalsets/{s}.jsonl'): r = json.loads(l); r['suite'] = s; rows.append(r)
def params(r):
    t = TEMP.get(r.get('category'), 0.7) if r['suite'] == 'mt_bench' else 0.7
    return t
if a.hf:
    llm = LLM(a.model, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=a.util, attention_backend='TRITON_ATTN', seed=1234, trust_remote_code=True)
    tok = llm.get_tokenizer(); render = lambda m: {'prompt_token_ids': tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True, enable_thinking=False)}
    stop = None; dec = lambda o: o.outputs[0].text
else:
    import chat_format as CF
    enc = CF.encoder('saga7b'); stop = [CF.END_ID['saga7b'], CF.EOT_ID['saga7b']]
    llm = LLM(a.model, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=a.util, attention_backend='TRITON_ATTN', seed=1234)
    tok = llm.get_tokenizer(); render = lambda m: {'prompt_token_ids': CF.prompt_ids('saga7b', m, enc)[-7000:]}
    dec = lambda o: tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True)
mk = lambda t: SamplingParams(temperature=t, top_p=(0.9 if t > 0 else 1.0), max_tokens=1024, seed=1234, stop_token_ids=stop)
convs = [[] for _ in rows]
for t in range(max(len(r['users']) for r in rows)):
    live = [i for i, r in enumerate(rows) if t < len(r['users'])]
    for i in live: convs[i].append({'role': 'user', 'content': rows[i]['users'][t]})
    outs = llm.generate([render(convs[i]) for i in live], [mk(params(rows[i])) for i in live], use_tqdm=False)
    for i, o in zip(live, outs): convs[i].append({'role': 'assistant', 'content': dec(o).strip(), 'finish': o.outputs[0].finish_reason})
with open(f'{O}/{a.name}.jsonl', 'w') as f:
    for r, c in zip(rows, convs): f.write(json.dumps(dict(id=r['id'], suite=r['suite'], category=r.get('category'), lang=r.get('lang'), conv=c), ensure_ascii=False) + '\n')
print('CHAT_GEN_FT_DONE', a.name, len(rows), flush=True)
