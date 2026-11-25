"""MATH-500 (HuggingFaceH4/MATH-500) greedy eval, 0-shot chat, \\boxed{} answer, normalized string/number match. usage: math500_eval.py NAME HFX [--hf] [--util U]"""
import argparse, json, os, re, sys, glob
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
ap = argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('model'); ap.add_argument('--hf', action='store_true'); ap.add_argument('--util', type=float, default=0.10); a = ap.parse_args()
import pandas as pd
f = (glob.glob('/opt/saga_loop/dl/math500/**/*.jsonl', recursive=True) + glob.glob('/opt/saga_loop/dl/math500/**/*.parquet', recursive=True))[0]
D = pd.read_json(f, lines=True) if f.endswith('jsonl') else pd.read_parquet(f)
from vllm import LLM, SamplingParams
if a.hf:
    llm = LLM(a.model, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=a.util, attention_backend='TRITON_ATTN', seed=1, trust_remote_code=True)
    tok = llm.get_tokenizer(); render = lambda m: {'prompt_token_ids': tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True, enable_thinking=False)}; stop = None; dec = lambda o: o.outputs[0].text
else:
    import chat_format as CF
    enc = CF.encoder('saga7b'); stop = [CF.END_ID['saga7b'], CF.EOT_ID['saga7b']]
    llm = LLM(a.model, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=a.util, attention_backend='TRITON_ATTN', seed=1)
    tok = llm.get_tokenizer(); render = lambda m: {'prompt_token_ids': CF.prompt_ids('saga7b', m, enc)}; dec = lambda o: tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True)
P = [render([{'role': 'user', 'content': q + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]) for q in D.problem]
outs = llm.generate(P, SamplingParams(temperature=0, max_tokens=2048, stop_token_ids=stop), use_tqdm=False)
def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d: d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1]
def norm(x):
    x = str(x).strip().replace(' ', '').replace('\\!', '').replace('dfrac', 'frac').replace('tfrac', 'frac').replace('\\left', '').replace('\\right', '').replace('^\\circ', '').replace('^{\\circ}', '').replace('\\$', '').rstrip('.')
    x = re.sub(r'\\text\{([^}]*)\}', r'\1', x); x = re.sub(r'(\d),(\d{3})', r'\1\2', x)
    try: return str(round(float(x), 6))
    except Exception: return x
ok = []; lv = {}
for (i, r), o in zip(D.iterrows(), outs):
    b = boxed(dec(o)); c = b is not None and norm(b) == norm(r['answer']); ok.append(c); lv.setdefault(int(r.get('level', 0)), []).append(c)
res = dict(math500=round(100 * sum(ok) / len(ok), 1), by_level={k: round(100 * sum(v) / len(v), 1) for k, v in sorted(lv.items())})
os.makedirs(f'/opt/saga_loop/eval/{a.name}', exist_ok=True); json.dump(res, open(f'/opt/saga_loop/eval/{a.name}/math500.json', 'w'))
print('MATH500_DONE', a.name, json.dumps(res), flush=True)
