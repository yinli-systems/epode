"""Long-context eval via vLLM: (1) passkey NIAH en/zh at 4k/8k/16k/32k x 5 depths, haystack = real text;
(2) multi-doc QA: SQuAD-val question, gold paragraph buried among distractor paragraphs, 4k-32k; graded by answer inclusion.
usage: niah.py HFX_DIR OUT_JSON [--hf] [--maxlen N]   (--hf: public model, use its chat template)"""
import json, random, sys, re, os, os
from vllm import LLM, SamplingParams
import chat_format as CF
H, OUT = sys.argv[1], sys.argv[2]; HF = '--hf' in sys.argv
MAXL = int(sys.argv[sys.argv.index('--maxlen') + 1]) if '--maxlen' in sys.argv else 33792
enc = CF.encoder('saga7b'); E = lambda s: enc(s) if callable(enc) else enc.encode(s)
from datasets import load_dataset
sq = load_dataset('rajpurkar/squad', split='validation')
ctxs = list(dict.fromkeys(sq['context'])); rnd = random.Random(7)
zh = []
try:
    cm = load_dataset('clue/clue', 'cmrc2018', split='validation'); zh = list(dict.fromkeys(cm['context']))
except Exception as e:
    print('no cmrc', e)
if not zh:
    zh = [l.strip() for f in ['empathy_zh', 'zh_chat'] for l in open(f'/opt/chat17/evalsets/{f}.jsonl')]
def ntok(s): return len(E(s))
def hay(pool, target, extra):
    out, n = [], 0
    while n < target - extra:
        p = rnd.choice(pool); out.append(p); n += ntok(p) + 2
    return out
prompts, meta = [], []
for L in [x for x in [int(v) for v in os.environ.get('NIAH_LENS', '4096,8192,16384,32000').split(',')] if x + 600 <= MAXL]:
    for lang in ['en', 'zh']:
        for d in [0.1, 0.3, 0.5, 0.7, 0.9]:
            key = f"{rnd.choice(['AZURE','TITAN','NOVA','EMBER','ONYX'])}-{rnd.randint(1000,9999)}-{rnd.choice(['KILO','DELTA','APEX','ORBIT'])}"
            if lang == 'en':
                needle = f"Important record: the vault passkey for Project Lumen is {key}. Remember it."
                q = "\n\nWhat is the vault passkey for Project Lumen? Reply with the passkey only."
                parts = hay(ctxs, L, 120)
            else:
                needle = f"重要记录：流明计划的金库口令是 {key}。请记住它。"
                q = "\n\n流明计划的金库口令是什么？只回答口令。"
                parts = hay(zh, L, 120)
            parts.insert(int(len(parts) * d), needle)
            prompts.append("\n\n".join(parts) + q); meta.append(dict(kind='niah', L=L, lang=lang, depth=d, gold=[key]))
qa = [r for r in sq if len(r['answers']['text'][0]) < 40]; rnd.shuffle(qa)
for L in [x for x in [int(v) for v in os.environ.get('NIAH_LENS', '4096,8192,16384,32000').split(',')] if x + 600 <= MAXL]:
    for r in qa[:30] if L < 16384 else qa[30:60]:
        parts = [c for c in hay(ctxs, L, ntok(r['context']) + 80) if c != r['context']]
        parts.insert(rnd.randint(0, len(parts)), r['context'])
        prompts.append("Answer the question using the documents below.\n\n" + "\n\n".join(f"Document {i+1}: {p}" for i, p in enumerate(parts))
                       + f"\n\nQuestion: {r['question']}\nAnswer briefly.")
        meta.append(dict(kind='mdqa', L=L, lang='en', gold=r['answers']['text']))
import os
llm = LLM(H, dtype='bfloat16', max_model_len=MAXL, gpu_memory_utilization=float(os.environ.get('UTIL', '0.22')), attention_backend='TRITON_ATTN', seed=1, enable_prefix_caching=False, trust_remote_code=True)
if HF:
    T = llm.get_tokenizer(); ids = [T.apply_chat_template([{'role': 'user', 'content': p}], add_generation_prompt=True, tokenize=True, enable_thinking=False) for p in prompts]
    sp = SamplingParams(temperature=0.0, max_tokens=64)
else:
    ids = [CF.prompt_ids('saga7b', [{'role': 'user', 'content': p}], enc) for p in prompts]
    sp = SamplingParams(temperature=0.0, max_tokens=64, stop_token_ids=[CF.END_ID['saga7b'], CF.EOT_ID['saga7b']])
outs = llm.generate([{'prompt_token_ids': x[-(MAXL - 200):]} for x in ids], sp)
tok = llm.get_tokenizer(); res = {}
norm = lambda s: re.sub(r'\W+', ' ', s.lower()).strip()
rows = []
for m, o, x in zip(meta, outs, ids):
    t = tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True)
    hit = any(norm(g) in norm(t) for g in m['gold'])
    k = f"{m['kind']}_{m['lang']}_{m['L']//1024}k"; s = res.setdefault(k, [0, 0]); s[0] += hit; s[1] += 1
    rows.append(dict(m, ntok=len(x), reply=t[:200], hit=hit))
summ = {k: round(100 * a / b, 1) for k, (a, b) in sorted(res.items())}
for kind in ['niah', 'mdqa']:
    v = [summ[k] for k in summ if k.startswith(kind)]; summ[kind + '_mean'] = round(sum(v) / len(v), 1)
json.dump(dict(summary=summ, rows=rows), open(OUT, 'w'), ensure_ascii=False, indent=1)
print('NIAH', json.dumps(summ))
