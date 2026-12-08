#!/usr/bin/env python3
"""Anti-loop preference pairs (Canto chat v0.2, 2026-11-22; vLLM venv). SFT-v0.2 still loops on 50% of IFEval prompts under greedy
decoding (34% hit the length cap), and the on-policy sampled pairs (T 0.8) had only 379 looping rejected replies. IFEval decodes
greedily, so: greedy replies of the SFT model to single-turn training prompts whose teacher reply passed every check; when the
greedy reply loops (< 60% distinct 8-word windows) or hits the 1,536-token cap, pair chosen = the teacher reply, rejected = it.
usage: greedy_loop_pairs.py EXPORT_DIR OUT.jsonl MSGS.jsonl [MSGS.jsonl ...] [--max 4000]"""
import json, random, sys
from vllm import LLM, SamplingParams

args = sys.argv[1:]; mx = 4000
if '--max' in args:
    i = args.index('--max'); mx = int(args[i + 1]); args = args[:i] + args[i + 2:]
exp, out, *files = args
rows = []
for f in files:
    for l in open(f):
        r = json.loads(l)
        m = r['messages']
        if len(m) == 2 and m[0]['role'] == 'user' and m[1]['role'] == 'assistant':
            rows.append((r['id'], m[0]['content'], m[1]['content']))
random.Random(3).shuffle(rows); rows = rows[:mx]


def loops(t):
    w = t.split(); g = [' '.join(w[i:i + 8]) for i in range(max(0, len(w) - 8))]
    return bool(g) and len(set(g)) < 0.6 * len(g)


llm = LLM(model=exp, dtype='bfloat16', gpu_memory_utilization=0.28, max_model_len=4096, seed=1234, attention_backend='TRITON_ATTN')
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True) for _, u, _ in rows]
outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1536))
n = nl = nt = 0
with open(out, 'w') as f:
    for (i, u, teacher), o in zip(rows, outs):
        c = o.outputs[0]; trunc = c.finish_reason == 'length'; lp = loops(c.text)
        nl += lp; nt += trunc
        if lp or trunc:
            f.write(json.dumps({'id': i + '-greedy', 'src': 'greedy_loop', 'messages': [{'role': 'user', 'content': u}],
                                'chosen': teacher, 'rejected': c.text}, ensure_ascii=False) + '\n'); n += 1
print(f'GREEDY_LOOP_PAIRS {len(rows)} prompts: greedy loops {nl} ({100 * nl / max(1, len(rows)):.0f}%), truncated {nt} -> {n} pairs')
