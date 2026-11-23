#!/usr/bin/env python3
"""Teacher replies for DPO prompts the Saga policy never solved (2026-11-22; eval pod, /opt/chat17/vllm venv).
Qwen3-30B-A3B-Instruct-2507-FP8 (local), offline vLLM, N replies per prompt (T 0.7, top-p 0.9, up to 1,536 tokens), a short
system prompt asking for exact constraint following in a natural style. Verification / pairing happens on M (dpo_pairs_teacher.py).
usage: teacher_gen.py NONE.jsonl OUT.jsonl [--n 4] [--util 0.88]"""
import argparse, json, os
from vllm import LLM, SamplingParams
ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--n', type=int, default=4)
ap.add_argument('--util', type=float, default=0.88)
ap.add_argument('--model', default='/opt/chat17/models/Qwen3-30B-A3B-Instruct-2507-FP8')
ap.add_argument('--shard', default='0/1')
a = ap.parse_args()
SYS = ('Follow every instruction in the user message exactly, including all formatting, length, casing, punctuation and '
       'wording constraints; when constraints are combined, satisfy all of them at once. Write naturally and to the point. '
       'Do not mention the constraints or add notes about them.')
si, sk = map(int, a.shard.split('/'))
rows = [json.loads(l) for i, l in enumerate(open(a.inp)) if i % sk == si]
llm = LLM(model=a.model, gpu_memory_utilization=a.util, max_model_len=8192, seed=7,
          max_num_seqs=1024, enable_prefix_caching=True,
          **({'attention_backend': os.environ['TEACHER_ATTN']} if os.environ.get('TEACHER_ATTN') else {}))  # B300 (M): TRITON_ATTN
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': r['user']}], tokenize=False,
                                   add_generation_prompt=True) for r in rows]
outs = llm.generate(prompts, SamplingParams(n=a.n, temperature=0.7, top_p=0.9, max_tokens=1536, seed=7))
with open(a.out, 'w') as f:
    for r, o in zip(rows, outs):
        r['teacher'] = [{'text': c.text, 'truncated': c.finish_reason == 'length'} for c in o.outputs]
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('TEACHER_GEN', len(rows), 'x', a.n, flush=True)
