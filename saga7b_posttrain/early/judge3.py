"""Strict judge v3 with hard caps (fabrication, incoherence, insensitivity, errors, template repetition). Robust single-transcript judge (Qwen3-30B-A3B-Instruct-2507): 1-10 per conversation on helpfulness/correctness,
engagement & personality, naturalness, non-repetition, language match, instruction following. Reports mean and n per
suite plus parse failures. usage: judge.py NAME [UTIL]"""
import json, re, sys, os
from vllm import LLM, SamplingParams
N = sys.argv[1]; util = float(sys.argv[2]) if len(sys.argv) > 2 else 0.17
O = '/opt/chat17/chat_eval'; rows = [json.loads(l) for l in open(f'{O}/{N}.jsonl')]
P = """You are a very strict, experienced evaluator of chat assistants. Read the whole conversation and rate the ASSISTANT from 1 to 10.
Criteria: (1) helpful, correct, specific content; (2) engaging voice with personality - warm, witty, natural, like a thoughtful
human, not robotic boilerplate; (3) emotional attunement when the user shares feelings; (4) no repetition within or across turns
(repeated phrases, recycled structure, restating earlier replies are serious faults); (5) replies in the user's language;
(6) follows every instruction of every turn, including later-turn edits; (7) appropriate length.
Hard caps (apply the LOWEST that triggers): invents facts or details the user never said (e.g. assumes children, places, events) -> max 4;
incoherent or nonsensical metaphors / sentences -> max 4; advice that is hurtful, insensitive or harmful (e.g. implying the user should
break up, giving up on them) -> max 3; a factual or code error -> max 5; the same sentence template or rhetorical pattern reused 3+ times
(e.g. "you're not X, you're Y" again and again) -> max 5; generic platitudes with no specific substance -> max 6.
Scale: 1-2 broken/incoherent, 3-4 weak, 5-6 acceptable but generic or flawed, 7-8 good, 9-10 excellent like a top assistant.

{conv}

Write at most three sentences of justification, then the final line exactly as: Rating: X"""
def show(c): return '\n\n'.join(('USER: ' if m['role'] == 'user' else 'ASSISTANT: ') + m['content'] for m in c)
llm = LLM(os.environ['TEACHER'], gpu_memory_utilization=util, max_model_len=16384, seed=1, attention_backend='TRITON_ATTN')
outs = llm.chat([[{'role': 'user', 'content': P.format(conv=show(r['conv'])[-40000:])}] for r in rows], SamplingParams(temperature=0.0, max_tokens=400))
by, fail = {}, 0
for r, o in zip(rows, outs):
    m = re.findall(r'Rating:\s*\**\s*\[?\[?\s*(\d+(?:\.\d+)?)', o.outputs[0].text)
    if m: by.setdefault(r['suite'], []).append(min(10.0, float(m[-1])))
    else: fail += 1
res = {s: dict(mean=round(sum(v) / len(v), 3), n=len(v)) for s, v in by.items()}
allv = [x for v in by.values() for x in v]
out = dict(name=N, all=round(sum(allv) / max(1, len(allv)), 3), n=len(allv), fail=fail, suites=res)
json.dump(out, open(f'{O}/judge3_{N}.json', 'w'), indent=1); print('JUDGE3', json.dumps(out))
