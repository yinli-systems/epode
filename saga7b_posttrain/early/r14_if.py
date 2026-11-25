"""Verified instruction-following SFT: teacher answers the 60k constraint prompts (2 samples each); every response is checked with
the IFEval instruction checkers (all constraints must pass), sign-offs stripped (re-checked after cleaning). usage: r14_if.py IN OUT"""
import json, os, re, sys
sys.path.insert(0, '/opt/saga_loop/code')
from stopclean import clean
from lm_eval.tasks.ifeval import instructions_registry as IR
from vllm import LLM, SamplingParams
IN, OUT = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(IN)]
SYS = "You are a precise, helpful assistant. Follow every formatting and content constraint in the user's message exactly, while still answering the request well and naturally. Do not mention the constraints."
llm = LLM(os.environ['TEACHER'], max_model_len=8192, gpu_memory_utilization=float(os.environ.get('UTIL', '0.42')), seed=21, attention_backend='TRITON_ATTN')
outs = llm.chat([[{'role': 'system', 'content': SYS}, {'role': 'user', 'content': r['prompt']}] for r in rows], SamplingParams(n=2, temperature=0.7, top_p=0.95, max_tokens=1500), use_tqdm=False)
def ok(r, t):
    for iid, kw in zip(r['instruction_id_list'], r['kwargs']):
        inst = IR.INSTRUCTION_DICT[iid](iid); inst.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        a = inst.get_instruction_args()
        if a and 'prompt' in a: inst.build_description(prompt=r['prompt'])
        if not (t.strip() and inst.check_following(t)): return False
    return True
with open(OUT + '.raw', 'w') as f:
    for r, o in zip(rows, outs): f.write(json.dumps(dict(id=r['id'], outs=[x.text for x in o.outputs]), ensure_ascii=False) + '\n')
n = 0
with open(OUT, 'w') as f:
    for r, o in zip(rows, outs):
        for x in o.outputs:
            if x.finish_reason != 'stop': continue
            t = x.text.strip(); tc = clean(t)
            t = tc if ok(r, tc) else t
            try: good = ok(r, t)
            except Exception: good = False
            if good:
                f.write(json.dumps(dict(id=r['id'], src='r14_if_verified', messages=[{'role': 'user', 'content': r['prompt']}, {'role': 'assistant', 'content': t}]), ensure_ascii=False) + '\n'); n += 1; break
print('R14_IF', n, 'of', len(rows), flush=True)
