"""Reasoning distillation from Qwen3-30B-A3B-Thinking-2507: math (NuminaMath big, mixed difficulty), logic/reading MCQ (logiqa, reclor,
csqa, siqa), programmatic multi-step problems. The teacher thinks; we keep a cleaned, bounded reasoning trace + final answer only when
the final answer matches gold. Output style: "reasoning steps ... So the answer is X." (no <think> tags). usage: r15_reason.py OUT N_MATH"""
import json, os, random, re, sys
sys.path.insert(0, '/opt/saga_loop/code')
from datasets import load_dataset
from vllm import LLM, SamplingParams
OUT, NM = sys.argv[1], int(sys.argv[2]); R = random.Random(15); L = 'ABCDEFGH'
items = []
rows = [json.loads(l) for l in open('/opt/saga_loop/data/big/math_big.jsonl')]; R.shuffle(rows)
def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d: d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1]
for r in rows[:NM]:
    g = boxed(r['messages'][1]['content'])
    if g: items.append(dict(q=r['messages'][0]['content'], gold=g, kind='math'))
def mc(q, opts, gold, k): items.append(dict(q=q + '\n\n' + '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(opts)) + '\nAnswer with the option letter.', gold=gold, kind=k))
for r in load_dataset('lucasmccabe/logiqa', split='train').shuffle(seed=5).select(range(3000)): mc(r['context'] + '\n' + r['query'], r['options'], L[int(r['correct_option'])], 'logiqa')
for r in load_dataset('metaeval/reclor', split='train').shuffle(seed=5).select(range(3000)): mc(r['context'] + '\n' + r['question'], r['answers'], L[int(r['label'])], 'reclor')
for r in load_dataset('tau/commonsense_qa', split='train').shuffle(seed=5).select(range(2000)): mc(r['question'], r['choices']['text'], r['answerKey'], 'csqa')
import puzzles
for p in puzzles.make_multistep(3000): items.append(dict(q=p['q'], gold=p['gold'], kind='multistep'))
norm = lambda s: re.sub(r'[\s\$\\{}()\.,。]|\\text|dfrac|frac', '', str(s)).lower()
llm = LLM('/opt/saga_loop/dl/qwen3_30b_thinking_fp8', max_num_seqs=int(os.environ.get('MAXSEQS', '768')), max_num_batched_tokens=int(os.environ.get('MAXBT', '32768')), enable_prefix_caching=True, max_model_len=20000, gpu_memory_utilization=float(os.environ.get('UTIL', '0.45')), seed=15, attention_backend='TRITON_ATTN')
SYS = "Reason carefully and efficiently. In the final answer, give a clear step-by-step solution, then end with 'So the answer is X.' (for math also put X in \\boxed{}). For Chinese questions answer in Chinese ending with '所以答案是X。'"
outs = llm.chat([[{'role': 'system', 'content': SYS}, {'role': 'user', 'content': it['q']}] for it in items], SamplingParams(temperature=0.6, top_p=0.95, max_tokens=8192), use_tqdm=False)
n, st = 0, {}
with open(OUT, 'w') as f:
    for it, o in zip(items, outs):
        x = o.outputs[0]
        if x.finish_reason != 'stop': continue
        txt = x.text; think = ''
        if '</think>' in txt: think, txt = txt.split('</think>', 1); think = think.replace('<think>', '').strip()
        ans = txt.strip()
        got = boxed(ans) if it['kind'] == 'math' else (re.findall(r'answer is\s*\**\(?([A-H]|-?\d+)\b', ans, re.I) or re.findall(r'答案是\s*\(?([A-H]|-?\d+)', ans) or [None])[-1]
        if got is None or norm(got) != norm(it['gold']): continue
        if len(ans) < 80 or len(ans) > 6000: continue
        f.write(json.dumps(dict(id=f"r15-{n}", src='r15_reason_' + it['kind'], messages=[{'role': 'user', 'content': it['q']}, {'role': 'assistant', 'content': ans}],
                                think=think[:20000]), ensure_ascii=False) + '\n'); n += 1; st[it['kind']] = st.get(it['kind'], 0) + 1
print('R15_REASON', n, 'of', len(items), json.dumps(st), flush=True)
