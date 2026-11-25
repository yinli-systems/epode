"""Incremental version of r15_reason.py (2026-11-25). Same items, teacher, prompt, sampling and gold-answer filter, but the items are
generated in chunks of CHUNK (default 1000): after every chunk the kept rows are appended to OUT, the number of processed items is
written to OUT.progress and a line 'R15INC done/total kept' is printed, so progress is visible and a restart resumes where it stopped
(the item order is the same seeded order). usage: r15_reason_inc.py OUT N_MATH [MATH_SOURCE_JSONL] [TAG]
(MATH_SOURCE defaults to math_big.jsonl; with math_hard.jsonl and TAG=R18_MATHHARD it replaces r18_mathhard.py; for that source the
logic / multistep items are skipped, as in r18_driver.sh's sed copy they were kept - here they are only added for the default source)."""
import json, os, random, re, sys
sys.path.insert(0, '/opt/saga_loop/code')
OUT, NM = sys.argv[1], int(sys.argv[2])
SRC = sys.argv[3] if len(sys.argv) > 3 else '/opt/saga_loop/data/big/math_big.jsonl'
TAG = sys.argv[4] if len(sys.argv) > 4 else 'R15_REASON'
CHUNK = int(os.environ.get('CHUNK', '1000'))
R = random.Random(15); L = 'ABCDEFGH'
items = []
rows = [json.loads(l) for l in open(SRC)]; R.shuffle(rows)
def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d: d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1]
for r in rows[:NM]:
    g = boxed(r['messages'][1]['content'])
    if g: items.append(dict(q=r['messages'][0]['content'], gold=g, kind='math'))
if SRC.endswith('math_big.jsonl'):
    from datasets import load_dataset
    def mc(q, opts, gold, k): items.append(dict(q=q + '\n\n' + '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(opts)) + '\nAnswer with the option letter.', gold=gold, kind=k))
    for r in load_dataset('lucasmccabe/logiqa', split='train').shuffle(seed=5).select(range(3000)): mc(r['context'] + '\n' + r['query'], r['options'], L[int(r['correct_option'])], 'logiqa')
    for r in load_dataset('metaeval/reclor', split='train').shuffle(seed=5).select(range(3000)): mc(r['context'] + '\n' + r['question'], r['answers'], L[int(r['label'])], 'reclor')
    for r in load_dataset('tau/commonsense_qa', split='train').shuffle(seed=5).select(range(2000)): mc(r['question'], r['choices']['text'], r['answerKey'], 'csqa')
    import puzzles
    for p in puzzles.make_multistep(3000): items.append(dict(q=p['q'], gold=p['gold'], kind='multistep'))
norm = lambda s: re.sub(r'[\s\$\\{}()\.,。]|\\text|dfrac|frac', '', str(s)).lower()
start = int(open(OUT + '.progress').read().split()[0]) if os.path.exists(OUT + '.progress') else 0
print(TAG + 'INC start', start, 'of', len(items), flush=True)
from vllm import LLM, SamplingParams
llm = LLM('/opt/saga_loop/dl/qwen3_30b_thinking_fp8', max_num_seqs=int(os.environ.get('MAXSEQS', '768')), max_num_batched_tokens=int(os.environ.get('MAXBT', '32768')), enable_prefix_caching=True, max_model_len=20000, gpu_memory_utilization=float(os.environ.get('UTIL', '0.45')), seed=15, attention_backend='TRITON_ATTN')
SYS = "Reason carefully and efficiently. In the final answer, give a clear step-by-step solution, then end with 'So the answer is X.' (for math also put X in \\boxed{}). For Chinese questions answer in Chinese ending with '所以答案是X。'"
sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=int(os.environ.get('MAXTOK', '8192')))
n = sum(1 for _ in open(OUT)) if os.path.exists(OUT) else 0; st = {}
for a in range(start, len(items), CHUNK):
    chunk = items[a:a + CHUNK]
    outs = llm.chat([[{'role': 'system', 'content': SYS}, {'role': 'user', 'content': it['q']}] for it in chunk], sp, use_tqdm=False)
    with open(OUT, 'a') as f:
        for it, o in zip(chunk, outs):
            x = o.outputs[0]
            if x.finish_reason != 'stop': st['cut'] = st.get('cut', 0) + 1; continue
            txt = x.text; think = ''
            if '</think>' in txt: think, txt = txt.split('</think>', 1); think = think.replace('<think>', '').strip()
            ans = txt.strip()
            got = boxed(ans) if it['kind'] == 'math' else (re.findall(r'answer is\s*\**\(?([A-H]|-?\d+)\b', ans, re.I) or re.findall(r'答案是\s*\(?([A-H]|-?\d+)', ans) or [None])[-1]
            if got is None or norm(got) != norm(it['gold']): st['wrong'] = st.get('wrong', 0) + 1; continue
            if len(ans) < 80 or len(ans) > 6000: st['len'] = st.get('len', 0) + 1; continue
            f.write(json.dumps(dict(id=f"{TAG.lower()}-{n}", src=TAG.lower() + '_' + it['kind'], messages=[{'role': 'user', 'content': it['q']}, {'role': 'assistant', 'content': ans}],
                                    think=think[:20000]), ensure_ascii=False) + '\n'); n += 1; st[it['kind']] = st.get(it['kind'], 0) + 1
    done = min(a + CHUNK, len(items))
    open(OUT + '.progress', 'w').write(f'{done} {len(items)} {n}\n')
    print(TAG + 'INC', done, '/', len(items), 'kept', n, json.dumps(st), flush=True)
print(TAG, n, 'of', len(items), json.dumps(st), flush=True)
