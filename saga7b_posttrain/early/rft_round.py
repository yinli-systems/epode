"""On-policy rejection sampling (RFT): the CURRENT Saga model answers verifiable prompts; only verified-correct, non-repetitive answers are kept.
Prompts: math (NuminaMath with numeric \\boxed answers, mixed difficulty), semantic train items (semdata), fresh puzzles (puzzles2), code (KodCode, pytest).
Per prompt: n samples at T=0.8; keep up to 2 distinct correct ones (shortest first); prompts the model always solves (n/n) are down-sampled,
prompts it never solves are logged as 'hard' for the teacher pass. usage: rft_round.py HFX OUT.jsonl [N_PER_KIND]"""
import json, os, re, sys, random, glob, collections
sys.path.insert(0, '/opt/saga_loop/code'); sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
HFX, OUT = sys.argv[1], sys.argv[2]; NK = int(sys.argv[3]) if len(sys.argv) > 3 else 6000; R = random.Random(int(os.environ.get('SEED', '7')))
from vllm import LLM, SamplingParams
import chat_format as CF
enc = CF.encoder('saga7b'); stop = [CF.END_ID['saga7b'], CF.EOT_ID['saga7b']]
llm = LLM(HFX, max_num_seqs=int(os.environ.get('MAXSEQS', '768')), max_num_batched_tokens=int(os.environ.get('MAXBT', '32768')), enable_prefix_caching=True, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=float(os.environ.get('UTIL', '0.30')), attention_backend='TRITON_ATTN')
tok = llm.get_tokenizer()
import semdata, puzzles2
from stopclean import clean
EVALQ = set(json.loads(l)['q'] for l in open('/opt/saga_loop/eval/semset.jsonl'))
def boxed(s):
    i = s.rfind('\\boxed{');
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1].strip()
def num(x):
    try: return float(str(x).replace(',', '').replace('$', '').strip().rstrip('.'))
    except Exception: return None
def final(t):
    b = boxed(t)
    if b: return b
    m = re.findall(r'(?:answer is|Answer:|答案是|答案[:：])\s*[:：]?\s*([^\n。]+)', t)
    return m[-1].strip().strip('*').strip() if m else t[-120:]
def norm(x): return re.sub(r'[\s\.\。\*“”"\'()（）:：,，$]', '', str(x)).lower()
def looped(t):
    w = t.split(); g = collections.Counter(tuple(w[i:i + 6]) for i in range(max(0, len(w) - 5)))
    return bool(g) and g.most_common(1)[0][1] >= 3
items = []
# math
rows = []
for l in open('/opt/saga_loop/data/big/math_big.jsonl'):
    r = json.loads(l); a = boxed(r['messages'][-1]['content'])
    if a is not None and num(a) is not None: rows.append((r['messages'][0]['content'], a))
R.shuffle(rows)
NKM = int(os.environ.get('NK_MATH', NK))
for q, a in rows[:NKM]: items.append(dict(kind='math', q=q + R.choice(['', '\n\nPut the final answer in \\boxed{}.', '\n\n最后把答案写在 \\boxed{} 里。']), gold=a))
# semantic
sem = [it for it in semdata.load('train', R) if it['q'] not in EVALQ]; R.shuffle(sem)
for it in sem[:NK]:
    suf = ('\n\n请简要说明理由，最后写“答案：X”。' if it['lang'] == 'zh' else "\n\nExplain briefly, then end with 'Answer: X'.")
    items.append(dict(kind='sem', q=it['q'] + suf, gold=it['gold'], it=it))
# puzzles
for p in puzzles2.make2(NK // 2, seed=R.randint(10**4, 10**6)):
    if p['q'] not in EVALQ: items.append(dict(kind='pz', q=p['q'], gold=p['gold'], acc=p['acc']))
def correct(x, t):
    f = final(t)
    if x['kind'] == 'math':
        a, b = num(f), num(x['gold']); return a is not None and b is not None and abs(a - b) < 1e-6 * max(1, abs(b))
    if x['kind'] == 'pz': return any(norm(a) and norm(a) in norm(f) for a in x['acc'])
    it = x['it']; nf = norm(f)
    if it['kind'] == 'mc':
        m = re.match(r'\(?([A-H])\b', f.strip()) or re.search(r'\b([A-H])\b', f)
        return (m.group(1) == it['gold']) if m else norm(it['opts'][ord(it['gold']) - 65]) in nf
    if it['kind'] == 'yn':
        y = False if nf.startswith(('no', '否', '不', 'false')) else True if nf.startswith(('yes', '是', '对', '相同', '一样', 'true')) else None
        return y is not None and y == (it['gold'] in ('yes', '是'))
    return any(norm(a) and norm(a) in nf for a in it['acc'])
N = int(os.environ.get('RFT_N', '4'))
outs = llm.generate([{'prompt_token_ids': CF.prompt_ids('saga7b', [{'role': 'user', 'content': x['q']}], enc)[-6000:]} for x in items],
                    SamplingParams(n=N, temperature=0.8, top_p=0.95, max_tokens=1200, stop_token_ids=stop), use_tqdm=False)
keep, hard, st = [], [], collections.Counter()
for x, o in zip(items, outs):
    good = []
    for y in o.outputs:
        t = tok.decode(list(y.token_ids), skip_special_tokens=True).strip()
        if y.finish_reason == 'stop' and not looped(t) and correct(x, t): good.append(clean(t))
    st[x['kind'] + '_solved'] += bool(good); st[x['kind']] += 1
    if not good: hard.append(x['q']); continue
    if len(good) == N and R.random() < 0.6: continue  # already easy: keep only some
    for t in sorted(set(good), key=len)[:2]: keep.append(dict(src='rft_' + x['kind'], messages=[{'role': 'user', 'content': x['q']}, {'role': 'assistant', 'content': t}]))
R.shuffle(keep)
with open(OUT, 'w') as f:
    for r in keep: f.write(json.dumps(r, ensure_ascii=False) + '\n')
with open(OUT.replace('.jsonl', '_hard.jsonl'), 'w') as f:
    for q in hard: f.write(json.dumps(dict(q=q), ensure_ascii=False) + '\n')
print('RFT_DATA', len(keep), 'hard', len(hard), json.dumps({k: (round(100 * st[k + '_solved'] / st[k], 1) if st[k] else 0) for k in ('math', 'sem', 'pz')}), flush=True)
