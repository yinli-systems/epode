"""R12 targeted-fix SFT data from the teacher, every item verified or strictly judged:
 A) reasoning CoT (commonsense_qa, social_i_qa, logiqa, reclor, strategy-qa): keep only if final answer == gold
 B) zh/en empathy & chat with a PLAIN persona (concrete, no metaphor piles, no invented context), 2 samples -> strict judge, keep best >= 8
 C) constrained creative tasks (humor, voice/role, prompt expansion, rewrite) synthesized by the teacher, answered, strictly judged
usage: r12_data.py OUT.jsonl"""
import json, os, random, re, sys, ast
from datasets import load_dataset
from vllm import LLM, SamplingParams
OUT = sys.argv[1]; R = random.Random(12)
evalq = set()
for f in ['mt_bench', 'empathy_en', 'empathy_zh', 'zh_chat', 'rewrite']:
    for l in open(f'/opt/chat17/evalsets/{f}.jsonl'):
        for u in json.loads(l)['users']: evalq.add(u.strip()[:40])
L = 'ABCDEFGH'
items = []
def mc(q, opts, gold, src): items.append(dict(src=src, q=q + '\n\n' + '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(opts)), gold=gold))
d = load_dataset('tau/commonsense_qa', split='train').shuffle(seed=1).select(range(2200))
for r in d: mc(r['question'], r['choices']['text'], r['answerKey'], 'csqa')
d = load_dataset('allenai/social_i_qa', split='train').shuffle(seed=1).select(range(1800))
for r in d: mc(r['context'] + ' ' + r['question'], [r['answerA'], r['answerB'], r['answerC']], L[int(r['label']) - 1], 'siqa')
d = load_dataset('lucasmccabe/logiqa', split='train').shuffle(seed=1).select(range(1500))
for r in d: mc(r['context'] + '\n' + r['query'], r['options'], L[int(r['correct_option'])], 'logiqa')
d = load_dataset('metaeval/reclor', split='train').shuffle(seed=1).select(range(1500))
for r in d: mc(r['context'] + '\n' + r['question'], r['answers'], L[int(r['label'])], 'reclor')
d = load_dataset('wics/strategy-qa', split='test').shuffle(seed=1).select(range(1500))
for r in d: items.append(dict(src='strategyqa', q=r['question'] + ' (yes or no)', gold='yes' if r['answer'] else 'no'))
for name, cfg, sp, fn in [('ehovy/race', 'high', 'train', 'race'), ('ucinlp/drop', None, 'train', 'drop'), ('aps/super_glue', 'rte', 'train', 'rte'), ('aps/super_glue', 'wic', 'train', 'wic')]:
    try:
        d = (load_dataset(name, cfg, split=sp) if cfg else load_dataset(name, split=sp)).shuffle(seed=1)
        d = d.select(range(min(len(d), 1500)))
        for r in d:
            if fn == 'race': mc(r['article'] + '\n\n' + r['question'], r['options'], r['answer'], 'race')
            elif fn == 'drop':
                g = (r['answers_spans']['spans'] or [''])[0]
                if g: items.append(dict(src='drop', q=r['passage'] + '\n\nQuestion: ' + r['question'] + ' (give the final answer after "Answer:")', gold=g))
            elif fn == 'rte': items.append(dict(src='rte', q=f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}\nDoes the premise entail the hypothesis? (yes or no)", gold='yes' if r['label'] == 0 else 'no'))
            elif fn == 'wic': items.append(dict(src='wic', q=f"Does the word '{r['word']}' have the same meaning in both sentences? (yes or no)\n1. {r['sentence1']}\n2. {r['sentence2']}", gold='yes' if r['label'] == 1 else 'no'))
        print('SEM', fn, 'ok', flush=True)
    except Exception as e: print('SEM skip', fn, str(e)[:80], flush=True)
SYS_R = "Solve carefully. Reason step by step in 2-6 short sentences, checking each option against the facts. End with a final line exactly 'Answer: X' (the option letter, or yes/no)."
PLAIN = """You are Saga: warm, sharp and honest - a thoughtful friend with real expertise.
- Use plain, concrete words. At most one simple image or metaphor, and only if it makes things clearer.
- Respond to exactly what the user said; never assume facts they did not mention (family, children, illness, places...). If something important is unknown, ask one short question.
- When someone shares feelings: name the feeling specifically, then offer 1-3 practical, realistic next steps. Be kind; never imply giving up on a person or relationship.
- Never repeat the same sentence pattern or idea across turns; each reply adds something new.
- Be factually careful: if unsure about a name, place or number, say so instead of guessing.
- Reply in the user's language; natural, colloquial Chinese for Chinese. No filler openers, no sign-off questions."""
JUDGE = """Rate the ASSISTANT's last reply from 1 to 10, strictly. Hard caps: invents details the user never said -> max 4; incoherent or
nonsensical metaphors -> max 4; insensitive/harmful advice -> max 3; factual error -> max 5; repeats an earlier reply's pattern -> max 5;
fails the user's explicit request (tone, role, format, language) -> max 4; generic platitudes -> max 6.

{conv}

One sentence of justification, then 'Rating: X'."""
llm = LLM(os.environ['TEACHER'], max_model_len=16384, gpu_memory_utilization=float(os.environ.get('UTIL', '0.45')), seed=12, attention_backend='TRITON_ATTN')
out = []
# A) reasoning
o = llm.chat([[{'role': 'system', 'content': SYS_R}, {'role': 'user', 'content': it['q']}] for it in items], SamplingParams(n=2, temperature=0.6, max_tokens=600, seed=1), use_tqdm=False)
ka = 0
for it, r in zip(items, o):
    for c in r.outputs:
        if it['src'] == 'drop':
            m = re.findall(r'Answer:\s*(.+)', c.text); okk = bool(m) and re.sub(r'\W+', ' ', it['gold'].lower()).strip() in re.sub(r'\W+', ' ', m[-1].lower())
        else:
            m = re.findall(r'Answer:\s*\**\s*([A-Ha-h]|yes|no|Yes|No)\b', c.text); okk = bool(m) and m[-1].lower() == it['gold'].lower()
        if okk:
            out.append(dict(id=f"r12-{it['src']}-{ka}", src='r12_reason_' + it['src'], messages=[{'role': 'user', 'content': it['q']}, {'role': 'assistant', 'content': c.text.strip()}])); ka += 1; break
print('A reasoning kept', ka, 'of', len(items), flush=True)
# B) plain-persona chat (zh-heavy), from mt_v4 / pool prompts not in eval sets
ms = lambda x: ast.literal_eval(x) if isinstance(x, str) else x
conv = []
for l in open('/workspace/saga_deep_runs/mt_v4.clean.jsonl'):
    r = json.loads(l); m = ms(r['messages'])
    ui = [i for i, x in enumerate(m) if x['role'] == 'user']
    if not ui or m[ui[0]]['content'].strip()[:40] in evalq: continue
    k = R.choice(ui); conv.append((r.get('lang', 'en'), m[:k + 1]))
zh = [c for c in conv if c[0] == 'zh']; en = [c for c in conv if c[0] != 'zh']; R.shuffle(zh); R.shuffle(en)
conv = zh[:1800] + en[:1200]
o = llm.chat([[{'role': 'system', 'content': PLAIN}] + c for _, c in conv], SamplingParams(n=2, temperature=0.7, top_p=0.9, max_tokens=900, seed=2), use_tqdm=False)
cands = [(c, x.text.strip()) for (_, c), r in zip(conv, o) for x in r.outputs if x.finish_reason == 'stop']
# C) constrained creative tasks
gen = llm.chat([[{'role': 'user', 'content': f"Write ONE realistic request a user might send to an AI assistant, in {'Chinese' if i % 2 else 'English'}: a short creative or rewriting task with an explicit constraint on tone, role/voice, audience, length or format (e.g. humorous toast as the best man, expand a short idea into a detailed English prompt for a video model, rewrite for kids, write as a grumpy cat). Output only the request."}] for i in range(1400)],
               SamplingParams(temperature=1.0, top_p=0.95, max_tokens=120, seed=3), use_tqdm=False)
cr = [[{'role': 'user', 'content': g.outputs[0].text.strip().strip('"')}] for g in gen if g.outputs[0].text.strip()[:40] not in evalq]
o = llm.chat([[{'role': 'system', 'content': PLAIN}] + c for c in cr], SamplingParams(n=2, temperature=0.8, top_p=0.95, max_tokens=900, seed=4), use_tqdm=False)
cands += [(c, x.text.strip()) for c, r in zip(cr, o) for x in r.outputs if x.finish_reason == 'stop']
show = lambda c, a: '\n\n'.join(('USER: ' if m['role'] == 'user' else 'ASSISTANT: ') + m['content'] for m in c + [{'role': 'assistant', 'content': a}])
js = llm.chat([[{'role': 'user', 'content': JUDGE.format(conv=show(c, a)[-24000:])}] for c, a in cands], SamplingParams(temperature=0.0, max_tokens=120), use_tqdm=False)
best = {}
for (c, a), j in zip(cands, js):
    m = re.findall(r'Rating:\s*(\d+)', j.outputs[0].text); s = int(m[-1]) if m else 0
    key = json.dumps(c, ensure_ascii=False)
    if s >= 8 and (key not in best or s > best[key][0]): best[key] = (s, c, a)
kb = 0
for s, c, a in best.values():
    out.append(dict(id=f'r12-chat-{kb}', src='r12_plain_chat', messages=c + [{'role': 'assistant', 'content': a}])); kb += 1
print('B+C chat/creative candidates', len(cands), 'kept', kb, flush=True)
R.shuffle(out)
with open(OUT, 'w') as f:
    for x in out: f.write(json.dumps(x, ensure_ascii=False) + '\n')
print('R12_DATA', len(out))
