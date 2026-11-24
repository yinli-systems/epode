"""Build long-context chat SFT data (programmatic, no teacher): multi-doc QA (SQuAD train), multi-needle KV recall (en/zh),
CoQA multi-turn over a buried story, concatenated long multi-turn chats (mt_v4), zh long-doc QA. Writes OUT/*.jsonl
({'id','src','messages'}). Lengths spread 3k..15k tokens. usage: lcdata.py OUTDIR"""
import json, random, re, sys, os, ast
import chat_format as CF
from datasets import load_dataset
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
enc = CF.encoder('saga7b'); ntok = lambda s: len(enc(s))
R = random.Random(int(os.environ.get("LC_SEED", "20261124")))
TL = lambda: R.choice([int(x) for x in os.environ.get("LC_LENS", "3000,5000,7000,9000,11000,13000,15000").split(",")])
sq = load_dataset('rajpurkar/squad', split='train')
ctx = list(dict.fromkeys(sq['context'])); ctok = {}
def ct(c):
    if c not in ctok: ctok[c] = ntok(c)
    return ctok[c]
def msgs_of(r):
    m = r['messages']; return ast.literal_eval(m) if isinstance(m, str) else m
mt = [json.loads(l) for l in open('/workspace/saga_deep_runs/mt_v4.clean.jsonl')]
zh_par = []
for r in mt:
    if r.get('lang') == 'zh':
        for m in msgs_of(r):
            if m['role'] == 'assistant' and len(m['content']) > 200: zh_par.append(m['content'].strip())
for l in open('/workspace/saga_deep_runs/longdoc.jsonl'):
    r = json.loads(l)
    if 'zh' in r['src']:
        u = msgs_of(r)[0]['content']; zh_par += [p for p in u.split('\n\n') if len(p) > 150]
print('zh paragraphs', len(zh_par), flush=True)
def fill(pool, target, avoid=()):
    out, n = [], 0
    while n < target:
        p = R.choice(pool)
        if p in avoid: continue
        out.append(p); n += (ct(p) if pool is ctx else len(p) // 1.6) + 4
    return out
def w(name, rows):
    with open(f'{OUT}/{name}.jsonl', 'w') as f:
        for i, m in enumerate(rows): f.write(json.dumps(dict(id=f'{name}-{i}', src=name, messages=m), ensure_ascii=False) + '\n')
    print('WROTE', name, len(rows), flush=True)
# 1. multi-doc QA
by_ctx = {}
for r in sq: by_ctx.setdefault(r['context'], []).append(r)
keys = list(by_ctx); R.shuffle(keys); rows = []
INSTR = ["Answer the question using the documents below.", "Here are some documents. Read them and answer my question at the end.",
         "Use only the following documents to answer.", "I'm pasting a bunch of articles. Find the answer to my question."]
for c in keys[:int(os.environ.get("LC_NQA", "4500"))]:
    qs = by_ctx[c]; q = R.choice(qs); a = q['answers']['text'][0]
    parts = fill(ctx, TL() - ct(c), avoid={c}); k = R.randint(0, len(parts) // 2 if os.environ.get('LC_FAR') else len(parts)); parts.insert(k, c)
    sents = re.split(r'(?<=[.!?])\s+', c); sent = next((s for s in sents if a in s), a)
    doc = "\n\n".join(f"Document {i+1}:\n{p}" for i, p in enumerate(parts))
    user = f"{R.choice(INSTR)}\n\n{doc}\n\nQuestion: {q['question']}"
    ans = R.choice([f"{a}.\n\nThis comes from Document {k+1}, which says: \"{sent.strip()}\"",
                    f"According to Document {k+1}, the answer is **{a}**. The relevant line: \"{sent.strip()}\"",
                    f"**{a}** — Document {k+1} states: \"{sent.strip()}\""])
    m = [{'role': 'user', 'content': user}, {'role': 'assistant', 'content': ans}]
    if R.random() < 0.35 and len(qs) > 1:   # follow-up turn on the same long context
        q2 = R.choice([x for x in qs if x is not q]); a2 = q2['answers']['text'][0]
        s2 = next((s for s in sents if a2 in s), a2)
        m += [{'role': 'user', 'content': q2['question']}, {'role': 'assistant', 'content': f"That's also in Document {k+1}: {a2}. (\"{s2.strip()}\")"}]
    rows.append(m)
w('lc_mdqa', rows)
# 2. multi-needle KV (en + zh)
rows = []
ADJ = ['crimson', 'silent', 'golden', 'hollow', 'frozen', 'lucky', 'bitter', 'velvet', 'iron', 'paper', 'northern', 'electric']
NOUN = ['falcon', 'harbor', 'lantern', 'orchard', 'comet', 'violin', 'glacier', 'meadow', 'compass', 'temple', 'river', 'engine']
ZA = ['赤红', '寂静', '金色', '空心', '冰封', '幸运', '苦涩', '天鹅绒', '钢铁', '纸做的', '北方', '闪电']
ZN = ['猎鹰', '港口', '灯笼', '果园', '彗星', '小提琴', '冰川', '草地', '罗盘', '神庙', '河流', '引擎']
for i in range(int(os.environ.get("LC_NKV", "2400"))):
    zh = i % 3 == 2; n = R.randint(4, 24)
    facts = {}
    while len(facts) < n:
        k = (R.choice(ZA) + '的' + R.choice(ZN)) if zh else f"{R.choice(ADJ)} {R.choice(NOUN)}"
        facts[k] = str(R.randint(10000, 999999))
    parts = fill(zh_par if zh else ctx, TL())
    for k, v in facts.items():
        parts.insert(R.randint(0, len(parts) * 2 // 3 if os.environ.get('LC_FAR') else len(parts)), f"（备注：“{k}”对应的编号是 {v}。）" if zh else f"(Note: the code for the {k} is {v}.)")
    ask = R.sample(list(facts), R.choice([1, 1, 2, 3]))
    if zh:
        user = "下面是一些资料，里面夹着若干条编号备注。\n\n" + "\n\n".join(parts) + "\n\n请告诉我：" + "、".join(f"“{k}”" for k in ask) + "对应的编号分别是多少？"
        ans = "\n".join(f"- “{k}”的编号是 **{facts[k]}**" for k in ask) if len(ask) > 1 else f"“{ask[0]}”对应的编号是 **{facts[ask[0]]}**。"
    else:
        user = "Below is a long text with some coded notes hidden in it.\n\n" + "\n\n".join(parts) + "\n\nWhat are the codes for " + ", ".join(f"the {k}" for k in ask) + "?"
        ans = "\n".join(f"- The {k}: **{facts[k]}**" for k in ask) if len(ask) > 1 else f"The code for the {ask[0]} is **{facts[ask[0]]}**."
    m = [{'role': 'user', 'content': user}, {'role': 'assistant', 'content': ans}]
    absent = (R.choice(ZA) + '的' + R.choice(ZN)) if zh else f"{R.choice(ADJ)} {R.choice(NOUN)}"
    if R.random() < 0.3 and absent not in facts:   # teach "not in the text" honesty
        m += [{'role': 'user', 'content': f"那“{absent}”呢？" if zh else f"And the {absent}?"},
              {'role': 'assistant', 'content': f"资料里没有提到“{absent}”的编号，所以我没法给出。" if zh else f"There's no note about the {absent} anywhere in the text, so I can't give you a code for it."}]
    rows.append(m)
w('lc_kv', rows)
# 3. CoQA multi-turn over a buried story
co = load_dataset('stanfordnlp/coqa', split='train'); stories = list(co['story']); rows = []
for r in co.select(range(2500)):
    parts = fill(stories, TL() - ntok(r['story']), avoid={r['story']}) if False else []
    n = 0
    while n < TL() - ntok(r['story']):
        s = R.choice(stories)
        if s != r['story']: parts.append(s); n += len(s) // 4
    k = R.randint(0, len(parts)); parts.insert(k, r['story'])
    doc = "\n\n".join(f"[Story {i+1}]\n{p}" for i, p in enumerate(parts))
    qs, As = r['questions'], r['answers']['input_text']; T = min(len(qs), R.randint(3, 8))
    m = [{'role': 'user', 'content': f"Here are several stories.\n\n{doc}\n\nI want to talk about Story {k+1}. {qs[0]}"}, {'role': 'assistant', 'content': As[0][0].upper() + As[0][1:] + ('' if As[0].endswith('.') else '.')}]
    for t in range(1, T):
        m += [{'role': 'user', 'content': qs[t]}, {'role': 'assistant', 'content': As[t][0].upper() + As[t][1:] + ('' if As[t].endswith('.') else '.')}]
    rows.append(m)
w('lc_coqa', rows)
# 4. long multi-turn: chain several conversations (topic switches), loss on all assistant turns
rows = []
mts = [msgs_of(r) for r in mt]
for i in range(2000):
    conv, n = [], 0; target = TL()
    while n < target:
        c = R.choice(mts)
        if not c or c[-1]['role'] != 'assistant' or c[0]['role'] == 'system': continue
        conv += c; n += sum(len(x['content']) for x in c) // 3.5
    rows.append(conv)
w('lc_mtchain', rows)
