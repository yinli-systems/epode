"""R19 long-context TASK data at 64k-128k, built with a 16k-context teacher via hierarchical chunk processing
(Llama-3 report; He et al. 2025 'Scaling instruction-tuned LLMs to million-token contexts via hierarchical synthetic data'):
 A) whole-book QA (en books from l3_long): chunk -> chunk summaries -> book summary; questions: local detail (one chunk), multi-hop (two chunks),
    global (themes / arcs / chronology from the summary); 5-6 Q/A turns after the book; answers grounded and self-checked against the source chunk.
 B) multi-document QA (zh wiki ~100k tok, en wiki): 40-120 articles concatenated; questions from 1-2 articles (with 'which document' grounding),
    plus one unanswerable question (correct answer: not in the documents).
 C) very long multi-session conversation memory: a hidden fact sheet with facts that CHANGE over time -> 30-45 chat sessions (dated) that mention them
    naturally among ordinary chit-chat -> final questions: single fact, aggregation across sessions, latest value after updates, temporal order,
    never-mentioned (abstain). Gold comes from the fact sheet, so the teacher never needs the long history.
 D) whole-book summary (hierarchical) as a task.
usage: r19_long.py OUT.jsonl"""
import json, os, random, re, sys
sys.path.insert(0, '/opt/saga_loop/code')
from stopclean import clean
from vllm import LLM, SamplingParams
OUT = sys.argv[1]; R = random.Random(19)
llm = LLM(os.environ['TEACHER'], max_num_seqs=int(os.environ.get('MAXSEQS', '768')), max_num_batched_tokens=int(os.environ.get('MAXBT', '32768')), enable_prefix_caching=True, max_model_len=16384, gpu_memory_utilization=float(os.environ.get('UTIL', '0.42')), seed=19, attention_backend='TRITON_ATTN')
sp = lambda t=0.6, mx=600: SamplingParams(temperature=t, top_p=0.95, max_tokens=mx)
ask = lambda P, s: [o.outputs[0].text.strip() for o in llm.chat(P, s, use_tqdm=False)]
U = lambda c: [{'role': 'user', 'content': c}]
EN_CH, ZH_CH = 520000, 135000          # ~118k tokens (en 4.4 chars/tok, zh 1.11)
CH_EN, CH_ZH = 24000, 7000             # ~5.5k-6k token chunks
out, st = [], {}
def jparse(t):
    t = t[t.find('['): t.rfind(']') + 1] if '[' in t else t[t.find('{'): t.rfind('}') + 1]
    try: return json.loads(t)
    except Exception: return None
# ---------- A) whole-book QA + D) summary ----------
books = []
for l in open('/opt/saga_loop/data/big/l3_long.jsonl'):
    t = json.loads(l)['text'].lstrip('﻿ï»¿')
    if len(t) > 300000: books.append(t[:R.randint(300000, EN_CH)])
    if len(books) >= 1400: break
chunks = [[b[i:i + CH_EN] for i in range(0, len(b), CH_EN)] for b in books]
flat = [(bi, ci, c) for bi, cs in enumerate(chunks) for ci, c in enumerate(cs)]
summ = ask([U(f"Summarize this part of a book in 5-8 sentences: key events, characters, places, any specific facts (names, numbers, objects).\n\n{c}") for _, _, c in flat], sp(0.3, 350))
bs = {}
for (bi, ci, _), s in zip(flat, summ): bs.setdefault(bi, {})[ci] = s
gsum = ask([U("Below are summaries of consecutive parts of one book. Write a coherent overall summary (8-12 sentences) covering the main plot, characters and how things change.\n\n" + '\n'.join(f"[Part {ci + 1}] {s}" for ci, s in sorted(bs[bi].items()))[:40000]) for bi in range(len(books))], sp(0.3, 600))
QG = """You write test questions for a reader of a long book. {what}
Return JSON list of objects {{"q": question, "a": short correct answer (1-3 sentences, mention the part number(s) where it happens)}}. Only facts stated in the material."""
loc, mh, glo = [], [], []
for bi in range(len(books)):
    cs = chunks[bi]; i = R.randrange(len(cs)); j, k = sorted(R.sample(range(len(cs)), 2)) if len(cs) > 1 else (0, 0)
    loc.append((bi, i, U(QG.format(what=f"Write 2 questions about specific details in this passage (Part {i + 1}).") + f"\n\nPassage (Part {i + 1}):\n{cs[i]}")))
    mh.append((bi, (j, k), U(QG.format(what=f"Write 1 question whose answer needs BOTH Part {j + 1} and Part {k + 1} (e.g. how something changed, connect two events).") + f"\n\nPart {j + 1} summary: {bs[bi][j]}\nPart {k + 1} summary: {bs[bi][k]}")))
    glo.append((bi, None, U(QG.format(what="Write 2 questions about the book as a whole (main conflict, how a character changes, order of major events).") + f"\n\nBook summary: {gsum[bi]}")))
qa = {}
for group in (loc, mh, glo):
    for (bi, _, _), t in zip(group, ask([p for _, _, p in group], sp(0.7, 700))):
        j = jparse(t)
        if isinstance(j, list): qa.setdefault(bi, []).extend([x for x in j if isinstance(x, dict) and x.get('q') and x.get('a')])
# self-check local answers against the chunk
chk = [(bi, x) for bi, (_, i, _) in zip(range(len(books)), loc) for x in qa.get(bi, [])[:2]]
ok = ask([U(f"Passage:\n{chunks[bi][loc[bi][1]]}\n\nQuestion: {x['q']}\nProposed answer: {x['a']}\nIs the answer correct and supported by the passage? Reply YES or NO.") for bi, x in chk], SamplingParams(temperature=0, max_tokens=3))
bad = set(id(x) for (bi, x), o in zip(chk, ok) if not o.upper().startswith('YES'))
BQ = []
for bi in range(len(books)):
    qs = [x for x in qa.get(bi, []) if id(x) not in bad]; R.shuffle(qs)
    if len(qs) < 3: continue
    intro = R.choice(["Here is a book. Read it and answer my questions.", "下面是一本英文小说的全文，请阅读后回答我的问题（可以用中文回答）。", "I'm pasting a long book below. Questions follow."])
    msgs = [{'role': 'user', 'content': f"{intro}\n\n<book>\n{books[bi]}\n</book>\n\n{qs[0]['q']}"}, {'role': 'assistant', 'content': qs[0]['a']}]
    for x in qs[1:5]: msgs += [{'role': 'user', 'content': x['q']}, {'role': 'assistant', 'content': x['a']}]
    if R.random() < 0.35: msgs += [{'role': 'user', 'content': R.choice(['Summarize the whole book.', 'Give me an overall summary of the book.', '用中文概括一下整本书。'])}, {'role': 'assistant', 'content': gsum[bi]}]
    BQ.append(msgs)
out += [dict(src='r19_bookqa', messages=m) for m in BQ]; st['bookqa'] = len(BQ); print('A', len(BQ), flush=True)
# ---------- B) multi-document QA ----------
def wiki(path, n, mn, mx):
    W = []
    for l in open(path):
        t = json.loads(l)['text']
        if mn < len(t) < mx: W.append(t)
        if len(W) >= n: break
    return W
for lang, path, budget in [('zh', '/opt/saga_loop/data/kmix/wiki_zh.jsonl', ZH_CH), ('en', '/opt/saga_loop/data/kmix/wiki_en.jsonl', EN_CH)]:
    if not os.path.exists(path): path = path.replace('kmix', 'kcpt2')
    W = wiki(path, 160000, 800, 12000); R.shuffle(W); sets, k = [], 0
    while k < len(W) and len(sets) < 1600:
        docs, tot = [], 0; tgt = R.randint(int(budget * 0.5), budget)
        while k < len(W) and tot < tgt: docs.append(W[k]); tot += len(W[k]); k += 1
        sets.append(docs)
    pick = [(si, R.randrange(len(d))) for si, d in enumerate(sets)]
    qs = ask([U(("根据下面这篇文章出2个具体的问题（答案必须在文中），返回JSON列表[{\"q\":问题,\"a\":简短答案}]。" if lang == 'zh' else "Write 2 specific questions answerable from this article. Return JSON list [{\"q\":..., \"a\": short answer}].") + f"\n\n{sets[si][di][:12000]}") for si, di in pick], sp(0.7, 500))
    MD = []
    for (si, di), t in zip(pick, qs):
        j = jparse(t)
        if not isinstance(j, list) or not j: continue
        docs = '\n\n'.join(f"[{'文档' if lang == 'zh' else 'Document'} {i + 1}]\n{d}" for i, d in enumerate(sets[si]))
        head = "以下是多篇文档，请根据它们回答问题，并说明答案来自哪篇文档。" if lang == 'zh' else "Answer using the documents below and say which document the answer comes from."
        msgs = []
        for n_, x in enumerate([x for x in j if isinstance(x, dict) and x.get('q') and x.get('a')][:2]):
            a = (f"{x['a']}（见文档 {di + 1}）" if lang == 'zh' else f"{x['a']} (Document {di + 1})")
            msgs += [{'role': 'user', 'content': (f"{head}\n\n{docs}\n\n" if n_ == 0 else '') + x['q']}, {'role': 'assistant', 'content': a}]
        if msgs:
            msgs += [{'role': 'user', 'content': '这些文档里有没有提到火星上第一座城市的名字？' if lang == 'zh' else 'Do the documents say who won the 2031 World Cup?'},
                     {'role': 'assistant', 'content': '没有，这些文档里没有相关信息。' if lang == 'zh' else 'No — none of the documents mention that.'}]
            MD.append(msgs)
    out += [dict(src=f'r19_multidoc_{lang}', messages=m) for m in MD]; st[f'multidoc_{lang}'] = len(MD); print('B', lang, len(MD), flush=True)
# ---------- C) long multi-session conversation memory ----------
NC = 700
FS = ask([U(R.choice(["Invent a realistic person (an AI-assistant user). Output JSON: {\"name\":..., \"facts\":[...]} with 14 facts about their life that would come up in chats over months "
                      "(job, city, pets, plans, people, hobbies, numbers, dates). 4 of the facts must CHANGE later: give them as {\"fact\":..., \"later\":new value}. Plain strings otherwise.",
                      "虚构一个真实感强的用户（经常和AI助手聊天）。输出JSON：{\"name\":名字, \"facts\":[...]}，包含14条在几个月聊天中会提到的生活信息（工作、城市、宠物、计划、人、爱好、数字、日期）。其中4条之后会变化，写成{\"fact\":原来,\"later\":后来}。其余为字符串。"])) for _ in range(NC)], sp(1.0, 900))
CM = []
for fs in FS:
    j = jparse(fs)
    if not isinstance(j, dict) or not isinstance(j.get('facts'), list) or len(j['facts']) < 10: continue
    CM.append(j)
nsess = [R.randint(45, 85) for _ in CM]
plans = []
for ci, j in enumerate(CM):
    facts = j['facts']; ev = []
    for f in facts:
        if isinstance(f, dict) and f.get('fact'): a, b = sorted(R.sample(range(nsess[ci]), 2)); ev += [(a, f['fact']), (b, 'UPDATE: ' + str(f.get('later')))]
        elif isinstance(f, str): ev.append((R.randrange(nsess[ci]), f))
    plans.append(ev)
zh_of = lambda j: bool(re.search(r'[一-鿿]', json.dumps(j, ensure_ascii=False)))
TOPICS = ['cooking', 'a work problem', 'travel plans', 'a book or movie', 'health/fitness', 'learning a skill', 'a gift idea', 'money', 'a coding question', 'feelings after a long day', 'weekend plans', 'a news topic']
sess_p, meta = [], []
for ci, (j, ev) in enumerate(zip(CM, plans)):
    zh = zh_of(j)
    for s in range(nsess[ci]):
        f = [t for k, t in ev if k == s]; top = R.choice(TOPICS)
        sess_p.append(U((f"写一段{j['name']}和AI助手的自然中文对话（6-10轮，用户/助手交替，用'用户：'和'助手：'开头），主要聊{top}。" if zh else
                         f"Write a natural chat between {j['name']} and an AI assistant (6-10 turns, alternating, lines start with 'User:' and 'Assistant:'), mostly about {top}. ")
                        + ((f"对话中要自然地顺带提到这些个人信息：{'; '.join(f)}（UPDATE表示情况发生了变化）。" if zh else f" The user should casually mention: {'; '.join(f)} (UPDATE means it changed).") if f else '')
                        + (" 助手回答要简洁自然。" if zh else " Assistant replies are concise and natural.")))
        meta.append((ci, s))
sess = ask(sess_p, sp(0.9, 1600))
conv = {}
for (ci, s), t in zip(meta, sess):
    turns = re.findall(r'^\W*(用户|助手|User|Assistant)\W*[:：]\**\s*(.+)$', t, re.M)
    if len(turns) >= 4: conv.setdefault(ci, []).append((s, turns))
FQ = ask([U(("根据这些按时间排列的用户信息（UPDATE是后来的变化），出6个测试AI记忆的问题和标准答案，返回JSON列表[{\"q\":..,\"a\":..}]：2个问具体事实，1个问变化后的最新情况，1个需要综合多条信息，1个问先后顺序，1个问从没提过的事（答案应说明没提到过）。" if zh_of(j) else
               "From these time-ordered user facts (UPDATE = later change), write 6 memory-test questions with gold answers as JSON list [{\"q\":..,\"a\":..}]: 2 about specific facts, 1 about the LATEST value after a change, 1 combining several facts, 1 about order in time, 1 about something never mentioned (answer must say it was never mentioned).")
              + '\n' + '\n'.join(f"[session {k + 1}] {t}" for k, t in sorted(plans[ci])) ) for ci, j in enumerate(CM)], sp(0.5, 900))
LM = []
for ci, (j, t) in enumerate(zip(CM, FQ)):
    qs = jparse(t); ss = sorted(conv.get(ci, []))
    if not isinstance(qs, list) or len(ss) < max(20, int(0.7 * nsess[ci])): continue
    zh = zh_of(j); msgs = []
    for s, turns in ss:
        tag = (f"[第{s + 1}次对话 · {s * 3 + 1}天后]" if zh else f"[Session {s + 1} · day {s * 3 + 1}]")
        first = True
        for who, txt in turns:
            role = 'user' if who in ('用户', 'User') else 'assistant'
            if role == 'user' and first: txt = tag + ' ' + txt; first = False
            if msgs and msgs[-1]['role'] == role: msgs[-1]['content'] += '\n' + txt
            else: msgs.append({'role': role, 'content': txt})
    if msgs and msgs[0]['role'] != 'user': msgs = msgs[1:]
    if msgs and msgs[-1]['role'] == 'user': msgs = msgs[:-1]
    for x in [x for x in qs if isinstance(x, dict) and x.get('q') and x.get('a')][:R.randint(2, 4)]:
        msgs += [{'role': 'user', 'content': x['q']}, {'role': 'assistant', 'content': x['a']}]
    LM.append(msgs)
out += [dict(src='r19_convmem', messages=m) for m in LM]; st['convmem'] = len(LM); print('C', len(LM), flush=True)
for r in out:
    for m in r['messages']:
        if m['role'] == 'assistant': m['content'] = clean(m['content'])
R.shuffle(out)
with open(OUT, 'w') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('R19_DATA', json.dumps(st), len(out), flush=True)
