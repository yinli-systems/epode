"""R14 teacher data (strictly judged): multilingual chat (14 languages), knowledge distillation over MMLU + Chinese subjects,
and natural-stopping examples (length matched to need, no sign-offs, short replies to thanks/acknowledgements).
All assistant texts pass stopclean.clean(). usage: r14_data.py OUT.jsonl"""
import json, os, random, re, sys
sys.path.insert(0, '/opt/saga_loop/code')
from stopclean import clean
from vllm import LLM, SamplingParams
OUT = sys.argv[1]; R = random.Random(14)
PLAIN = open('/opt/saga_loop/code/r13_data.py').read().split('PLAIN = open')[0] if False else open('/opt/saga_loop/code/r12_data.py').read().split('PLAIN = """')[1].split('"""')[0]
PLAIN += """
- Length: match the need. Simple question -> 1-3 sentences. Explanations -> as long as needed, then stop. End right after the last useful sentence: no summary of what you just said, no "let me know if...", no "hope this helps", no follow-up offer unless genuinely necessary.
- Reply entirely in the user's language, natural and idiomatic for native speakers."""
JUDGE = """Rate the ASSISTANT reply from 1 to 10, strictly. Hard caps: wrong or mixed language -> max 2; factual error -> max 4; unnatural or
machine-translated phrasing -> max 5; ends with a boilerplate sign-off or needless follow-up offer -> max 5; length clearly wrong for the
question (rambling or too terse) -> max 5; generic platitudes -> max 6.
{extra}

{conv}

One sentence of justification, then 'Rating: X'."""
llm = LLM(os.environ['TEACHER'], max_model_len=16384, gpu_memory_utilization=float(os.environ.get('UTIL', '0.42')), seed=14, attention_backend='TRITON_ATTN')
sp = lambda t=0.8, mx=1000, n=1: SamplingParams(n=n, temperature=t, top_p=0.95, max_tokens=mx)
ask = lambda P, s: [o.outputs for o in llm.chat(P, s, use_tqdm=False)]
def judged(convs, extra, thr=8):
    show = lambda c: '\n\n'.join(('USER: ' if m['role'] == 'user' else 'ASSISTANT: ') + m['content'] for m in c)
    o = ask([[{'role': 'user', 'content': JUDGE.format(extra=extra, conv=show(c)[-16000:])}] for c in convs], SamplingParams(temperature=0, max_tokens=120))
    return [c for c, x in zip(convs, o) if (lambda m: m and int(m[-1]) >= thr)(re.findall(r'Rating:\s*(\d+)', x[0].text))]
def answer(seeds, system=PLAIN, t=0.7, mx=1200):
    o = ask([[{'role': 'system', 'content': system}, {'role': 'user', 'content': s}] for s in seeds], sp(t, mx))
    return [[{'role': 'user', 'content': s}, {'role': 'assistant', 'content': clean(x[0].text.strip())}] for s, x in zip(seeds, o) if x[0].finish_reason == 'stop']
out, st = [], {}
# multilingual chat
LANGS = ['Japanese', 'Korean', 'Spanish', 'French', 'German', 'Russian', 'Portuguese', 'Arabic', 'Vietnamese', 'Indonesian', 'Italian', 'Turkish', 'Thai', 'Hindi']
KINDS = ['an everyday practical question', 'a request for advice about a personal situation', 'a request to explain a concept simply', 'a short creative writing request', 'a question about history or science', 'a request to compare two options', 'a quick factual question', 'a request to rewrite or improve a short text they include']
P = [[{'role': 'user', 'content': f"Write ONE realistic message that a native {L} speaker sends to an AI assistant: {R.choice(KINDS)}. Write it in natural {L}. Output only the message."}] for L in LANGS for _ in range(420)]
seeds = [x[0].text.strip().strip('"') for x in ask(P, sp(1.0, 200))]
ML = judged(answer(seeds), "Context: multilingual chat; the reply must be in the same language as the user, natural for native speakers.")
out += [dict(src='r14_multilingual', messages=c) for c in ML]; st['multilingual'] = len(ML)
# knowledge distillation
SUBJ = ['abstract algebra', 'anatomy', 'astronomy', 'business ethics', 'clinical knowledge', 'college biology', 'college chemistry', 'college computer science', 'college mathematics', 'college medicine', 'college physics', 'computer security', 'conceptual physics', 'econometrics', 'electrical engineering', 'elementary mathematics', 'formal logic', 'global facts', 'high school biology', 'high school chemistry', 'high school computer science', 'high school European history', 'high school geography', 'high school government and politics', 'high school macroeconomics', 'high school mathematics', 'high school microeconomics', 'high school physics', 'high school psychology', 'high school statistics', 'high school US history', 'high school world history', 'human aging', 'human sexuality', 'international law', 'jurisprudence', 'logical fallacies', 'machine learning', 'management', 'marketing', 'medical genetics', 'miscellaneous general knowledge', 'moral disputes', 'nutrition', 'philosophy', 'prehistory', 'professional accounting', 'professional law', 'professional medicine', 'professional psychology', 'public relations', 'security studies', 'sociology', 'US foreign policy', 'virology', 'world religions',
        '中国古代史', '中国近现代史', '中国地理', '中医基础理论', '中国法律常识', '会计基础', '马克思主义基本原理', '中国文学', '古诗词鉴赏', '高中物理', '高中化学', '高中生物', '计算机网络', '数据结构', '宏观经济学', '心理学基础']
QP = [[{'role': 'user', 'content': f"Write ONE challenging but clear exam-style question (no answer options) testing real understanding of {s}. {'用中文出题。' if any('一' <= c <= '鿿' for c in s) else 'In English.'} Vary the subtopic. Output only the question."}] for s in SUBJ for _ in range(45)]
qs = [x[0].text.strip() for x in ask(QP, sp(1.0, 200))]
KD = judged(answer(qs, PLAIN + "\n- For knowledge questions: give the correct answer first, then a concise explanation of why; be precise.", t=0.4),
            "Context: knowledge/exam question. Verify correctness carefully; any factual or reasoning error -> max 3.", thr=9)
out += [dict(src='r14_knowledge', messages=c) for c in KD]; st['knowledge'] = len(KD)
# natural stopping
SP = []
for _ in range(1500): SP.append(R.choice(["Write ONE very short, simple question someone asks an AI (yes/no, a quick fact, a quick tip). Output only the question.", "用中文写一个用户问AI的简单小问题（是否题、一个小常识、一个小技巧）。只输出问题。"]))
seeds = [x[0].text.strip().strip('"') for x in ask([[{'role': 'user', 'content': p}] for p in SP], sp(1.0, 100))]
NS = judged(answer(seeds, t=0.6, mx=400), "Context: a SIMPLE question: the ideal reply is short (1-3 sentences) and stops naturally. Long or padded replies -> max 4.")
thanks = []
for c in NS[:900]:
    tk = R.choice(['Thanks!', 'Got it, thanks.', 'ok', '谢谢！', '好的，明白了', '懂了'])
    thanks.append(c + [{'role': 'user', 'content': tk}])
o = ask([[{'role': 'system', 'content': PLAIN + "\n- When the user just says thanks/ok, reply very briefly (a few words) and do not add new content."}] + c for c in thanks], sp(0.6, 60))
TH = [c + [{'role': 'assistant', 'content': clean(x[0].text.strip())}] for c, x in zip(thanks, o) if x[0].finish_reason == 'stop' and len(x[0].text) < 120]
out += [dict(src='r14_short', messages=c) for c in NS] + [dict(src='r14_thanks', messages=c) for c in TH]; st['short'] = len(NS); st['thanks'] = len(TH)

# humor / voice (redo: concrete topics, 3 samples, judged for real humor + exact voice)
FORMS_EN = ['a humorous best-man toast opening (spoken by the groom\'s best friend) about the groom who {t}', 'a 60-second stand-up bit about {t}', 'a gentle roast of a friend who {t}',
            'a product description, written as a grumpy pirate, for {t}', 'a bedtime story told by a sarcastic cat about {t}', 'a formal complaint letter from a dramatic houseplant about {t}',
            'a breakup text from a coffee machine to its owner who {t}', 'a sports-commentator-style narration of {t}', 'a Shakespearean monologue about {t}', 'a LinkedIn post written by a dog about {t}']
FORMS_ZH = ['一段幽默的伴郎致辞开场白（伴郎以新郎好朋友的身份说话），调侃新郎{t}', '一段一分钟的脱口秀，主题是{t}', '用东北话吐槽{t}', '以一只傲娇的猫的口吻写一段话，关于{t}',
            '用相声捧哏逗哏的形式聊{t}', '给好朋友写一段搞笑生日祝福，调侃他{t}', '用武侠小说的口吻描写{t}', '以老板画饼的口吻写一段关于{t}的讲话', '用古诗的形式调侃{t}', '以导航语音的口吻吐槽{t}']
TOP_EN = ['is always late', 'cannot cook rice', 'bought a treadmill he uses as a coat rack', 'Monday mornings', 'group chats that never end', 'assembling IKEA furniture', 'a cat that knocks everything off tables', 'airport security lines', 'working from home in pajamas', 'a smart fridge that judges your snacks', 'losing the TV remote', 'gym memberships in January']
TOP_ZH = ['总是迟到', '做饭永远糊锅', '买了跑步机当衣架', '周一早高峰的地铁', '永远在开的工作群', '东北的冬天', '双十一凑满减', '早上起不来床', '减肥第一天就点了奶茶', '相亲被问工资', '过年回家被催婚', '打游戏输了怪队友']
HP = []
for _ in range(1800):
    if R.random() < 0.5: HP.append('Write ' + R.choice(FORMS_EN).format(t=R.choice(TOP_EN)) + '.')
    else: HP.append('写' + R.choice(FORMS_ZH).format(t=R.choice(TOP_ZH)) + '。')
SYSH = PLAIN.replace('Use plain, concrete words. At most one simple image or metaphor, and only if it makes things clearer.', 'For creative requests: follow the requested voice, role and perspective exactly, and be genuinely funny: concrete jokes, surprising specifics, callbacks, comic timing; no generic praise.')
oh = ask([[{'role': 'system', 'content': SYSH}, {'role': 'user', 'content': h}] for h in HP], sp(0.95, 900, n=3))
cand = [[{'role': 'user', 'content': h}, {'role': 'assistant', 'content': clean(x.text.strip())}] for h, o in zip(HP, oh) for x in o if x.finish_reason == 'stop']
HU = judged(cand, "Context: humorous / voice writing. Must be in exactly the requested voice and perspective (a best man speaks as the groom's friend, not as the couple) -> else max 3; must contain real, specific jokes -> generic or unfunny max 4.", thr=7)
seen = set(); HU2 = []
for c in HU:
    if c[0]['content'] not in seen: seen.add(c[0]['content']); HU2.append(c)
out += [dict(src='r14_humor', messages=c) for c in HU2]; st['humor'] = len(HU2)

# multi-turn EDIT of the previous answer (the model must actually apply the change); JSON edits verified programmatically
TASKS = [("Rate these three short reviews from 1 to 5 and return ONLY a JSON array of objects with keys \"review\" and \"score\":\n1. {a}\n2. {b}\n3. {c}", "Update your previous reply: add a key \"sentiment\" (positive/neutral/negative) to every object. Return only valid JSON.", 'json', 'sentiment'),
         ("Extract the people and their cities from this text and return ONLY valid JSON (a list of objects with keys \"name\" and \"city\"): {t}", "Now add a key \"country\" to each object. Only valid JSON, no comments.", 'json', 'country'),
         ("Write a short paragraph (about 120 words) explaining {topic}.", "Make it much shorter: at most 40 words.", 'short', None),
         ("List 5 tips for {topic2}.", "Turn that into a markdown table with columns Tip and Why.", 'table', None),
         ("用中文写一段大约150字的介绍：{zt}", "改短一点，控制在50字以内。", 'short', None),
         ("用中文给出{zt2}的5条建议。", "把刚才的内容改成一个表格，两列：建议、原因。", 'table', None),
         ("Write a friendly email inviting the team to a {ev}.", "Rewrite it in a formal tone and add the date Friday 3 pm.", 'rewrite', 'Friday'),
         ("用中文写一条通知，告诉大家{zev}。", "改成更正式的语气，并加上时间：周五下午三点。", 'rewrite', '周五')]
REV = ['Loved every minute, the acting was superb.', 'It was fine, nothing special.', 'Boring and far too long.', 'A masterpiece of tension and heart.', 'The plot made no sense at all.', 'Pretty good for a weekend watch.']
TXT = ['Maria moved from Lisbon to Berlin last year, while her brother Tomas stayed in Porto.', 'Kenji works in Osaka; his friend Aiko lives in Sapporo and visits Tokyo often.', 'Lena from Vienna met Omar from Cairo at a conference in Madrid.']
TOP = ['how vaccines work', 'why the sky is blue', 'how compound interest works', 'what a neural network is', 'how tides form']
TOP2 = ['sleeping better', 'learning a new language', 'saving money', 'running a good meeting', 'writing clean code']
ZT = ['西湖', '光合作用', '量子计算的基本概念', '中国的春节习俗', '如何养一盆绿萝']; ZT2 = ['提高专注力', '准备面试', '和室友相处', '戒掉熬夜']
EV = ['team lunch on Friday', 'project kickoff meeting', 'farewell party for Sam']; ZEV = ['本周五公司停电检修', '下周一开始实行弹性工作制', '年会报名开始了']
EP = []
for _ in range(2400):
    t1, t2, kind, key = R.choice(TASKS)
    a, b, c = R.sample(REV, 3)
    u1 = t1.format(a=a, b=b, c=c, t=R.choice(TXT), topic=R.choice(TOP), topic2=R.choice(TOP2), zt=R.choice(ZT), zt2=R.choice(ZT2), ev=R.choice(EV), zev=R.choice(ZEV))
    EP.append((u1, t2, kind, key))
SYSX = PLAIN + "\n- When asked for JSON, output only valid JSON (no comments, no code fences, no extra text). When asked to modify your previous answer, apply exactly the requested change to that answer and keep everything else consistent."
o1 = ask([[{'role': 'system', 'content': SYSX}, {'role': 'user', 'content': u1}] for u1, _, _, _ in EP], sp(0.5, 700))
conv = [[{'role': 'user', 'content': u1}, {'role': 'assistant', 'content': clean(x[0].text.strip())}, {'role': 'user', 'content': t2}] for (u1, t2, _, _), x in zip(EP, o1)]
o2 = ask([[{'role': 'system', 'content': SYSX}] + c for c in conv], sp(0.5, 700))
ED = []
for (u1, t2, kind, key), c, x in zip(EP, conv, o2):
    a2 = clean(x[0].text.strip()); c = c + [{'role': 'assistant', 'content': a2}]
    if kind == 'json':
        try:
            j1 = json.loads(c[1]['content']); j2 = json.loads(a2)
            if not (isinstance(j2, list) and j2 and all(isinstance(e, dict) and key in e for e in j2) and len(j2) == len(j1)): continue
        except Exception: continue
    elif kind == 'short':
        n = len(a2.split()) if a2.isascii() else len(a2)
        if n > (40 if a2.isascii() else 60) or n >= (len(c[1]['content'].split()) if a2.isascii() else len(c[1]['content'])): continue
    elif kind == 'table':
        if a2.count('|') < 8: continue
    elif kind == 'rewrite':
        if key not in a2: continue
    ED.append(c)
ED = judged(ED, "Context: the user asked to MODIFY the previous answer. The second reply must apply exactly the requested change (else max 2) and stay correct and natural.", thr=8)
out += [dict(src='r14_edit', messages=c) for c in ED]; st['edit'] = len(ED)
R.shuffle(out)
with open(OUT, 'w') as f:
    for i, x in enumerate(out): f.write(json.dumps(dict(id=f'r14-{i}', **x), ensure_ascii=False) + '\n')
print('R14_DATA', json.dumps(st), 'total', len(out), flush=True)
