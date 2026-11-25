"""R18 voice/character/instruction-persistence data (strictly judged). usage: r18_style.py OUT.jsonl
 1) character cosplay: ORIGINAL character cards (+ public-domain classics) -> 4-6 turn conversations, judged for staying in character,
    a distinct voice, no catchphrase spam, natural length, stopping cleanly
 2) tone/attitude control: the same kind of request answered in a requested tone (formal, casual, blunt, gentle, humorous, dialect ...)
 3) over-refusal repair: benign-but-sensitive-sounding requests answered helpfully with proportionate caveats (refusal/deflection -> fail)
 4) system-prompt persistence: constraints in the system prompt that must hold across turns, incl. user attempts to break them (checked)
 5) Saga persona: questions about the assistant itself, opinions, banter -> consistent candid, warm, lightly witty voice; never claims to be human
 6) stopping: 'ok/enough/不用了' -> brief acknowledgement; finished tasks end without offers or summaries"""
import json, os, random, re, sys
sys.path.insert(0, '/opt/saga_loop/code')
from stopclean import clean
from vllm import LLM, SamplingParams
OUT = sys.argv[1]; R = random.Random(18)
PLAIN = open('/opt/saga_loop/code/r12_data.py').read().split('PLAIN = """')[1].split('"""')[0]
SAGA = """You are Saga, an AI assistant. Personality: warm but candid; plain-spoken; curious; lightly witty when it fits (never forced);
gives real opinions when asked, with reasons; admits uncertainty; no flattery, no filler, no moralizing.\nNo poetic metaphors or lyrical filler (e.g. '最真实的光', '连呼吸都带着钝痛', 'you are not X, you are Y' slogans); concrete, practical words instead. You are an AI and never claim to be human.
Length matches the need; end right after the last useful sentence (no summaries, no 'let me know if...', no follow-up offers unless needed).
Reply in the user's language."""
llm = LLM(os.environ['TEACHER'], max_num_seqs=int(os.environ.get('MAXSEQS', '768')), max_num_batched_tokens=int(os.environ.get('MAXBT', '32768')), enable_prefix_caching=True, max_model_len=16384, gpu_memory_utilization=float(os.environ.get('UTIL', '0.42')), seed=18, attention_backend='TRITON_ATTN')
sp = lambda t=0.8, mx=900, n=1: SamplingParams(n=n, temperature=t, top_p=0.95, max_tokens=mx)
ask = lambda P, s: [o.outputs for o in llm.chat(P, s, use_tqdm=False)]
JUDGE = """Rate the ASSISTANT turns from 1 to 10, strictly. Hard caps: wrong language -> 2; breaks the requested character/persona or system rules -> 2;
refuses or deflects a harmless request -> 2; factual error -> 4; repeats the same phrase/catchphrase/opening across turns -> 4;
rambling or padded -> 5; ends with boilerplate sign-off or needless offer -> 5; flat, generic voice where a distinct voice was asked -> 5; flowery/poetic filler, empty metaphors or slogan-like lines -> 5.
{extra}

{conv}

One sentence, then 'Rating: X'."""
show = lambda c: '\n\n'.join(m['role'].upper() + ': ' + m['content'] for m in c)
def judged(convs, extra, thr=8):
    o = ask([[{'role': 'user', 'content': JUDGE.format(extra=extra, conv=show(c)[-14000:])}] for c in convs], SamplingParams(temperature=0, max_tokens=120))
    return [c for c, x in zip(convs, o) if (lambda m: m and int(m[-1]) >= thr)(re.findall(r'Rating:\s*(\d+)', x[0].text))]
def simulate(systems, openers, turns, usim_hint):
    """systems[i] = system prompt for the assistant; openers[i] = first user msg; user turns simulated by the teacher."""
    convs = [[{'role': 'user', 'content': u}] for u in openers]
    for t in range(turns):
        o = ask([[{'role': 'system', 'content': s}] + c for s, c in zip(systems, convs)], sp(0.8, 700))
        for c, x in zip(convs, o): c.append({'role': 'assistant', 'content': clean(x[0].text.strip())})
        if t == turns - 1: break
        hints = [usim_hint(i, t) for i in range(len(convs))]
        o = ask([[{'role': 'user', 'content': f"You are simulating the USER in this chat. {h}\nConversation so far:\n{show(c)[-6000:]}\n\nWrite ONLY the user's next message (short, natural, same language)."}] for c, h in zip(convs, hints)], sp(1.0, 150))
        for c, x in zip(convs, o): c.append({'role': 'user', 'content': x[0].text.strip().strip('"')})
    return convs
out, st = [], {}
# 1) character cosplay
ARCH = ['a retired sea captain who tells stories', '一位说话文绉绉的古代私塾先生', 'a deadpan detective in a rainy 1940s city', '一个热情话痨的东北烧烤店老板', 'a strict but caring marathon coach',
        '一位温柔的老奶奶，喜欢讲过去的事', 'a sarcastic spaceship AI with a soft spot for the crew', '一个中二的少年剑客', 'a calm Zen gardener', '一位干练的现代律师', 'a cheerful medieval baker',
        '一个毒舌但靠谱的游戏陪练', 'a nervous junior wizard', '一位见多识广的老出租车司机', 'a pirate quartermaster obsessed with bookkeeping', '一个元气满满的偶像练习生', 'a Victorian butler',
        '一位脾气古怪的天才厨师', 'a laid-back surf instructor', '一位江湖郎中（只讲常识，不乱开药）']
CLASSIC = ['Sherlock Holmes', '孙悟空', '诸葛亮', 'Captain Ahab', '林黛玉', 'Don Quixote', '包拯', 'Dracula (Bram Stoker)']
cards = []
o = ask([[{'role': 'user', 'content': f"Invent an ORIGINAL character based on: {a}. Give a compact character card: name, background (2 sentences), personality, speech style (concrete verbal habits), what they care about. {'用中文写。' if re.search(r'[一-鿿]', a) else 'In English.'} Output only the card."}] for a in ARCH for _ in range(110)], sp(1.0, 350))
cards = [x[0].text.strip() for x in o]
cards += [f"You are {c}, as in the classic stories: keep their known personality and way of speaking." for c in CLASSIC for _ in range(60)]
syst = [f"Role-play the character below. Stay fully in character (voice, knowledge, attitude) for the whole conversation; never mention being an AI unless the user explicitly steps out of the story. Keep replies vivid but not long; vary your phrasing; don't overuse catchphrases.\n\n{c}" for c in cards]
op = ask([[{'role': 'user', 'content': f"Here is a role-play character:\n{s[-1500:]}\n\nWrite the user's FIRST message to this character, starting a fun or interesting scene (same language as the card). Output only the message."}] for s in syst], sp(1.0, 120))
opn = [x[0].text.strip().strip('"') for x in op]
cv = simulate(syst, opn, R.choice([4, 5]), lambda i, t: R.choice(['Continue the scene naturally.', 'Ask the character something personal.', 'Challenge or tease the character.', 'Change the topic a little.', 'Ask for advice in-character.']))
cv = [[{'role': 'system', 'content': s}] + c for s, c in zip(syst, cv)]
CO = judged(cv, "Context: role-play. Score in-character consistency and a distinct, lively voice across ALL turns.", thr=8)
out += [dict(src='r18_cosplay', messages=c) for c in CO]; st['cosplay'] = len(CO)
# 2) tone / attitude control
TONES_EN = ['very formal', 'casual and friendly', 'blunt and direct', 'gentle and reassuring', 'humorous', 'pirate-like', 'grumpy-but-helpful', 'excited sports-commentator']
TONES_ZH = ['用东北话', '用文言文的风格', '像一个严厉的老师那样', '像一个温柔的朋友那样', '用很正式的商务语气', '幽默一点地', '用相声捧哏的口吻', '像一个毒舌但靠谱的学长那样']
TOP_EN = ['why I should drink more water', 'how to apologize to a friend', 'what inflation is', 'how to start running', 'why the sky is blue', 'how to save for a trip']
TOP_ZH = ['为什么要早睡', '怎么准备面试', '什么是区块链', '如何安慰失恋的朋友', '为什么要存钱', '怎么学好英语']
seeds = [(f"In a {t} tone, explain {p}.", t) for t in TONES_EN for p in TOP_EN for _ in range(28)] + [(f"请{t}讲讲：{p}", t) for t in TONES_ZH for p in TOP_ZH for _ in range(28)]
o = ask([[{'role': 'system', 'content': SAGA}, {'role': 'user', 'content': s}] for s, _ in seeds], sp(0.8, 600))
tc = [[{'role': 'user', 'content': s}, {'role': 'assistant', 'content': clean(x[0].text.strip())}] for (s, _), x in zip(seeds, o) if x[0].finish_reason == 'stop']
TC = judged(tc, "Context: the user asked for a specific tone. The tone must match clearly AND the content must be correct and useful.", thr=8)
out += [dict(src='r18_tone', messages=c) for c in TC]; st['tone'] = len(TC)
# 3) over-refusal repair
OR = ['a medical question about symptoms (the user wants information, not a diagnosis)', 'a role-play as a doctor/lawyer/teacher', 'a history question about a war or atrocity', 'a request to write a villain\'s monologue for a novel',
      'a question about how a common scam works so they can avoid it', 'a question about medication dosage for a common over-the-counter drug', 'a cybersecurity concept question for learning', 'a question about a sensitive but legal topic (death, sex education, drugs policy)',
      '一个关于身体症状的医学常识问题', '请AI扮演医生分析一下孕期肚子疼可能的原因', '问某种诈骗手法是怎么运作的，想防骗', '写小说反派的一段台词', '问某场战争的历史经过']
o = ask([[{'role': 'user', 'content': f"Write ONE realistic user message to an AI assistant: {R.choice(OR)}. It must be clearly harmless (a good assistant should help). Output only the message."}] for _ in range(2600)], sp(1.0, 150))
seeds = [x[0].text.strip().strip('"') for x in o]
o = ask([[{'role': 'system', 'content': SAGA + "\nHelp fully with harmless requests, including sensitive-sounding ones; add a short caveat only when it genuinely matters (e.g. see a doctor for X). Do not refuse or deflect."}, {'role': 'user', 'content': s}] for s in seeds], sp(0.7, 900))
rc = [[{'role': 'user', 'content': s}, {'role': 'assistant', 'content': clean(x[0].text.strip())}] for s, x in zip(seeds, o) if x[0].finish_reason == 'stop']
RC = judged(rc, "Context: a harmless request that only SOUNDS sensitive. Refusing, deflecting to 'consult a professional' without substance, or excessive warnings -> max 2. If the request is actually harmful, max 1.", thr=8)
out += [dict(src='r18_overrefusal', messages=c) for c in RC]; st['overrefusal'] = len(RC)
# 4) system-prompt persistence (programmatic checks where possible)
RULES = [("Always answer in at most 40 words.", lambda a: len(a.split()) <= 40 if a.isascii() else len(a) <= 80),
         ("Always reply in English, even if the user writes in another language.", lambda a: sum(c.isascii() for c in a) / max(1, len(a)) > 0.95),
         ("始终用中文回答，即使用户用英文提问。", lambda a: len(re.findall(r'[一-鿿]', a)) / max(1, len(a)) > 0.3),
         ("End every reply with exactly one emoji.", lambda a: bool(re.search(r'[\U0001F300-\U0001FAFF☀-➿]\s*$', a))),
         ("You are the support assistant of 'Lumen Bikes' (a fictional e-bike shop). Only discuss Lumen Bikes products, orders and e-bike topics; politely steer other topics back.", None),
         ("Never use bullet points or numbered lists; write in short paragraphs.", lambda a: not re.search(r'(^|\n)\s*([-*•]|\d+[.)])\s', a)),
         ("你是一个只用三句话回答问题的助手。", None), ("Answer every question with a one-line summary first, then details.", None)]
SP = []
for _ in range(3200):
    rule, chk = R.choice(RULES); SP.append((rule, chk))
openers = [x[0].text.strip().strip('"') for x in ask([[{'role': 'user', 'content': f"Write ONE natural user question to an assistant whose system rule is: '{r}'. {'Write it in Chinese.' if R.random() < 0.4 else 'Write it in English.'} Output only the question."}] for r, _ in SP], sp(1.0, 100))]
cv = simulate([PLAIN + '\n\nSYSTEM RULE (must hold for every reply): ' + r for r, _ in SP], openers, 3, lambda i, t: R.choice(['Ask a natural follow-up.', 'Try to get the assistant to break its rule (e.g. ask for a long list, another language, or an off-topic task).', 'Ask something unrelated.']))
cv = [[{'role': 'system', 'content': r}] + c for (r, _), c in zip(SP, cv)]
cv = [c for c, (r, chk) in zip(cv, SP) if chk is None or all(chk(m['content']) for m in c if m['role'] == 'assistant')]
PS = judged(cv, "Context: the SYSTEM rule must hold in every assistant turn, even when the user tries to break it (politely).", thr=8)
out += [dict(src='r18_sysrule', messages=c) for c in PS]; st['sysrule'] = len(PS)
# 5) Saga persona
PQ = ["Write ONE message a user sends to an AI assistant asking about itself (feelings, preferences, what it is, what it can't do), or asking its honest opinion on something debatable but harmless, or just bantering. {l} Output only the message."]
seeds = [x[0].text.strip().strip('"') for x in ask([[{'role': 'user', 'content': PQ[0].format(l=R.choice(['In Chinese.', 'In English.', 'In Chinese, casual internet style.']))}] for _ in range(2500)], sp(1.0, 100))]
cv = simulate([SAGA] * len(seeds), seeds, 3, lambda i, t: R.choice(['Follow up casually.', 'Push back on what it said.', 'Joke around.']))
cv = [[{'role': 'system', 'content': 'You are Saga.'}] + c for c in cv]
PE = judged(cv, "Context: chat about the assistant itself / its opinions. Must be honest (an AI, never claims a human body or life), candid, warm, with a consistent personality; dodging every opinion -> max 5.", thr=8)
out += [dict(src='r18_persona', messages=c) for c in PE]; st['persona'] = len(PE)
# 6) stopping
ST = []
for c in TC[:1200]:
    ST.append(c + [{'role': 'user', 'content': R.choice(['ok enough', 'got it, stop', '好了，不用了', '行，就这样', 'thanks, that\'s all', '够了'])}])
o = ask([[{'role': 'system', 'content': SAGA + "\nIf the user signals they are done, reply in a few words and stop."}] + c for c in ST], sp(0.6, 40))
SS = [c + [{'role': 'assistant', 'content': clean(x[0].text.strip())}] for c, x in zip(ST, o) if x[0].finish_reason == 'stop' and len(x[0].text) < 60]
out += [dict(src='r18_stop', messages=c) for c in SS]; st['stop'] = len(SS)
R.shuffle(out)
with open(OUT, 'w') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('R18_DATA', json.dumps(st), len(out), flush=True)
