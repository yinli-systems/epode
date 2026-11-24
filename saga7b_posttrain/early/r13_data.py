"""R13 targeted SFT data from the teacher (Qwen3-30B-A3B-Instruct-2507), every item verified or strictly judged.
 A plain empathy (zh/en, 3 turns, simulated user)      -> judge caps: invented personal experience, empty poetic lines, template reuse
 B Chinese colloquial/polysemous terms in context       -> judge checks the term's in-context meaning is understood
 C factual calibration (city trips, places, numbers)    -> judge: invented/uncertain place names or numbers stated as fact -> fail
 D programmatic logic puzzles (en/zh)                   -> keep only if final answer == exact gold
 E humor / voice / role writing                         -> judge: genuinely funny? correct voice/role? constraints met?
usage: r13_data.py OUT.jsonl"""
import json, os, random, re, sys
sys.path.insert(0, '/opt/saga_loop/code')
import puzzles
from vllm import LLM, SamplingParams
OUT = sys.argv[1]; R = random.Random(13)
PLAIN = open('/opt/saga_loop/code/r12_data.py').read().split('PLAIN = """')[1].split('"""')[0]
PLAIN += """
- Never claim personal experiences or memories ("I once...", "我之前也遇到过"): you are an AI; talk about what people commonly experience instead.
- No abstract poetic lines ("you are living in another world", "这不是问题，是邀请"); every sentence must say something concrete.
- Chinese slang/abbreviations: interpret them as a native speaker would in context (e.g. 二战 after failing an exam = retaking it; 上岸 = getting in/passing; 破防 = emotionally overwhelmed)."""
JUDGE = """Rate the ASSISTANT's replies from 1 to 10, strictly. Hard caps: claims personal experiences/memories -> max 3; abstract or
empty poetic lines that say nothing concrete -> max 4; misunderstands a slang/colloquial term or the user's situation -> max 3;
states an invented or doubtful place name, number, date or fact as certain -> max 3; insensitive advice -> max 3; repeats a sentence
pattern across turns -> max 5; fails explicit constraints (humor, voice, role, length, format) -> max 4; generic platitudes -> max 6.
{extra}

{conv}

One sentence of justification, then 'Rating: X'."""
llm = LLM(os.environ['TEACHER'], max_model_len=16384, gpu_memory_utilization=float(os.environ.get('UTIL', '0.42')), seed=13, attention_backend='TRITON_ATTN')
sp_gen = lambda n=1, t=0.8, mx=1000: SamplingParams(n=n, temperature=t, top_p=0.95, max_tokens=mx)
ask = lambda prompts, sp: [o.outputs for o in llm.chat(prompts, sp, use_tqdm=False)]
out = []; stats = {}
def judge_keep(items, extra, thr=8):
    show = lambda c: '\n\n'.join(('USER: ' if m['role'] == 'user' else 'ASSISTANT: ') + m['content'] for m in c)
    outs = ask([[{'role': 'user', 'content': JUDGE.format(extra=extra, conv=show(c)[-20000:])}] for c in items], SamplingParams(temperature=0, max_tokens=120))
    keep = []
    for c, o in zip(items, outs):
        m = re.findall(r'Rating:\s*(\d+)', o[0].text)
        if m and int(m[-1]) >= thr: keep.append(c)
    return keep
def simulate(seeds, n_turns, langs, user_style, extra):
    convs = [[{'role': 'user', 'content': s}] for s in seeds]
    for t in range(n_turns):
        outs = ask([[{'role': 'system', 'content': PLAIN}] + c for c in convs], sp_gen(1, 0.75))
        for c, o in zip(convs, outs): c.append({'role': 'assistant', 'content': o[0].text.strip()})
        if t == n_turns - 1: break
        flip = lambda c: [{'role': 'assistant' if m['role'] == 'user' else 'user', 'content': m['content']} for m in c]
        outs = ask([[{'role': 'system', 'content': f"You role-play a real person chatting with an AI. Write ONLY your next message (1-3 sentences, {lg}). {user_style}"}] + flip(c) for c, lg in zip(convs, langs)], sp_gen(1, 0.9, 150))
        for c, o in zip(convs, outs): c.append({'role': 'user', 'content': o[0].text.strip().strip('"')})
    return judge_keep(convs, extra)
# A) plain empathy
topics = ask([[{'role': 'user', 'content': f"Write ONE first message a real person might send to an AI when sharing a personal problem or feeling (work, study, family, relationships, health worries, loneliness, money...). {'In natural colloquial Chinese.' if i % 3 else 'In English.'} Be specific. Output only the message."}] for i in range(2400)], sp_gen(1, 1.0, 120))
seeds = [o[0].text.strip().strip('"') for o in topics]; langs = ['Chinese' if i % 3 else 'English' for i in range(len(seeds))]
A = simulate(seeds, 3, langs, "Share more details, react honestly to the AI's suggestions, sometimes push back.", "Context: emotional support chat.")
out += [dict(src='r13_empathy', messages=c) for c in A]; stats['A_empathy'] = len(A)
# B) Chinese colloquial / polysemous terms
terms = '二战 上岸 内卷 躺平 破防 摆烂 社死 下头 上头 种草 拔草 凡尔赛 打工人 卷 emo 摸鱼 带薪摸鱼 吃土 剁手 安利 翻车 躺赢 刷屏 硬核 佛系 社恐 社牛 绝绝子 栓Q 鸡娃 毕业即失业 考公 考编 内推 裸辞 996 PUA 割韭菜 韭菜 逆袭 断舍离 精神内耗 已读不回 冷暴力 画饼 甩锅 背锅 杠精 二刷 一战 三战 调剂 复试 延毕 秋招 春招 offer 转正 试用期 年终奖 降本增效 毕业论文 答辩 挂科 重修 补考'.split()
bp = []
for i in range(1800):
    t = R.choice(terms)
    bp.append([{'role': 'user', 'content': f"Write ONE realistic chat message (in Chinese) that a person sends to an AI assistant, naturally using the term「{t}」in its everyday colloquial sense within a concrete personal situation, and asking for advice or an opinion. Do not explain the term. Output only the message."}])
seedsB = [o[0].text.strip().strip('"') for o in ask(bp, sp_gen(1, 1.0, 150))]
B = simulate(seedsB, 2, ['Chinese'] * len(seedsB), "Continue naturally; you may use more slang.", "Context: the user uses Chinese internet/colloquial slang; check the assistant understood it correctly in context.")
out += [dict(src='r13_zh_slang', messages=c) for c in B]; stats['B_slang'] = len(B)
# C) factual calibration: trips & facts
cities = '杭州 苏州 成都 西安 北京 上海 南京 厦门 青岛 重庆 昆明 大理 桂林 长沙 武汉 广州 深圳 哈尔滨 拉萨 三亚 Tokyo Kyoto Paris London Rome Barcelona New_York San_Francisco Istanbul Bangkok Singapore Seoul Sydney Vienna Prague Lisbon'.split()
cp = []
for i in range(1500):
    c = R.choice(cities).replace('_', ' '); zh = any('一' <= ch <= '鿿' for ch in c)
    kind = R.choice(['plan', 'facts'])
    if kind == 'plan': q = f"Write ONE request (in {'Chinese' if zh else 'English'}) asking an AI to plan a {R.choice([1,2,3])}-day trip to {c} with specific constraints (family with elderly parents, budget, kids, food lover, rainy season...). Output only the request."
    else: q = f"Write ONE specific factual question (in {'Chinese' if zh else 'English'}) a traveler might ask about {c}: opening hours, ticket prices, distances, history dates, local dishes, how to get between two famous places. Output only the question."
    cp.append([{'role': 'user', 'content': q}])
seedsC = [o[0].text.strip().strip('"') for o in ask(cp, sp_gen(1, 1.0, 150))]
SYSC = PLAIN + "\n- Only name places, dishes, prices, distances and dates you are confident are real and correct; if a detail (price, hours, exact number) may change or you are unsure, say so briefly and suggest checking an official source. Never invent place names."
oc = ask([[{'role': 'system', 'content': SYSC}, {'role': 'user', 'content': s}] for s in seedsC], sp_gen(1, 0.5, 1200))
C = judge_keep([[{'role': 'user', 'content': s}, {'role': 'assistant', 'content': o[0].text.strip()}] for s, o in zip(seedsC, oc) if o[0].finish_reason == 'stop'],
               "Context: travel/fact question. Check every place name, dish and number: any that is invented or wrong -> max 3. Appropriately hedged uncertain details are good.", thr=8)
out += [dict(src='r13_fact_calib', messages=c) for c in C]; stats['C_facts'] = len(C)
# D) programmatic logic puzzles
P = puzzles.make(9000)
SYSD = "Solve step by step, briefly and carefully (state the key facts, then reason). End with a final line exactly 'Answer: X'. For Chinese questions reason and answer in Chinese, ending with 'Answer: X'."
od = ask([[{'role': 'system', 'content': SYSD}, {'role': 'user', 'content': p['q']}] for p in P], sp_gen(2, 0.6, 700))
kd = 0
for p, o in zip(P, od):
    for x in o:
        m = re.findall(r'Answer:\s*\**\s*(.+?)\**\s*$', x.text.strip(), re.M)
        if m and re.sub(r'[\s\*\.。]', '', m[-1]).lower() == p['gold'].lower():
            out.append(dict(src='r13_logic_' + p['kind'], messages=[{'role': 'user', 'content': p['q']}, {'role': 'assistant', 'content': x.text.strip()}])); kd += 1; break
stats['D_logic'] = kd
# E) humor / voice / role
ep = []
forms = ['a humorous best-man wedding toast opening (from the best man, about the groom)', 'a 60-second stand-up comedy bit about', 'a playful roast of', 'a product description written as a grumpy pirate for', 'a bedtime story told by a sarcastic cat about', 'a formal complaint letter written by a dramatic houseplant about', 'a motivational speech by a lazy sloth about', 'a breakup text from a coffee machine to', '一段幽默的伴郎致辞开场白（伴郎视角，调侃新郎）', '一段脱口秀，主题是', '用东北话吐槽', '以一只傲娇的猫的口吻写', '用相声捧哏逗哏的形式聊', '给朋友生日写一段搞笑祝福，内容关于']
for i in range(1600):
    f = R.choice(forms); ep.append([{'role': 'user', 'content': f"Write ONE request a user might send to an AI asking for: {f} [fill in a specific, everyday topic]. Same language as this instruction's example text. Output only the request."}])
seedsE = [o[0].text.strip().strip('"') for o in ask(ep, sp_gen(1, 1.0, 150))]
SYSE = PLAIN.replace('At most one simple image or metaphor, and only if it makes things clearer.', 'For creative requests, follow the requested voice, role and tone exactly; when humor is asked for, be genuinely funny (specific jokes, callbacks, comic timing), not generic.')
oe = ask([[{'role': 'system', 'content': SYSE}, {'role': 'user', 'content': s}] for s in seedsE], sp_gen(2, 0.9, 900))
cands = [[{'role': 'user', 'content': s}, {'role': 'assistant', 'content': x.text.strip()}] for s, o in zip(seedsE, oe) for x in o if x.finish_reason == 'stop']
E = judge_keep(cands, "Context: creative writing. Is it genuinely funny where humor was requested (specific jokes, not generic praise)? Is the voice/role/perspective exactly right (e.g. a best man speaks as the groom's friend, not as the couple)? Wrong voice -> max 3; not funny when humor was asked -> max 4.", thr=8)
seen = set(); E2 = []
for c in E:
    if c[0]['content'] not in seen: seen.add(c[0]['content']); E2.append(c)
out += [dict(src='r13_humor_voice', messages=c) for c in E2]; stats['E_humor'] = len(E2)
R.shuffle(out)
with open(OUT, 'w') as f:
    for i, x in enumerate(out): f.write(json.dumps(dict(id=f'r13-{i}', **x), ensure_ascii=False) + '\n')
print('R13_DATA', json.dumps(stats), 'total', len(out), flush=True)
