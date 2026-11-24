"""R16 semantic-understanding + relational-reasoning SFT data (teacher-verified against gold). usage: r16_sem.py OUT.jsonl
 A) train splits of WiC/WSC/COPA/RTE/Winogrande/ANLI/RACE/FigQA/BoolQ + C3/CLUEWSC/OCNLI/CMNLI/AFQMC/LCQMC/ChID/CMRC: teacher reasons concisely,
    kept only if its final answer matches gold (verified by a separate grading call); mixed prompt styles (no fixed template).
 B) puzzles2/puzzles: half deterministic step-by-step solutions, half teacher-written reasoning verified against gold (seating/knights always teacher).
 C) generated ambiguity / pragmatics / slang / sarcasm / implicature items (zh+en), kept only if 3 blind teacher answers agree with the key;
    each yields an MC item with reasoning and a natural chat turn judged for correct interpretation.
 Eval items (semset.jsonl) are removed by exact question match."""
import json, os, random, re, sys, collections
sys.path.insert(0, '/opt/saga_loop/code')
from stopclean import clean
import semdata, puzzles, puzzles2
from vllm import LLM, SamplingParams
OUT = sys.argv[1]; R = random.Random(16)
PLAIN = open('/opt/saga_loop/code/r12_data.py').read().split('PLAIN = """')[1].split('"""')[0]
SYS = PLAIN + """
- For questions that need understanding or reasoning: read carefully, pin down what the key words, pronouns and relations mean in THIS context, reason step by step but concisely (no padding, no restating the question), then state the answer clearly. Never guess the format of the answer; follow what the user asked."""
EVALQ = set(json.loads(l)['q'] for l in open('/opt/saga_loop/eval/semset.jsonl'))
llm = LLM(os.environ['TEACHER'], max_model_len=12288, gpu_memory_utilization=float(os.environ.get('UTIL', '0.42')), seed=16, attention_backend='TRITON_ATTN')
sp = lambda t=0.6, mx=900, n=1: SamplingParams(n=n, temperature=t, top_p=0.95, max_tokens=mx)
ask = lambda P, s: [o.outputs for o in llm.chat(P, s, use_tqdm=False)]
STY_EN = ["", "", "\n\nExplain your reasoning briefly, then give the answer.", "\n\nEnd with 'So the answer is X.'", "\n\nJust the answer and a one-sentence reason.", "\n\nThink step by step."]
STY_ZH = ["", "", "\n\n简单说说理由，再给出答案。", "\n\n最后用“所以答案是X。”结尾。", "\n\n给出答案，并用一句话说明原因。", "\n\n请一步一步想。"]
def user_q(it):
    st = R.choice(STY_ZH if it['lang'] == 'zh' else STY_EN)
    hint = ''
    if it['kind'] == 'yn' and not st: hint = '' if R.random() < 0.5 else ('（是/否）' if it['lang'] == 'zh' else ' (yes/no)')
    return it['q'] + hint + st
GRADE = """Gold answer: {g}{opts}
Reply to grade:
<<<
{r}
>>>
Does the reply's final answer agree with the gold answer (same option / same yes-no / same meaning)? A reply that hedges between answers or gives none is NO. Output only YES or NO."""
def verify(items, replies):
    P = []
    for it, r in zip(items, replies):
        opts = ('\nOptions: ' + ' | '.join(f"{chr(65 + i)}. {o}" for i, o in enumerate(it['opts']))) if it.get('opts') else ''
        g = it['gold'] + (f" ({it['opts'][ord(it['gold']) - 65]})" if it.get('opts') else '')
        P.append([{'role': 'user', 'content': GRADE.format(g=g, opts=opts, r=r[-3000:])}])
    o = ask(P, SamplingParams(temperature=0, max_tokens=4))
    return [x[0].text.strip().upper().startswith('YES') for x in o]
def solve_verified(items, n=2, mx=900):
    qs = [user_q(it) for it in items]
    o = ask([[{'role': 'system', 'content': SYS}, {'role': 'user', 'content': q}] for q in qs], sp(0.6, mx, n))
    best = [None] * len(items)
    for k in range(n):
        idx = [i for i in range(len(items)) if best[i] is None and o[i][k].finish_reason == 'stop']
        rs = [clean(o[i][k].text.strip()) for i in idx]; ok = verify([items[i] for i in idx], rs)
        for i, r, g in zip(idx, rs, ok):
            if g: best[i] = r
    return [[{'role': 'user', 'content': q}, {'role': 'assistant', 'content': b}] for q, b in zip(qs, best) if b]
out, st = [], {}
# A) datasets
tr = [it for it in semdata.load('train', R) if it['q'] not in EVALQ]; by = collections.defaultdict(list)
for it in tr: by[it['task']].append(it)
CAP = dict(winogrande=5000, anli=7000, race=4000, figqa=3000, boolq=2500, c3=6000, ocnli=6000, xnli=4000, afqmc=4000, lcqmc=4000, chid=6000, cmrc=3000, cluewsc=2000, wic=5000, pawsx_zh=6000, pawsx_en=4000, paws=4000)
A = []
for t, v in by.items():
    R.shuffle(v); c = CAP.get(t, 4000)
    if v and v[0]['kind'] == 'yn':  # balance yes/no to remove the 'yes' bias seen in WiC/AFQMC/LCQMC (below-chance scores)
        pos = [x for x in v if x['gold'] in ('yes', '是')]; neg = [x for x in v if x['gold'] not in ('yes', '是')]; h = min(len(pos), len(neg), c // 2); A += pos[:h] + neg[:h]
    else: A += v[:c]
print('A items', len(A), {t: min(len(v), CAP.get(t, 4000)) for t, v in by.items()}, flush=True)
DA = solve_verified(A)
out += [dict(src='r16_sem_ds', messages=c) for c in DA]; st['datasets'] = len(DA); print('A kept', len(DA), flush=True)
# B) puzzles
P2 = [p for p in puzzles2.make2(26000) + [dict(p, acc=[p['gold']], cot=(puzzles.solve(p) if p['kind'] != 'shadow' else None)) for p in puzzles.make(6000)] if p['q'] not in EVALQ]
seen = set(); P2 = [p for p in P2 if not (p['q'] in seen or seen.add(p['q']))]
det = [p for p in P2 if p['cot'] and R.random() < 0.5]
detset = set(id(p) for p in det); tea = [p for p in P2 if id(p) not in detset]
DB = [[{'role': 'user', 'content': p['q']}, {'role': 'assistant', 'content': p['cot']}] for p in det]
TI = [dict(task='pz', lang=p['lang'], q=p['q'], gold=p['gold'], acc=p['acc'], kind='exact') for p in tea]
DT = solve_verified(TI, n=3, mx=1400)
out += [dict(src='r16_puzzle_det', messages=c) for c in DB] + [dict(src='r16_puzzle_teacher', messages=c) for c in DT]; st['puzzle_det'] = len(DB); st['puzzle_teacher'] = len(DT)
print('B', len(DB), len(DT), flush=True)
# C) generated ambiguity / pragmatics
CZ = ['网络流行语或缩略语（如 二战=第二次考研、上岸、内卷、躺平、破防、社死、yyds、绝绝子、emo、摆烂、凡尔赛）', '一词多义（如 意思、东西、方便、打、走、算了、还行、可以、要命、没事）',
      '反讽或阴阳怪气（字面意思和真实意思相反）', '言外之意或委婉表达（如对迟到的人说“你今天可真早啊”）', '代词指代需要靠常识判断', '省略句，需要从上下文补全省略的内容',
      '结构歧义句（如“咬死了猎人的狗”），需要靠上下文判断', '数字谐音或表情含义（如 520、666、呵呵、[微笑]）', '口语里的反问句或否定的真实意思（如“谁说不是呢”）', '方言或俗语的意思', '两句话只差一两个字但意思完全不同（最小对比），问其中一句的意思', '同一句话在不同语境下意思不同（如“你真行”是夸奖还是讽刺）', '否定、双重否定或范围（如“不是所有人都不同意”）', '数量或时间的隐含信息（如“他才吃了三个”暗示少）']
CE = ['an idiom or phrasal verb whose literal reading is wrong', 'sarcasm where the literal meaning is the opposite of what is meant', 'an indirect request ("Do you know what time it is?")',
      'a scalar implicature (e.g. "some of the students passed" suggests not all)', 'a presupposition hidden in a question', 'a pronoun whose referent needs common sense',
      'a polysemous word whose sense depends on context', 'understatement or British-style politeness', 'a garden-path or structurally ambiguous sentence resolved by context', 'internet slang or abbreviation (e.g. "lowkey", "ratio", "it\'s giving", "touch grass")']
GENP = """Create ONE test item about understanding {cat}. {lang}
Output JSON only with keys: "context" (a short realistic message or dialogue, 1-4 sentences), "question" (about what a specific phrase/pronoun/utterance really means or implies in this context),
"options" (4 short options, exactly one correct, distractors plausible including the literal reading), "answer" (A/B/C/D), "phrase" (the key phrase), "meaning" (its meaning in this context, one sentence)."""
GP = [[{'role': 'user', 'content': GENP.format(cat=R.choice(CZ), lang='Write everything in natural Chinese (中文).')}] for _ in range(9000)] + \
     [[{'role': 'user', 'content': GENP.format(cat=R.choice(CE), lang='Write everything in natural English.')}] for _ in range(5000)]
gen = []
for x in ask(GP, sp(1.0, 500)):
    t = x[0].text.strip(); t = t[t.find('{'): t.rfind('}') + 1]
    try:
        j = json.loads(t); assert len(j['options']) == 4 and j['answer'] in 'ABCD' and j['context'] and j['meaning']; gen.append(j)
    except Exception: pass
items = []
for j in gen:
    zh = bool(re.search(r'[一-鿿]', j['context']))
    it = semdata.mc('gen_amb', 'zh' if zh else 'en', f"{j['context']}\n\n{j['question']}", j['options'], 'ABCD'.index(j['answer'])); it['meta'] = j; items.append(it)
o = ask([[{'role': 'user', 'content': it['q'] + ('\n\n只输出选项字母。' if it['lang'] == 'zh' else '\n\nOutput only the option letter.')}] for it in items], sp(0.7, 5, 3))
items = [it for it, x in zip(items, o) if all(y.text.strip()[:1].upper() == it['gold'] for y in x)]
print('C agreed', len(items), 'of', len(gen), flush=True)
DC = solve_verified(items)
JUD = """Rate the ASSISTANT reply 1-10 strictly. In this context "{phrase}" means: {meaning}. If the reply misreads it (e.g. takes it literally) -> max 2.
Also: natural, helpful, not padded, no boilerplate sign-off; otherwise max 6.
USER: {u}
ASSISTANT: {a}
One sentence, then 'Rating: X'."""
cu = [it['meta']['context'] for it in items]
oc = ask([[{'role': 'system', 'content': PLAIN}, {'role': 'user', 'content': u}] for u in cu], sp(0.7, 600))
cand = [(it, u, clean(x[0].text.strip())) for it, u, x in zip(items, cu, oc) if x[0].finish_reason == 'stop']
oj = ask([[{'role': 'user', 'content': JUD.format(phrase=it['meta']['phrase'], meaning=it['meta']['meaning'], u=u, a=a)}] for it, u, a in cand], SamplingParams(temperature=0, max_tokens=100))
CH = [[{'role': 'user', 'content': u}, {'role': 'assistant', 'content': a}] for (it, u, a), x in zip(cand, oj) if (lambda m: m and int(m[-1]) >= 8)(re.findall(r'Rating:\s*(\d+)', x[0].text))]
out += [dict(src='r16_amb_mc', messages=c) for c in DC] + [dict(src='r16_amb_chat', messages=c) for c in CH]; st['amb_mc'] = len(DC); st['amb_chat'] = len(CH)
R.shuffle(out)
with open(OUT, 'w') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('R16_DATA', json.dumps(st), len(out), flush=True)
