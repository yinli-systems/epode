"""Prompt pools for teacher generation (gen_teacher.py) from the raw sources in /opt/chat17/data/raw.
Each output row: {id, src, lang, messages (opening user turn, or [] when the simulated user opens), turns, future_users
(real later user turns, used instead of simulated ones), user_sim (persona for simulated turns), ref (reference answer
for verification), meta}. Writes /opt/chat17/data/prompts/<pool>.jsonl and a count table.
Pools: wc_en / wc_zh (WildChat, real first turn + up to 3 real follow-ups), oa (OpenAssistant 2 best-ranked paths, real
follow-ups), mg_zh (Magpie Qwen2 Chinese, good/excellent instructions), cq_zh (COIG-CQIA human-curated Chinese
prompts), emp_en (ESConv seeker turns + synthetic personas), emp_zh (CPsyCounD client turns + synthetic personas),
rw (video-prompt rewrite and script editing, synthetic users), ident (who-are-you questions, answered from a fact sheet),
math_t (GSM8K train, MATH train, NuminaMath-CoT, with references), code_t (KodCode questions with tests).
usage: build_prompts.py [--seed 1234]"""
import collections, glob, hashlib, json, os, random, re, sys
import pyarrow.parquet as pq

RAW = '/opt/chat17/data/raw'; OUT = '/opt/chat17/data/prompts'; os.makedirs(OUT, exist_ok=True)
rng = random.Random(1234)
ZH = re.compile(r'[一-鿿]')
seen = set()


def key(t):
    return hashlib.md5(re.sub(r'\W+', ' ', t.lower())[:300].encode()).hexdigest()


def ok_prompt(t, lo=8, hi=6000):
    if not t or not (lo <= len(t) <= hi): return False
    if re.search(r'(midjourney|/imagine|dall-?e|stable diffusion)', t, re.I) and len(t) > 1500: return False
    k = key(t)
    if k in seen: return False
    seen.add(k); return True


def pq_rows(pat, cols=None):
    for f in sorted(glob.glob(pat)):
        for b in pq.ParquetFile(f).iter_batches(batch_size=4096, columns=cols):
            yield from b.to_pylist()


pools = collections.defaultdict(list)
def add(pool, src, lang, messages, turns=1, **kw):
    pools[pool].append(dict(id=f'{pool}-{len(pools[pool]):06d}', src=src, lang=lang, messages=messages, turns=turns, **kw))

# ---------------------------------------------------------------- WildChat: real users, first turn + real follow-ups
for r in pq_rows(f'{RAW}/WildChat-4.8M/data/*.parquet', ['conversation', 'language', 'toxic', 'redacted']):
    if r['toxic'] or r['redacted'] or r['language'] not in ('English', 'Chinese'): continue
    us = [m['content'] for m in r['conversation'] if m['role'] == 'user']
    if not us or not ok_prompt(us[0]): continue
    lang = 'zh' if r['language'] == 'Chinese' else 'en'
    fut = [u for u in us[1:4] if 2 <= len(u) <= 3000]
    add('wc_' + lang, 'wildchat', lang, [{'role': 'user', 'content': us[0]}], turns=1 + len(fut), future_users=fut)
# ---------------------------------------------------------------- OpenAssistant 2: best-ranked path per tree, en / zh
msgs = {r['message_id']: r for r in pq_rows(f'{RAW}/oasst2/**/*.parquet' if glob.glob(f'{RAW}/oasst2/**/*.parquet') else f'{RAW}/oasst2/*.parquet',
                                             ['message_id', 'parent_id', 'text', 'role', 'lang', 'rank', 'deleted', 'review_result'])}
if not msgs:
    msgs = {r['message_id']: r for f in glob.glob(f'{RAW}/oasst2/**/*.parquet', recursive=True) for r in pq.read_table(f).to_pylist()}
kids = collections.defaultdict(list)
for m in msgs.values():
    if m['parent_id'] and not m['deleted']: kids[m['parent_id']].append(m)
for m in msgs.values():
    if m['parent_id'] is None and m['lang'] in ('en', 'zh') and not m['deleted'] and m['review_result'] and ok_prompt(m['text']):
        users, cur = [], m
        while True:                                      # follow the best assistant reply, then its best user reply
            a = sorted([k for k in kids[cur['message_id']] if k['role'] == 'assistant'], key=lambda k: (k['rank'] is None, k['rank'] or 0))
            if not a: break
            u = sorted([k for k in kids[a[0]['message_id']] if k['role'] == 'prompter'], key=lambda k: (k['rank'] is None, k['rank'] or 0))
            if not u or len(users) >= 3: break
            users.append(u[0]['text']); cur = u[0]
        add('oa', 'oasst2', m['lang'], [{'role': 'user', 'content': m['text']}], turns=1 + len(users), future_users=users)
# ---------------------------------------------------------------- Magpie Qwen2 Chinese: instruction only
for r in pq_rows(f'{RAW}/Magpie-Qwen2-Pro-200K-Chinese/data/*.parquet', ['instruction', 'input_quality', 'llama_guard_2']):
    if r['input_quality'] in ('good', 'excellent') and 'unsafe' not in (r['llama_guard_2'] or '') and ok_prompt(r['instruction']):
        add('mg_zh', 'magpie_qwen2_zh', 'zh', [{'role': 'user', 'content': r['instruction']}])
# ---------------------------------------------------------------- COIG-CQIA: human-curated Chinese prompts (exam / MCQ subsets skipped)
for f in sorted(glob.glob(f'{RAW}/COIG-CQIA/*/*.jsonl')):
    sub = f.split('/')[-2]
    if sub in ('exam', 'human_value', 'logi_qa', 'chinese_traditional', 'coig_pc'): continue
    for l in open(f):
        r = json.loads(l); q = (r.get('instruction') or '') + ('\n' + r['input'] if r.get('input') else '')
        if ok_prompt(q.strip(), 4): add('cq_zh', 'coig_cqia_' + sub, 'zh', [{'role': 'user', 'content': q.strip()}])
# ---------------------------------------------------------------- emotional support: real seeker / client turns
for d in json.load(open(f'{RAW}/esconv/ESConv.json')):
    us = [(x.get('content') or x.get('text') or '').strip() for x in d.get('dialog') or [] if x.get('speaker') in ('seeker', 'usr')]
    us = [u for u in us if len(u) > 3]
    if len(us) >= 2 and ok_prompt(' '.join(us[:4]), 3):           # openers repeat ('Hello'): dedupe on the dialogue
        add('emp_en', 'esconv', 'en', [{'role': 'user', 'content': us[0]}], turns=min(5, len(us)), future_users=us[1:5],
            user_sim=f"You are someone dealing with: {d.get('situation', '')} (feeling {d.get('emotion_type', '')}).")
for d in json.load(open(f'{RAW}/CPsyCoun/CPsyCounD.json')):          # history [[client, counsellor], ...] + final instruction
    us = [h[0] for h in d.get('history') or []] + [d.get('instruction') or '']
    us = [u.strip() for u in us if u and len(u.strip()) > 2]
    if len(us) >= 2 and ok_prompt(' '.join(us[:4]), 3):
        add('emp_zh', 'cpsycound', 'zh', [{'role': 'user', 'content': us[0]}], turns=min(5, len(us)), future_users=us[1:5])
# ---------------------------------------------------------------- synthetic personas: empathy (en / zh), rewrite, identity
SIT_EN = ['just got laid off after six years at the same company', 'failed an important exam and has to tell their parents',
          'is grieving a grandparent who died last month', 'feels lonely after moving to a new city for work',
          'is burnt out from caring for a sick parent', 'had a big fight with their best friend', 'is anxious about a job interview tomorrow',
          'got rejected from their dream university', 'is going through a breakup', 'feels like an impostor at a new job',
          'their dog is very ill', 'is stressed about money and rent', 'is excited but nervous about becoming a parent',
          'feels their partner does not listen to them', 'cannot sleep because of worry', 'is proud of finishing their first marathon',
          'is a student overwhelmed by deadlines', 'was criticised harshly by their manager in a meeting', 'misses home as an international student',
          'is struggling to make friends at university', 'feels guilty about snapping at their kids', 'just received a scary medical test result',
          'is unsure whether to quit a stable job to start a business', 'feels stuck and unmotivated lately', 'is caring for a friend with depression',
          'got good news and wants to share it', 'is nervous about coming out to family', 'feels left out of a friend group chat',
          'is dealing with a difficult landlord', 'is retiring soon and feels lost about what comes next']
SIT_ZH = ['考研失利，不知道要不要二战', '刚被裁员，房贷还要还', '和男朋友/女朋友分手了，很难受', '高考成绩不理想，怕父母失望',
          '在大城市工作，下班后觉得特别孤独', '和室友闹矛盾，宿舍气氛很僵', '领导当众批评了自己，觉得很委屈', '奶奶最近去世了，一直走不出来',
          '工作压力大，经常失眠', '新工作适应不了，总觉得自己不够好', '父母催婚，每次回家都吵架', '孩子不听话，自己忍不住发脾气后很内疚',
          '论文答辩临近，非常焦虑', '好朋友结婚了，自己却好像被疏远了', '养了十年的猫生病了', '创业失败，欠了一些钱',
          '刚当上妈妈，觉得很累又没人理解', '在国外留学，很想家', '体检查出问题，在等复查结果', '被朋友误会，不知道怎么解释',
          '一直很努力但升职没有自己', '面试被拒了好几次，开始怀疑自己', '和父母观念不合，感觉不被理解', '终于拿到offer，想跟人分享喜悦',
          '异地恋，最近总是吵架', '刚退休，不知道每天该做什么', '社恐，害怕在会上发言', '照顾生病的父亲，身心俱疲',
          '被同事抢了功劳', '最近什么都提不起兴趣']
STYLE_EN = ['writes short, casual messages', 'writes long, detailed messages', 'is a bit guarded at first', 'uses some humour to cope',
            'is very direct', 'is unsure how to put feelings into words']
STYLE_ZH = ['说话简短随意', '会说很多细节', '一开始有点防备', '喜欢用自嘲缓解情绪', '说话很直接', '不太会表达自己的感受']
for i in range(4000):
    s, st = rng.choice(SIT_EN), rng.choice(STYLE_EN)
    add('emp_en', 'persona_en', 'en', [], turns=rng.choice([2, 3, 3, 4, 5]), future_users=[],
        user_sim=f'You are a person who {s}. You {st}. Open the conversation the way a real person would message a caring, knowledgeable friend.')
for i in range(4000):
    s, st = rng.choice(SIT_ZH), rng.choice(STYLE_ZH)
    add('emp_zh', 'persona_zh', 'zh', [], turns=rng.choice([2, 3, 3, 4, 5]), future_users=[],
        user_sim=f'你是一个{s}的人，你{st}。像真实的人给一位温暖又懂行的朋友发消息那样开启对话。')
RW_EN = ['a one-line idea for a short video that you want turned into a detailed text-to-video prompt (camera, lighting, motion, style)',
         'a rough scene description from your short film script that you want rewritten to be tighter and more vivid',
         'dialogue between two characters that sounds stiff; you want it to sound natural', 'a product ad concept you want split into a shot list',
         'a video prompt that produced bad results; you want it improved and explained', 'a story outline you want turned into a 30-second storyboard']
RW_ZH = ['一个短视频的一句话创意，想改写成详细的文生视频提示词（镜头、光线、运动、风格）', '短片剧本里的一段场景描写，想改得更紧凑、更有画面感',
         '两个角色之间很生硬的对白，想改得更自然', '一个产品广告创意，想拆成分镜脚本', '一段效果不好的视频提示词，想优化并说明原因',
         '一个故事梗概，想变成30秒的故事板']
for i in range(1500):
    add('rw', 'persona_rw_en', 'en', [], turns=rng.choice([1, 2, 2, 3]), future_users=[],
        user_sim=f'You are a video creator. You have {rng.choice(RW_EN)}. Write your request with your actual content included, then react to the result with concrete tweaks.')
    add('rw', 'persona_rw_zh', 'zh', [], turns=rng.choice([1, 2, 2, 3]), future_users=[],
        user_sim=f'你是一位视频创作者。你有{rng.choice(RW_ZH)}。在请求里直接写出你的具体内容，之后根据结果提出具体的修改意见。')
ID_EN = ['Who are you?', 'What is your name?', 'Who made you?', 'Are you ChatGPT?', 'What model are you?', 'Tell me about yourself.',
         'Are you a human?', 'Which company built you?', 'Introduce yourself in two sentences.', 'hi! who am I talking to?',
         'Are you Qwen or Llama?', 'What can you do and what are your limits?', 'How big are you?', 'Do you have feelings?']
ID_ZH = ['你是谁？', '你叫什么名字？', '谁开发了你？', '你是ChatGPT吗？', '你是什么模型？', '介绍一下你自己。', '你是真人吗？',
         '你是哪家公司做的？', '用两句话介绍自己。', '你好，请问你是？', '你是通义千问吗？', '你能做什么，有什么局限？', '你有感情吗？', '你是基于哪个大模型的？']
ID_SHEET = ('Facts about yourself (use only these, in your own words, briefly and warmly): your name is Epode. You are a small open language model '
            'trained from scratch (pretraining, then post-training for conversation) as a University of Birmingham final-year computer science project in 2026. '
            'You are not ChatGPT, Qwen, Llama, Claude or any other model, and no company made you. You can chat, explain, help with writing, maths and code, '
            'in English and Chinese; you can make mistakes, have no internet access and no memory between conversations, and you do not have feelings, '
            'though you care about being helpful and kind. Your name in Chinese contexts is also Epode.')
for q in ID_EN * 12: add('ident', 'identity', 'en', [{'role': 'user', 'content': q}], sys_extra=ID_SHEET)
for q in ID_ZH * 12: add('ident', 'identity', 'zh', [{'role': 'user', 'content': q}], sys_extra=ID_SHEET)
# ---------------------------------------------------------------- maths with references (teacher solves, answer checked)
import datasets
datasets.disable_progress_bars()
os.environ.setdefault('HF_HOME', '/opt/chat17/hf')
MATH_EN = 'Solve the problem. Reason step by step, check the result, and finish with a line "Final answer: <answer>".'
for r in datasets.load_dataset('openai/gsm8k', 'main', split='train'):
    if ok_prompt(r['question']):
        add('math_t', 'gsm8k_train', 'en', [{'role': 'user', 'content': r['question']}], ref=r['answer'].split('####')[-1].strip(), task='gsm', sys_extra=MATH_EN)
for cfg in ('algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus'):
    for r in datasets.load_dataset('EleutherAI/hendrycks_math', cfg, split='train'):
        if ok_prompt(r['problem']):
            add('math_t', 'math_train', 'en', [{'role': 'user', 'content': r['problem']}], ref=r['solution'], task='math', level=r.get('level'), sys_extra=MATH_EN)
try:
    _nl = sorted(glob.glob(f'{RAW}/NuminaMath-CoT/data/train-*.parquet'))
    nm = datasets.load_dataset('parquet', data_files=_nl, split='train') if _nl else datasets.load_dataset('AI-MO/NuminaMath-CoT', split='train')
    idx = rng.sample(range(len(nm)), min(60000, len(nm)))
    n = 0
    for i in idx:
        r = nm[i]
        if r['source'] in ('synthetic_math', 'synthetic_amc', 'orca_math', 'cn_k12', 'olympiads', 'amc_aime', 'aops_forum') and ok_prompt(r['problem']):
            add('math_t', 'numina_' + r['source'], 'en', [{'role': 'user', 'content': r['problem']}], ref=r['solution'], task='math', sys_extra=MATH_EN); n += 1
            if n >= 20000: break
except Exception as e:
    print('NUMINA_MISSING', repr(e)[:200], flush=True)
# ---------------------------------------------------------------- code with tests (KodCode questions; teacher writes the solution)
for r in pq_rows(f'{RAW}/KodCode-V1-SFT-4o/data/train-*.parquet', ['question_id', 'question', 'test_code', 'test_info', 'subset', 'style', 'solution']):
    if r['test_code'] and ok_prompt(r['question']):
        add('code_t', 'kodcode_' + (r['subset'] or ''), 'en', [{'role': 'user', 'content': r['question']}],
            ref=r['test_code'], task='code', qid=r['question_id'], control_solution=r['solution'],
            sys_extra='Write a correct, clean Python solution in one ```python block (standard library only), with a short explanation of the idea. '
                      'It will be tested with: ' + json.dumps(r['test_info'] or [], ensure_ascii=False, default=str)[:1500])

for p, rows in pools.items():
    rng.shuffle(rows)
    with open(f'{OUT}/{p}.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
counts = {p: len(v) for p, v in sorted(pools.items())}
json.dump(counts, open(f'{OUT}/COUNTS.json', 'w'), indent=1); print('PROMPTS', json.dumps(counts), flush=True)
