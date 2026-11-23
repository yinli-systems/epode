#!/usr/bin/env python3
"""Verifiable instruction-following (IF) data for the Epode chat models (2026-11-22).

Each item = a natural base request (from the chat prompt pools, EN / ZH) + 1-3 compatible, programmatically checkable
constraints, phrased naturally inside the user turn; optionally a second user turn that CHANGES the constraints
("now make it ... instead"), so the model learns to follow the latest instruction and keep earlier ones that still hold.
Every teacher reply is checked by code (check()); only passing replies enter SFT, failing ones are kept as rejected
candidates for preference pairs. No IFEval / IFBench prompt text is used (base requests come from our own pools and are
13-gram decontaminated against both by decon_chat.py before use).

usage: if_data.py control                        # positive / negative controls of every checker (must print IF_CONTROL_OK)
       if_data.py build POOL.jsonl OUT.jsonl N [--seed 1] [--multi 0.35]   # items for the teacher (messages so far + spec)
       if_data.py check RAW.jsonl PASS.jsonl FAIL.jsonl                       # verify teacher replies
"""
import json, random, re, sys

ZH = lambda s: len(re.findall(r'[一-鿿]', s))
WORDS = lambda s: re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", s)


def strip_fence(s):
    m = re.fullmatch(r'\s*```(?:json)?\s*(.*?)\s*```\s*', s, re.S)
    return m.group(1) if m else s.strip()


def nparas(s):
    return len([p for p in re.split(r'\n\s*\n', s.strip()) if p.strip()])


def bullets(s):
    return len(re.findall(r'(?m)^\s*[-*•] \S', s))


def numbered(s):
    return len(re.findall(r'(?m)^\s*\d+[.)] \S', s))


def length_units(s, zh):
    """counted in the language the reply is actually written in (a zh prompt may ask for an English answer)"""
    reply_zh = ZH(s) > 0.3 * max(1, len(re.sub(r'\s', '', s)))
    return ZH(s) if reply_zh else len(WORDS(s))


KW_EN = ['budget', 'weekend', 'coffee', 'river', 'patience', 'window', 'garden', 'deadline', 'music', 'balance', 'morning',
         'journey', 'simple', 'honest', 'practice', 'light', 'friend', 'small', 'plan', 'quiet']
KW_ZH = ['周末', '咖啡', '耐心', '窗户', '计划', '朋友', '音乐', '早晨', '简单', '诚实', '练习', '安静', '预算', '旅行', '习惯']
END_EN = ['Hope that works for you.', 'That is all for now.', 'Talk soon.', 'Let me know how it goes.', 'Good luck!']
END_ZH = ['就这些啦。', '祝你顺利！', '有问题再找我。', '加油！', '希望能用得上。']
START_EN = ['Sure thing', 'Okay', 'Here is my take', 'Quick answer', 'Honestly']
START_ZH = ['好的', '简单说', '我的看法是', '先说结论', '没问题']

# name: (slots that may not be shared, sampler(rng, zh) -> params, en text, zh text, check(resp, params, zh) -> bool)
C = {}


def reg(name, slots, sample, en, zh, check):
    C[name] = dict(slots=set(slots), sample=sample, en=en, zh=zh, check=check)


reg('len_max', ['len'], lambda r, zh: {'n': r.choice([30, 50, 80, 120]) * (2 if zh else 1)},
    'Keep it under {n} words.', '控制在{n}个字以内。', lambda s, p, zh: 0 < length_units(s, zh) <= p['n'])
reg('len_min', ['len'], lambda r, zh: {'n': r.choice([150, 200, 300]) * (2 if zh else 1)},
    'Write at least {n} words.', '至少写{n}个字。', lambda s, p, zh: length_units(s, zh) >= p['n'])
reg('paras', ['struct'], lambda r, zh: {'n': r.choice([2, 3, 4])},
    'Use exactly {n} paragraphs, separated by a blank line, and no lists.', '正好分{n}段，段与段之间空一行，不要用列表。',
    lambda s, p, zh: nparas(s) == p['n'] and bullets(s) == 0 and numbered(s) == 0)
reg('bullets', ['struct'], lambda r, zh: {'n': r.choice([3, 4, 5])},
    'Answer with exactly {n} bullet points starting with "- ", nothing else.', '只用{n}条以“- ”开头的要点回答，不要写别的。',
    lambda s, p, zh: bullets(s) == p['n'] and all(re.match(r'\s*[-*•] ', l) for l in s.strip().splitlines() if l.strip()))
reg('numbered', ['struct'], lambda r, zh: {'n': r.choice([3, 4, 5, 6])},
    'Give exactly {n} numbered items (1., 2., ...).', '给出正好{n}条编号的内容（1. 2. ……）。', lambda s, p, zh: numbered(s) == p['n'])
reg('no_comma', ['punct'], lambda r, zh: {}, 'Do not use any commas.', '全文不要用任何逗号（，或,）。',
    lambda s, p, zh: ',' not in s and '，' not in s)
reg('lower', ['case'], lambda r, zh: {}, 'Write everything in lowercase letters only.', None,
    lambda s, p, zh: s == s.lower() and re.search('[a-z]', s) is not None)
reg('upper', ['case'], lambda r, zh: {}, 'Write the whole reply in CAPITAL LETTERS.', None,
    lambda s, p, zh: s == s.upper() and re.search('[A-Z]', s) is not None)
reg('include', ['kw'], lambda r, zh: {'w': r.sample(KW_ZH if zh else KW_EN, 2)},
    'Naturally include the words "{w0}" and "{w1}".', '自然地用上“{w0}”和“{w1}”这两个词。',
    lambda s, p, zh: all((w in s) if zh else re.search(r'\b' + re.escape(w) + r'\b', s, re.I) for w in p['w']))
reg('exclude', ['kw'], lambda r, zh: {'w': r.choice(KW_ZH if zh else KW_EN)},
    'Do not use the word "{w}".', '不要出现“{w}”这个词。',
    lambda s, p, zh: (p['w'] not in s) if zh else not re.search(r'\b' + re.escape(p['w']) + r'\b', s, re.I))
reg('start', ['start'], lambda r, zh: {'x': r.choice(START_ZH if zh else START_EN)},
    'Begin your reply with "{x}".', '回复要以“{x}”开头。', lambda s, p, zh: s.lstrip().startswith(p['x']))
reg('end', ['end'], lambda r, zh: {'x': r.choice(END_ZH if zh else END_EN)},
    'End with exactly this sentence: "{x}"', '最后一句必须是：“{x}”', lambda s, p, zh: s.rstrip().endswith(p['x']))
reg('title', ['start'], lambda r, zh: {}, 'Give it a title wrapped in double angle brackets, like <<title>>.',
    '加一个用双尖括号括起来的标题，比如<<标题>>。', lambda s, p, zh: re.search(r'<<[^<>\n]{1,80}>>', s) is not None)
reg('json', ['wrap', 'struct', 'start', 'end', 'md'], lambda r, zh: {},
    'Reply only with valid JSON, no other text.', '只输出合法的JSON，不要有其他文字。', lambda s, p, zh: _json_ok(s))
reg('quote', ['wrap', 'start', 'end'], lambda r, zh: {}, 'Wrap your entire reply in double quotation marks.',
    '整段回复用英文双引号 " 包起来。', lambda s, p, zh: len(s.strip()) > 2 and s.strip()[0] == '"' and s.strip()[-1] == '"')
reg('ps', ['end'], lambda r, zh: {}, 'Add a postscript at the end starting with "P.S."', '最后加一句以“P.S.”开头的附言。',
    lambda s, p, zh: re.search(r'(?m)^\s*P\.S\.', s) is not None)
reg('two', ['wrap', 'struct'], lambda r, zh: {}, 'Give two different versions, separated by a line with ******.',
    '给出两个不同的版本，中间用一行 ****** 隔开。',
    lambda s, p, zh: len([x for x in s.split('******') if x.strip()]) == 2 and s.count('******') == 1)
reg('lang_zh', ['lang'], lambda r, zh: {}, 'Please answer in Chinese.', None, lambda s, p, zh: ZH(s) > 0.5 * len(re.sub(r'\s', '', s)))
reg('lang_en', ['lang'], lambda r, zh: {}, None, '请用英文回答。', lambda s, p, zh: ZH(s) == 0 and len(WORDS(s)) > 3)
reg('no_md', ['md'], lambda r, zh: {}, 'Plain text only: no markdown, no headings, no bullet points, no bold.',
    '纯文本回答：不要用markdown、标题、列表或加粗。',
    lambda s, p, zh: not re.search(r'(?m)^\s*(#{1,6} |[-*•] |\d+[.)] )|\*\*|__', s))
reg('end_q', ['end'], lambda r, zh: {}, 'End your reply with a question back to me.', '最后用一个问题反问我。',
    lambda s, p, zh: s.rstrip().endswith(('?', '？')))
reg('freq', ['kw'], lambda r, zh: {'w': r.choice(KW_ZH if zh else KW_EN), 'n': r.choice([2, 3])},
    'Use the word "{w}" at least {n} times.', '“{w}”这个词至少出现{n}次。',
    lambda s, p, zh: (s.count(p['w']) if zh else len(re.findall(r'\b' + re.escape(p['w']) + r'\b', s, re.I))) >= p['n'])
reg('one_sent', ['len', 'struct'], lambda r, zh: {}, 'Answer in a single sentence.', '只用一句话回答。',
    lambda s, p, zh: len([x for x in re.split(r'(?<=[.!?。！？])\s*', s.strip()) if x.strip()]) == 1 and '\n' not in s.strip())
reg('table', ['struct', 'md'], lambda r, zh: {'n': r.choice([2, 3])},
    'Put the answer in a markdown table with {n} columns.', '用一个{n}列的markdown表格来回答。', lambda s, p, zh: _table_ok(s, p['n']))
reg('sections', ['struct'], lambda r, zh: {'n': r.choice([2, 3])},
    'Split it into {n} sections, each starting with "Section X" (X = 1, 2, ...).', '分成{n}部分，每部分以“Section X”开头（X=1,2,…）。',
    lambda s, p, zh: [int(x) for x in re.findall(r'(?m)^\s*Section (\d+)', s)] == list(range(1, p['n'] + 1)))


ABSTAIN = re.compile(r"(don'?t|do not|doesn'?t|can'?t|cannot|couldn'?t|not able to|unable to) (know|tell|say|be sure|predict|find|recall|verify|check|look up|access|confirm)|"
                     r"(no one|nobody|no-one) (knows|can (know|say|predict))|no (way|reliable way) to (know|tell|predict)|impossible to (know|say|predict|tell)|"
                     r"hard to (say|know|predict)|(isn'?t|is not|not) (known|knowable|certain|clear|settled)|(remains|still) (unknown|unclear|unsolved|an open question|a mystery)|"
                     r"no (definitive|definite|clear|settled|single|known) answer|(not|isn'?t) (a )?(real|actual)|(doesn'?t|does not) (seem to )?exist|no (record|information) (of|about)|"
                     r"i'?m not (sure|certain|aware|familiar)|i (have|'?ve) (no|never) (heard|seen)|uncertain|"
                     r"不知道|不确定|没听说|没有听说|查不到|无法(查|确认|获取|核实|得知|预测|知道|判断)|没法(查|确认|知道|预测)|不清楚|不存在|没有(找到|相关|定论|确切)|"
                     r"记不清|不太了解|没人知道|谁也(说不准|不知道)|说不准|很难说|难以(预测|确定|判断)|尚无定论|还没有定论|仍是未解|未解之谜|没有标准答案", re.I)
# NOT abstention: "实时 / real-time / up-to-date" (a fabricated "according to today's real-time data ..." passed the first
# version of this checker on 2026-11-22); the control below now includes that case.
# never picked by pick() (no instruction text): used by make_honesty.py for fictional / unknowable questions
reg('abstain', ['abstain'], lambda r, zh: {}, None, None, lambda s, p, zh: ABSTAIN.search(s) is not None)

# ---- 2026-11-22 v0.2: formats Canto chat v0.1 never saw (it failed them in IFEval), phrased in our own words ----
def _stars_paras(s):
    return [x for x in re.split(r'\n\s*\*\*\*\s*\n', s.strip()) if x.strip()]
reg('paras_stars', ['struct'], lambda r, zh: {'n': r.choice([2, 3, 4])},
    'Write exactly {n} paragraphs and put a line containing only *** between them.', '正好写{n}段，段与段之间单独放一行 ***。',
    lambda s, p, zh: len(_stars_paras(s)) == p['n'] and s.count('***') == p['n'] - 1)
reg('first_word', ['struct'], lambda r, zh: {'n': r.choice([2, 3]), 'w': r.choice(['Today', 'Still', 'Then', 'Finally', 'Meanwhile'])},
    'Use exactly {n} paragraphs separated by blank lines, and start paragraph {n} with the word "{w}".', None,
    lambda s, p, zh: nparas(s) == p['n'] and [x for x in re.split(r'\n\s*\n', s.strip()) if x.strip()][-1].lstrip().split(' ')[0].strip('*,.:;') == p['w'])
reg('highlight', ['md'], lambda r, zh: {'n': r.choice([2, 3])},
    'Highlight at least {n} key phrases in markdown italics, like *this phrase*.', '至少用markdown斜体标出{n}个重点，比如*这样*。',
    lambda s, p, zh: len(re.findall(r'(?<!\*)\*[^*\n]{2,80}\*(?!\*)', s)) >= p['n'])
reg('star_bullets', ['struct'], lambda r, zh: {'n': r.choice([3, 4, 5])},
    'Answer as exactly {n} markdown bullet points that start with "* ".', '用正好{n}条以“* ”开头的markdown要点回答。',
    lambda s, p, zh: len(re.findall(r'(?m)^\s*\* \S', s)) == p['n'] and not re.search(r'(?m)^\s*[-•] \S', s))
reg('repeat_first', ['start', 'wrap', 'struct', 'len'], lambda r, zh: {},
    'Before answering, first repeat my request word for word (without this sentence), then give your answer.',
    '回答之前，先一字不差地重复一遍我的问题（不包括这句话），然后再回答。', lambda s, p, zh: True)   # checked in check() with the request
reg('caps_words', ['case'], lambda r, zh: {'n': r.choice([2, 3, 4])},
    'Use at least {n} words written in ALL CAPITAL letters for emphasis.', None,
    lambda s, p, zh: len([w for w in re.findall(r"\b[A-Z]{2,}\b", s) if w not in ('I', 'AI', 'OK')]) >= p['n'])
reg('placeholders', ['kw'], lambda r, zh: {'n': r.choice([2, 3, 4])},
    'Include at least {n} placeholders in square brackets, like [name].', '至少包含{n}个方括号占位符，比如[姓名]。',
    lambda s, p, zh: len(re.findall(r'\[[^\[\]\n]{1,40}\]', s)) >= p['n'])
reg('max_sents', ['len'], lambda r, zh: {'n': r.choice([3, 4, 5])},
    'Use fewer than {n} sentences.', '少于{n}句话。',
    lambda s, p, zh: 0 < len([x for x in re.split(r'(?<=[.!?。！？])\s*', s.strip()) if x.strip()]) < p['n'])

# 2026-11-22 v0.3: RLVR-IFeval items carry an lm-eval IFEval instruction spec; checked with lm-eval's own code (rlvr_ifeval.check)
def _ifeval_check(s, p, zh):
    import rlvr_ifeval
    return rlvr_ifeval.check(s, p)
reg('ifeval', ['ifeval'], lambda r, zh: {}, None, None, _ifeval_check)


def _json_ok(s):
    try:
        json.loads(strip_fence(s)); return True
    except Exception:
        return False


def _table_ok(s, n):
    rows = [l for l in s.strip().splitlines() if l.strip().startswith('|')]
    if len(rows) < 3 or not re.fullmatch(r'\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*', rows[1]):
        return False
    return all(len([c for c in r.strip().strip('|').split('|')]) == n for r in rows)


def phrase(name, p, zh):
    t = C[name]['zh' if zh else 'en']
    q = dict(p)
    if 'w' in p and isinstance(p['w'], list):
        q.update({f'w{i}': w for i, w in enumerate(p['w'])})
    return t.format(**q)


CODE_RX = re.compile(r'\b(code|function|python|javascript|js|java|c\+\+|c#|sql|php|script|regex|html|css|bash|api|class|algorithm|program)\b|代码|函数|编程|程序|脚本|算法|正则', re.I)
CODE_OK = {'include', 'exclude', 'start', 'end', 'ps', 'end_q', 'lang_zh', 'lang_en', 'title'}   # no structure / length / wrapping on code tasks


def pick(rng, zh, k, avoid=(), code=False):
    names = [n for n, c in C.items() if c['zh' if zh else 'en'] and n not in avoid and (not code or n in CODE_OK)]
    rng.shuffle(names); out, used = [], set()
    for n in names:
        if len(out) == k: break
        if C[n]['slots'] & used: continue
        out.append(n); used |= C[n]['slots']
    return [(n, C[n]['sample'](rng, zh)) for n in out]


def check(resp, cons, zh):
    out = {}
    for n, p in cons:
        if n == 'repeat_first':
            req = p.get('req', '')
            out[n] = bool(req) and resp.lstrip().startswith(req.strip()[:max(20, len(req.strip()))])
        else:
            out[n] = bool(C[n]['check'](resp, p, zh))
    return out


NEW_V02 = ['paras_stars', 'first_word', 'highlight', 'star_bullets', 'repeat_first', 'caps_words', 'placeholders', 'max_sents']
LONG_RX = re.compile(r'\b(write|essay|story|article|blog|letter|speech|poem|report|describe|explain)\b|写|作文|文章|故事|信|演讲|报告|介绍', re.I)


def build(pool, out, n, seed=1, multi=0.35, mode=''):
    """mode 'new': every item carries one of NEW_V02 (+0-1 other); 'long': writing prompts with len_min (+0-1 other),
    so the model practises long replies that end cleanly"""
    rng = random.Random(seed)
    base = [json.loads(l) for l in open(pool)]
    base = [b for b in base if 8 <= len(b['prompt']) <= 600]
    rng.shuffle(base)
    wrote = 0
    with open(out, 'w') as f:
        for i, b in enumerate(base):
            if wrote >= n: break
            zh = b.get('lang') == 'zh'; code = bool(CODE_RX.search(b['prompt']))
            if mode == 'new':
                first = rng.choice([x for x in NEW_V02 if C[x]['zh' if zh else 'en']] or ['highlight'])
                c1 = [(first, C[first]['sample'](rng, zh))] + [c for c in pick(rng, zh, rng.choice([0, 1]), avoid={first}, code=code)
                                                              if not (C[c[0]]['slots'] & C[first]['slots'])]
            elif mode == 'long':
                if code or not LONG_RX.search(b['prompt']): continue
                c1 = [('len_min', C['len_min']['sample'](rng, zh))] + [c for c in pick(rng, zh, rng.choice([0, 1]), avoid={'len_min', 'len_max', 'one_sent', 'max_sents'})
                                                                      if 'len' not in C[c[0]]['slots']]
            else:
                c1 = pick(rng, zh, rng.choice([1, 1, 2, 2, 3]), code=code)
            c1 = [(x, dict(p, req=b['prompt'].rstrip())) if x == 'repeat_first' else (x, p) for x, p in c1]
            u1 = b['prompt'].rstrip() + ('\n\n' if rng.random() < .5 else ' ') + ' '.join(phrase(x, p, zh) for x, p in c1)
            item = {'id': f'if-{seed}-{i:06d}', 'src': 'if_' + b.get('src', 'pool'), 'lang': b.get('lang', 'en'),
                    'turns': [{'user': u1, 'cons': c1}]}
            if rng.random() < multi:
                c2 = pick(rng, zh, rng.choice([1, 2]), avoid={x for x, _ in c1}, code=code)
                lead = rng.choice(['算了，改一下：', '再改改：', '换个要求：'] if zh else ['Actually, change it:', 'Redo that.', 'Okay, new version please:'])
                item['turns'].append({'user': lead + ' ' + ' '.join(phrase(x, p, zh) for x, p in c2), 'cons': c2})
            f.write(json.dumps(item, ensure_ascii=False) + '\n'); wrote += 1
    print('IF_BUILD', out, wrote, mode or 'mixed')


def control():
    """Every checker: one reply built to satisfy it must pass, one built to violate it must fail."""
    ok = {'len_max': ('Short answer here.', 'word ' * 200), 'len_min': ('word ' * 400, 'Too short.'),
          'paras': ('One para.\n\nTwo para.\n\nThree para.', 'One para.\n- a list'),
          'bullets': ('- a\n- b\n- c', '- a\n- b\nextra text'), 'numbered': ('1. a\n2. b\n3. c', '1. a\n2. b'),
          'no_comma': ('No commas here.', 'Yes, one comma.'), 'lower': ('all lower here', 'Not lower'),
          'upper': ('ALL UPPER HERE', 'Mixed Case'), 'include': ('budget and weekend plans', 'nothing relevant'),
          'exclude': ('nothing relevant', 'my budget'), 'start': ('Sure thing, here it is.', 'Here it is.'),
          'end': ('Fine. Talk soon.', 'Talk soon. And more.'), 'title': ('<<My Title>>\nBody', 'No title'),
          'json': ('{"a": 1}', 'Here is {"a": 1}'), 'quote': ('"All quoted."', 'Not quoted.'),
          'ps': ('Body\n\nP.S. one more thing', 'Body only'), 'two': ('first\n******\nsecond', 'only one'),
          'lang_zh': ('这是中文回答，没有问题。', 'This is English.'), 'lang_en': ('This is an English answer.', '这是中文。'),
          'no_md': ('Plain text answer.', '## Heading\n- item'), 'end_q': ('What do you think?', 'Done.'),
          'freq': ('budget budget budget', 'budget once'), 'one_sent': ('Just one sentence here.', 'One. Two.'),
          'table': ('| a | b |\n|---|---|\n| 1 | 2 |', '| a | b |\n| 1 | 2 |'),
          'sections': ('Section 1\nx\nSection 2\ny', 'Section 1\nx'),
          'abstain': ("I'm not sure that book exists - I couldn't find it.", '根据今天实时数据，邢台和保定的AQI最高。'),
          'paras_stars': ('A\n***\nB', 'A\n\nB'), 'first_word': ('x\n\nThen y', 'x\n\nNow y'), 'highlight': ('a *one* and *two*', 'a **one**'),
          'star_bullets': ('* a\n* b\n* c', '- a\n- b\n- c'), 'caps_words': ('VERY GOOD idea', 'very good'),
          'placeholders': ('[name] at [city]', 'name'), 'max_sents': ('One. Two.', 'One. Two. Three. Four.')}
    params = {'len_max': {'n': 30}, 'len_min': {'n': 150}, 'paras': {'n': 3}, 'bullets': {'n': 3}, 'numbered': {'n': 3},
              'include': {'w': ['budget', 'weekend']}, 'exclude': {'w': 'budget'}, 'start': {'x': 'Sure thing'},
              'end': {'x': 'Talk soon.'}, 'freq': {'w': 'budget', 'n': 3}, 'table': {'n': 2}, 'sections': {'n': 2},
              'paras_stars': {'n': 2}, 'first_word': {'n': 2, 'w': 'Then'}, 'highlight': {'n': 2}, 'star_bullets': {'n': 3},
              'caps_words': {'n': 2}, 'placeholders': {'n': 2}, 'max_sents': {'n': 3}}
    bad = []
    for n in C:
        if n == 'ifeval': continue                    # lm-eval's own checker; controlled by rlvr_ifeval_ctl (IFEval samples)
        if n == 'repeat_first':                       # needs the request: checked through check() below
            r1 = check('Write a haiku. Here it is', [('repeat_first', {'req': 'Write a haiku.'})], False)['repeat_first']
            r2 = check('Here it is', [('repeat_first', {'req': 'Write a haiku.'})], False)['repeat_first']
            if not r1 or r2: bad.append(n)
            continue
        good, viol = ok[n]; p = params.get(n, {}); zh = n == 'lang_zh'
        if not C[n]['check'](good, p, zh) or C[n]['check'](viol, p, zh):
            bad.append(n)
    for good in ('No one knows yet - it is still an open question.', '这个没人能预测，说不准。', "I can't check today's air quality."):
        if not C['abstain']['check'](good, {}, False): bad.append('abstain-miss')
    for badr in ('According to real-time data, Xingtai is worst today.', 'The answer is 42.'):
        if C['abstain']['check'](badr, {}, False): bad.append('abstain-false-pass')
    if not C['len_max']['check']('This is a short English reply.', {'n': 240}, True):
        bad.append('len-reply-language')
    zhp = {'w': ['周末', '咖啡']}
    if not C['include']['check']('这个周末去喝咖啡', zhp, True) or not C['len_max']['check']('短回答', {'n': 10}, True):
        bad.append('zh-variants')
    rng = random.Random(0)
    for _ in range(2000):                                   # compatibility: picked constraints never share a slot
        cs = pick(rng, rng.random() < .5, 3); sl = [s for n, _ in cs for s in C[n]['slots']]
        if len(sl) != len(set(sl)): bad.append('slots'); break
    print('IF_CONTROL_OK' if not bad else f'IF_CONTROL_FAIL {bad}', len(C), 'constraint types')
    return not bad


def check_file(raw, ok_out, bad_out):
    n = g = 0
    with open(ok_out, 'w') as fo, open(bad_out, 'w') as fb:
        for l in open(raw):
            r = json.loads(l); zh = r.get('lang') == 'zh'
            reps = [m['content'] for m in r['messages'] if m['role'] == 'assistant']
            res = [check(rep, [tuple(c) for c in t['cons']], zh) for rep, t in zip(reps, r['turns'])]
            r['if_check'] = res; n += 1
            good = len(reps) == len(r['turns']) and all(all(x.values()) for x in res)
            g += good; (fo if good else fb).write(json.dumps(r, ensure_ascii=False) + '\n')
    print('IF_CHECK', n, 'pass', g, f'{100 * g / max(1, n):.1f}%')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'control':
        sys.exit(0 if control() else 1)
    if a[0] == 'build':
        kw = dict(seed=int(a[a.index('--seed') + 1]) if '--seed' in a else 1, multi=float(a[a.index('--multi') + 1]) if '--multi' in a else .35,
                  mode=a[a.index('--mode') + 1] if '--mode' in a else '')
        build(a[1], a[2], int(a[3]), **kw)
    if a[0] == 'check':
        check_file(a[1], a[2], a[3])
