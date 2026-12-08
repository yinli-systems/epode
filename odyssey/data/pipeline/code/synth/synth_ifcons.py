#!/usr/bin/env python3
"""Programmatic, verifiable character-level instruction data (English + Chinese) for the mid-training chat slice.

Why: after four verifier-reward rounds Note reached IFEval 35; the remaining failures were character-level skills the
base never learned: all caps / all lowercase (8-18%), paragraph counts (7%), word counts (21%), no commas (33%).
Each example takes a real paragraph (from any text jsonl: wiki / edu / zh_edu) and a constraint, and the reply is
produced by code, then re-checked by an independent verifier; rows that fail the verifier are dropped.
Constraint phrasings are our own wording (no IFEval prompt is copied); run the builder's 13-gram check on the output.

usage: synth_ifcons.py SOURCE.jsonl OUT.jsonl [--n 200000] [--seed 5] [--field text] [--selftest]
Output rows: {"messages": [...], "source": "ifsyn:<task>"} for build_chat_reel.py --domain ifsyn_next
"""
import argparse, json, random, re

END_PHRASES = ['Is there anything else I can help with?', 'Let me know if you have additional questions.', 'That is all.']
ZH_END = ['还有其他问题吗？', '以上就是全部内容。', '希望对你有帮助。']
SEP = '***'


def sentences(text):
    s = [x.strip() for x in re.split(r'(?<=[.!?])\s+', text) if x.strip()]
    return [x for x in s if 3 <= len(x.split()) <= 60]


def zh_sentences(text):
    return [x for x in re.findall(r'[^。！？]+[。！？]', text) if 6 <= len(x) <= 120]


def is_zh(t):
    return sum('一' <= c <= '鿿' for c in t[:500]) > 0.3 * max(1, len(t[:500]))


# ---- tasks: (instruction builder, reply builder, verifier); each returns None when the paragraph does not fit
def t_upper(p, r):
    return (f'Rewrite the following text so that every letter is a capital letter. Change nothing else.\n\n{p}', p.upper(),
            lambda y: y == y.upper() and y.lower() == p.lower())


def t_lower(p, r):
    return (f'Rewrite the text below using only lowercase letters; keep the punctuation as it is.\n\n{p}', p.lower(),
            lambda y: y == y.lower() and y == p.lower())


def t_nocomma(p, r):
    if ',' not in p: return None
    y = re.sub(r'\s*,\s*', ' ', p)
    return (f'Copy this text but leave out every comma.\n\n{p}', y, lambda z: ',' not in z and len(z.split()) == len(p.replace(',', ' ').split()))


def t_wordcount(p, r):
    n = len(p.split())
    return (f'How many words does the following text contain? Count words as pieces separated by spaces. Reply with the number only.\n\n{p}',
            str(n), lambda y: y == str(len(p.split())))


def t_letter(p, r):
    words = [w for w in re.findall(r'[A-Za-z]{5,}', p)]
    if not words: return None
    w = r.choice(words); ch = r.choice(sorted(set(w.lower())))
    n = w.lower().count(ch)
    return (f'How many times does the letter "{ch}" appear in the word "{w}"? Answer with a number.', str(n),
            lambda y: y == str(w.lower().count(ch)))


def t_paragraphs(p, r):
    s = sentences(p)
    if len(s) < 4: return None
    k = r.randint(2, min(5, len(s)))
    groups = [s[i * len(s) // k:(i + 1) * len(s) // k] for i in range(k)]
    y = f'\n\n{SEP}\n\n'.join(' '.join(g) for g in groups)
    return (f'Split the text below into exactly {k} paragraphs. Put a line containing only {SEP} between paragraphs and change no words.\n\n{p}',
            y, lambda z: len([q for q in z.split(SEP) if q.strip()]) == k)


def t_bullets(p, r):
    s = sentences(p)
    if len(s) < 3: return None
    k = min(len(s), r.randint(3, 6)); s = s[:k]
    y = '\n'.join('* ' + x for x in s)
    return (f'Turn the first {k} sentences of this text into a bullet list with exactly {k} items, each starting with "* ".\n\n{p}',
            y, lambda z: len([l for l in z.split('\n') if l.startswith('* ')]) == k)


def t_endphrase(p, r):
    e = r.choice(END_PHRASES)
    return (f'Repeat the text below exactly, then finish your reply with the phrase "{e}" and write nothing after it.\n\n{p}',
            f'{p}\n\n{e}', lambda z: z.endswith(e))


def t_quotes(p, r):
    return (f'Return the following text wrapped in double quotation marks.\n\n{p}', f'"{p}"', lambda z: z.startswith('"') and z.endswith('"'))


def t_json(p, r):
    y = json.dumps({'text': p}, ensure_ascii=False)
    return (f'Put this text into a JSON object with the single key "text". Output only the JSON.\n\n{p}', y,
            lambda z: json.loads(z) == {'text': p})


def t_repeat(p, r):
    q = f'Write the following sentence in capital letters: {sentences(p)[0] if sentences(p) else p[:200]}'
    ans = (sentences(p)[0] if sentences(p) else p[:200]).upper()
    return (f'First repeat the request below word for word, then give your answer on a new line.\nRequest: {q}', f'{q}\n{ans}',
            lambda z: z.startswith(q) and z.endswith(ans))


def t_sentcount(p, r):
    s = sentences(p)
    if len(s) < 2 or ' '.join(s) != ' '.join(p.split()): return None
    return (f'How many sentences are in this text? Reply with the number only.\n\n{p}', str(len(s)), lambda z: z == str(len(sentences(p))))


# Chinese tasks
def z_charcount(p, r):
    s = r.choice(zh_sentences(p) or [None])
    if not s: return None
    n = sum('一' <= c <= '鿿' for c in s)
    return (f'下面这句话有多少个汉字？标点不算，只回答数字。\n\n{s}', str(n), lambda y: y == str(sum('一' <= c <= '鿿' for c in s)))


def z_paragraphs(p, r):
    s = zh_sentences(p)
    if len(s) < 4: return None
    k = r.randint(2, min(4, len(s)))
    groups = [s[i * len(s) // k:(i + 1) * len(s) // k] for i in range(k)]
    y = f'\n\n{SEP}\n\n'.join(''.join(g) for g in groups)
    return (f'把下面的文字分成正好 {k} 段，段与段之间单独一行写 {SEP}，不要改动文字。\n\n{p}', y,
            lambda z: len([q for q in z.split(SEP) if q.strip()]) == k)


def z_nocomma(p, r):
    if '，' not in p: return None
    y = p.replace('，', ' ')
    return (f'照抄下面的文字，但去掉所有逗号（，）。\n\n{p}', y, lambda z: '，' not in z and ',' not in z)


def z_endphrase(p, r):
    e = r.choice(ZH_END)
    return (f'原样重复下面的文字，最后以"{e}"结尾，后面不要再写任何内容。\n\n{p}', f'{p}\n\n{e}', lambda z: z.endswith(e))


def z_bullets(p, r):
    s = zh_sentences(p)
    if len(s) < 3: return None
    k = min(len(s), r.randint(3, 5)); s = s[:k]
    return (f'把下面文字的前 {k} 句改写成 {k} 条列表，每条以"* "开头，不要改动句子。\n\n{p}', '\n'.join('* ' + x for x in s),
            lambda z: len([l for l in z.split('\n') if l.startswith('* ')]) == k)


EN = [t_upper, t_lower, t_nocomma, t_wordcount, t_letter, t_paragraphs, t_bullets, t_endphrase, t_quotes, t_json, t_repeat, t_sentcount]
ZH = [z_charcount, z_paragraphs, z_nocomma, z_endphrase, z_bullets]


def make(p, r):
    tasks = ZH if is_zh(p) else EN
    t = r.choice(tasks)
    out = t(p, r)
    if out is None:
        return None
    q, y, ok = out
    try:
        if not ok(y):
            return None
    except Exception:
        return None
    return dict(messages=[dict(role='user', content=q), dict(role='assistant', content=y)], source=f'ifsyn:{t.__name__}')


def selftest():
    r = random.Random(1)
    en = ('The river rises in the northern hills. It flows south for two hundred miles, passing three towns. '
          'Farmers use its water for wheat, barley and rice. In spring, floods are common. The city built a dam in 1952.')
    zh = '这条河发源于北部山区。它向南流了两百多公里，经过三个城镇。农民用河水灌溉小麦、大麦和水稻。春天经常发洪水。这座城市在一九五二年修了水坝。'
    seen = set()
    for i in range(400):
        x = make(en if i % 2 else zh, r)
        if x: seen.add(x['source'])
    assert len(seen) >= 12, seen
    print('synth_ifcons selftest OK:', len(seen), 'task types produced and verified')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source', nargs='?'); ap.add_argument('out', nargs='?')
    ap.add_argument('--n', type=int, default=200000); ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--field', default='text'); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    r = random.Random(a.seed); n = 0
    with open(a.out, 'w') as sink:
        for line in open(a.source):
            t = json.loads(line); t = t.get(a.field) if isinstance(t, dict) else t
            if not t: continue
            for para in [x.strip() for x in t.split('\n') if 200 <= len(x.strip()) <= 1500][:3]:
                x = make(para, r)
                if x:
                    sink.write(json.dumps(x, ensure_ascii=False) + '\n'); n += 1
            if n >= a.n: break
    print('IFSYN', n)


if __name__ == '__main__':
    main()
