"""Heuristic featurizer for a new dataset file (jsonl), so the CLI can be pointed at real data instead of a hand-written mix.

Supported rows: {"messages":[{"role","content"}...]} (SFT), {"prompt","chosen","rejected"} (DPO; chosen/rejected may be
strings or message lists), {"text": ...} (pretraining / mid-training text). Samples up to N rows.
Every feature here is a heuristic; the CLI prints them so the user can correct them with --mix.
"""
import json, random, re

CJK = re.compile(r'[一-鿿]')
CODEBLK = re.compile(r'```[a-zA-Z0-9_+-]*\n(.*?)```', re.S)
LATEX = re.compile(r'(\\frac|\\cdot|\\times|\\sqrt|\\left|\\right|\$\$|\\\(|\\\[|\\begin\{)')
IFCUE = re.compile(r'(in (exactly|at least|at most|no more than) \d+|all (lowercase|capital)|wrap (your|the) (entire )?(response|answer)|'
                   r'do not use any commas|end your response with|json format|bullet points|<<.*?>>|字以内|不少于|用.*格式)', re.I)
MATHCUE = re.compile(r'(\\boxed|the answer is|answer:\s*-?\d|solve|how many|计算|求)', re.I)
MT = 'multiturn'


def _text(x):
    if isinstance(x, str): return x
    if isinstance(x, list): return '\n'.join(_text(m.get('content', '')) if isinstance(m, dict) else str(m) for m in x)
    if isinstance(x, dict): return _text(x.get('content', ''))
    return str(x)


def _ntok(s):
    z = len(CJK.findall(s)); return z / 1.4 + (len(s) - z) / 3.8


def featurize(path, n=3000, seed=0):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    random.Random(seed).shuffle(rows); rows = rows[:n]
    kind = 'dpo' if 'chosen' in rows[0] else 'text' if 'text' in rows[0] else 'sft'
    dom = dict(math=0, code=0, if_=0, chat=0, multiturn=0, knowledge=0)
    st = dict(kod=0, comp=0, mlong=0, mconc=0)
    lens, rlens, zh, tot = [], [], 0, 0
    for r in rows:
        if kind == 'text':
            prompt, reply = '', r['text']
        elif kind == 'dpo':
            prompt, reply = _text(r.get('prompt', '')), _text(r['chosen']); rlens.append(_ntok(_text(r['rejected'])))
        else:
            msgs = r.get('messages') or r.get('conversations') or []
            prompt = '\n'.join(_text(m.get('content', '')) for m in msgs if m.get('role') in ('user', 'human'))
            reply = '\n'.join(_text(m.get('content', '')) for m in msgs if m.get('role') in ('assistant', 'gpt'))
            if sum(m.get('role') in ('user', 'human') for m in msgs) >= 2: dom['multiturn'] += 1
        lens.append(_ntok(reply)); s = prompt + reply; zh += len(CJK.findall(s)); tot += max(len(s), 1)
        blocks = CODEBLK.findall(reply)
        if blocks or re.search(r'^\s*(def |class |import |#include)', reply, re.M):
            dom['code'] += 1
            code_chars = sum(len(b) for b in blocks) if blocks else len(reply)
            (st.__setitem__('kod', st['kod'] + 1) if code_chars < 0.6 * len(reply) else st.__setitem__('comp', st['comp'] + 1))
        elif MATHCUE.search(s):
            dom['math'] += 1
            if len(LATEX.findall(reply)) >= 4 or _ntok(reply) > 350: st['mlong'] += 1
            else: st['mconc'] += 1
        elif IFCUE.search(prompt): dom['if_'] += 1
        elif kind != 'text': dom['chat'] += 1
        else: dom['knowledge'] += 1
    N = len(rows); lens.sort()
    f = {'dom_math': dom['math'] / N, 'dom_code': dom['code'] / N, 'dom_if': dom['if_'] / N, 'dom_chat': dom['chat'] / N,
         'dom_multiturn': dom['multiturn'] / N, 'dom_knowledge': dom['knowledge'] / N if kind != 'text' else 0.0,
         'dom_web': 1.0 - (dom['math'] + dom['code']) / N if kind == 'text' else 0.0,
         'code_kod': st['kod'] / N, 'code_completion': st['comp'] / N, 'math_long': st['mlong'] / N, 'math_concise': st['mconc'] / N,
         'reply_len': lens[len(lens) // 2] if lens else None, 'zh_share': zh / tot, 'rows_sampled': N}
    if rlens:
        rlens.sort(); f['judge_selected_long'] = float(f['reply_len'] > 1.3 * rlens[len(rlens) // 2])
    return kind, f
