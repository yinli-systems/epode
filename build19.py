#!/usr/bin/env python3
"""v19 data: knowledge, verified multi-step reasoning, 10-option multiple choice and Chinese knowledge for the Epode 7B
decay phase and mid-training. Built from raw sources in /opt/data19/raw (fetch19.py); every document passes the per-item
decontamination of data19.py, and nothing is taken from a test split.

  wikilead     English Wikipedia lead sections (the fact-dense definition of every article), one article per document
  wikisimple   Simple English Wikipedia articles
  zhwiki       Chinese Wikipedia, filtered and simplified (pleisto/wikipedia-cn-20230720-filtered)
  gsmx         GSM8K TRAIN problems with their numbers resampled and every calculator annotation re-evaluated: only
               variants whose whole solution chain re-verifies are kept. Two domains: gsmx19_native (lm-eval gsm8k
               layout) and gsmx19_cot (gsm8k_cot layout).
  gsmmeta      MetaMathQA GSM8K answer-augmented / rephrased items whose final answer equals the GSM8K train answer
  arith        programmatic arithmetic lines (always correct): + - * /, decimals, percentages, fractions, brackets
  mathshort    NuminaMath-1.5 word problems with a valid, short solution that contains the reference answer; half in
               the Minerva layout of lm-eval's MATH task, half as plain problem / solution / answer
  mcq10        nvidia/OpenScience 10-option questions: gold letters balanced A-J; mcq10_19 in the lm-eval
               leaderboard_mmlu_pro layout, mcq10cot_19 in the mmlu_pro chain-of-thought layout
  textbook     MegaScience TextbookReasoning question / worked answer, open textbooks and medical textbooks as text
  paq          PAQ (65M question-answer pairs generated from Wikipedia and filtered by a reader model), best passages
               first, short answers only; every question is checked against the NQ-open, TriviaQA and SimpleQA test
               questions (same normalized question or content-word Jaccard >= 0.7 -> dropped); 16 pairs per document,
               half in lm-eval's nq_open layout, half as "Question: ..?\nAnswer: .."
usage: build19.py <name>[,<name>...] [--limit N]      (--limit: stop after N source rows, for a smoke run)
"""
import argparse, collections, glob, json, math, os, random, re, sys
from fractions import Fraction
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data19 as D

L = 'ABCDEFGHIJ'


def parquet_rows(pattern, columns=None):
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(pattern, recursive=True)):
        for b in pq.ParquetFile(f).iter_batches(batch_size=2048, columns=columns):
            yield from b.to_pylist()


# ------------------------------------------------------------------ Wikipedia
HEAD = re.compile(r'^[^.!?。]{1,60}$')


# The Wikipedia text dumps drop templates (unit conversions, formulas, dates, citations) and leave holes such as "measures  in
# diameter", "()" or "introduced by , is". A paragraph with any of these signs is not used.
STRIPPED = [re.compile(r'\(\s*[,;:]?\s*\)|\(\s*[,;]\s|\s[,;]\s*\)|（\s*[?？，；]?\s*）'),            # empty or half-empty brackets
            re.compile(r'[^\s.!?:;"”’)\]] {2,}\S'),                                                              # a hole inside a sentence
            re.compile(r'\s[,.;:](\s|$)'),                                                         # punctuation after a hole
            re.compile(r'\b(by|of|in|and|the|is|are|was|at|to|from|as|with|Therefore|where|presentation|formula|equation)\s*[,:]?\s*$', re.I),
            re.compile(r'[^.!?"”’)\]。！？」』）]\s*$'),                                             # no sentence end
            re.compile(r'[{}|<>]|\[\[|\]\]|\\[a-z]+|\[edit\]', re.I)]                             # markup left in


def stripped(p): return any(r.search(p) for r in STRIPPED)


def tidy(t): return re.sub(r'(?<=[.!?:;"”’)\]]) {2,}', ' ', t)                                     # two spaces after a sentence -> one


def lead_of(title, text, lo=250, hi=1800):
    if not text or title.startswith(('List of', 'Lists of', 'Index of', 'Outline of')) or '(disambiguation)' in title: return None
    out = []; n = 0
    for p in text.split('\n\n'):
        p = p.strip()
        if not p: continue
        if out and (HEAD.match(p) or ('\n' in p and HEAD.match(p.split('\n', 1)[0].strip()) and len(p.split('\n', 1)[0]) < 60)): break   # first section heading
        out.append(p); n += len(p)
        if n >= 900 or len(out) >= 3: break
    lead = '\n\n'.join(out)
    if len(lead) < lo or re.search(r'\b(may|can|could) (also )?refer to\b', lead[:300]): return None
    if len(lead) > hi:
        cut = lead.rfind('. ', 0, hi); lead = lead[:cut + 1] if cut > lo else lead[:hi]
    if any(stripped(p) for p in lead.split('\n\n')): return None
    return lead


def b_wikilead(a, decon):
    w = D.Writer('wikilead19', decon); rng = random.Random(19)
    src = (f"{r['title']}\n\n{tidy(x)}" for r in parquet_rows(f'{D.RAW}/wiki_en/**/*.parquet', ['title', 'text']) if (x := lead_of(r['title'], r['text'])))
    for i, t in enumerate(D.shuffled(src, rng)):
        if a.limit and i >= a.limit: break
        w.add(t)
    w.close()


END_SIMPLE = re.compile(r'^(References|Other websites|Related pages|Notes|Sources|Further reading|Gallery|Footnotes|Bibliography)\s*$')


def simple_of(title, text, lo=400, hi=8000):
    """Prose of a Simple English article: clean paragraphs with their headings; None when the lead is damaged or little is left."""
    if not text or title.startswith(('List of', 'Lists of')) or '(disambiguation)' in title or re.search(r'\bmay (also )?(refer to|mean)\b', text[:300]): return None
    out = []; head = None; n = 0
    for k, b in enumerate(x.strip() for x in text.split('\n\n')):
        if not b: continue
        if END_SIMPLE.match(b.split('\n', 1)[0].strip()): break
        if '\n' not in b and HEAD.match(b) and len(b) < 60: head = b; continue                      # section heading, kept only with a paragraph
        paras = [q.strip() for q in b.split('\n') if q.strip()]
        good = [q for q in paras if len(q) >= 80 and not stripped(q)]
        if k == 0 and len(good) < len(paras): return None                                          # damaged lead
        if not good: continue
        if head: out.append(head); head = None
        out.append('\n'.join(good)); n += sum(len(q) for q in good)
        if n >= hi: break
    return '\n\n'.join(out) if n >= lo else None


def b_wikisimple(a, decon):
    w = D.Writer('wikisimple19', decon)
    for i, r in enumerate(parquet_rows(f'{D.RAW}/wiki_simple/**/*.parquet', ['title', 'text'])):
        if a.limit and i >= a.limit: break
        t = simple_of(r['title'], (r['text'] or '').strip())
        if t: w.add(f"{r['title']}\n\n{tidy(t)}")
    w.close()


END_ZH = re.compile(r'^(参考文献|参考资料|参考來源|参考来源|资料来源|外部链接|外部连结|注释|注释及参考|参见|参看|相关条目|延伸阅读|脚注|注脚|来源|参考|扩展阅读|内部链接)\s*$')


ZH_HOLE = re.compile(r'(只有|约为|大约为?|达到?|共有|长约?|高约?|宽约?|面积为?|人口为?|距离?为?|等于|位于|称为|简称|又称|即)[。，；]|[，、]\s*[。，；]|^[0-9]{1,3}是')


def zh_of(text, lo=200, hi=8000):
    """Chinese Wikipedia article in simplified script: stops at the reference sections, drops category and markup lines, damaged
    lines and headings with nothing under them."""
    out = []; n = 0; head = None
    for k, line in enumerate(x.strip() for x in text.split('\n')):
        if not line: continue
        if END_ZH.match(line): break
        if re.match(r'(?i)^(category|分类|file|image|文件)\s*[:：]', line): continue
        line = re.sub(r'[（(]\s*[?？]\s*[）)]', '', line)                                            # unknown-date placeholder
        if len(line) < 25 and not re.search(r'[。！？；，]', line): head = line; continue             # heading, kept only with a paragraph
        if stripped(line) or ZH_HOLE.search(line):
            if k == 0: return None
            continue
        if head: out.append(head); head = None
        out.append(line); n += len(line)
        if n >= hi: break
    return '\n'.join(out) if n >= lo else None


def b_zhwiki(a, decon):
    import opencc
    cc = opencc.OpenCC('t2s'); w = D.Writer('zhwiki19', decon)
    rows = json.load(open(f'{D.RAW}/wiki_zh_filtered/wikipedia-cn-20230720-filtered.json'))
    for i, r in enumerate(rows):
        if a.limit and i >= a.limit: break
        t = zh_of(cc.convert((r.get('completion') or '').strip()))
        if t: w.add(t)
    w.close()


# ------------------------------------------------------------------ GSM8K train, numbers resampled and re-verified
NUM = re.compile(r'(?<![A-Za-z0-9_.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![A-Za-z0-9_]|\.\d|,\d)')
ANN = re.compile(r'<<([^<>=]+)=([^<>]+)>>')
SAFE = re.compile(r'^[0-9+\-*/(). ]+$')
PROTECT = {Fraction(x) for x in (1, 7, 12, 24, 30, 31, 52, 60, 100, 180, 360, 365, 1000, 3600)}       # unit constants are never varied


# Constants a solution may use without the number standing in the question: unit constants, and numbers the question spells out.
BASE = PROTECT | {Fraction(2), Fraction(1, 2), Fraction(1, 100)}
WORDS = {'one': [1], 'two': [2], 'three': [3], 'four': [4], 'five': [5], 'six': [6], 'seven': [7], 'eight': [8], 'nine': [9], 'ten': [10], 'eleven': [11], 'twelve': [12],
         'thirteen': [13], 'fourteen': [14], 'fifteen': [15], 'sixteen': [16], 'seventeen': [17], 'eighteen': [18], 'nineteen': [19], 'twenty': [20], 'thirty': [30],
         'forty': [40], 'fifty': [50], 'sixty': [60], 'seventy': [70], 'eighty': [80], 'ninety': [90], 'hundred': [100], 'thousand': [1000], 'million': [1000000],
         'half': [2, '1/2'], 'halves': [2, '1/2'], 'twice': [2], 'double': [2], 'doubles': [2], 'doubled': [2], 'pair': [2], 'pairs': [2], 'couple': [2], 'both': [2],
         'triple': [3], 'triples': [3], 'tripled': [3], 'thrice': [3], 'third': [3, '1/3'], 'thirds': [3], 'quarter': [4, '1/4', 25], 'quarters': [4, '1/4', 25],
         'fourth': [4, '1/4'], 'fourths': [4], 'fifth': [5, '1/5'], 'fifths': [5], 'tenth': [10, '1/10'], 'dozen': [12], 'dozens': [12], 'percent': [100, '1/100'],
         'dime': [10], 'dimes': [10], 'nickel': [5], 'nickels': [5], 'decade': [10], 'century': [100], 'fortnight': [14]}
RAWNUM = re.compile(r'\d[\d,]*(?:\.\d+)?')
UNANNOTATED = re.compile(r'=\s*\$?\s*\.?\d')


EQ = re.compile(r'(?<![\w.])((?:[\d,]+(?:\.\d+)?)(?:\s*[-+*/]\s*[\d,]+(?:\.\d+)?)+)\s*=\s*\$?([\d,]+(?:\.\d+)?)(?![\d.]*\s*[-+*/x])')


def unseen(text):
    """Values of the numbers in `text` that the rewriter (NUM) does not see, such as "12GB", "65th" or "5x"."""
    spans = [m.span(1) for m in NUM.finditer(text)]
    out = set()
    for m in RAWNUM.finditer(text):
        if not any(a <= m.start() and m.end() <= b for a, b in spans):
            try: out.add(val(m.group(0).rstrip(',')))
            except Exception: pass
    return out


def equations_hold(text):
    """Every plain "a op b = c" line of a solution (annotations removed) must be true; expressions that continue or are
    part of a longer product are skipped."""
    for m in EQ.finditer(text):
        if re.search(r'[-+*/x×]\s*$', text[:m.start()]): continue
        try:
            if ev(m.group(1).replace(',', '')) != val(m.group(2)): return False
        except Exception: continue
    return True


def word_consts(q):
    out = set()
    for w in re.findall(r"[a-z]+", q.lower().replace('%', ' percent ')):
        for x in WORDS.get(w, ()): out.add(Fraction(x))
    return out


def val(s):
    return Fraction(s.replace(',', ''))


def ev(expr):
    if not SAFE.match(expr): return None
    try:
        return Fraction(eval(re.sub(r'(\d+(?:\.\d+)?)', r'Fraction("\1")', expr), {'__builtins__': {}, 'Fraction': Fraction}))
    except Exception:
        return None


def fmt(x, like):
    """Fraction -> text in the style of the original token `like` (thousands separators; decimals only when needed)."""
    if x.denominator == 1: s = f'{x.numerator:,}' if ',' in like else str(x.numerator)
    else:
        f = float(x); s = f'{f:.4f}'.rstrip('0').rstrip('.')
        if Fraction(s) != x: return None                        # not exact in 4 decimals
        if ',' in like:
            i, _, d = s.partition('.'); s = f'{int(i):,}' + ('.' + d if d else '')
    return s


def new_value(v, tok_text, percent, rng):
    if v.denominator != 1:
        d = len(tok_text.split('.')[1]) if '.' in tok_text else 2
        return Fraction(str(round(float(v) * rng.uniform(0.6, 1.6), d)))
    n = v.numerator
    if percent: return Fraction(rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80]))
    if n <= 12: return Fraction(rng.randint(2, 15))
    step = 100 if n % 100 == 0 else 10 if n % 10 == 0 else 5 if n % 5 == 0 else 1
    lo = max(1, int(n * 0.5) // step); hi = max(lo + 1, int(n * 1.7) // step)
    return Fraction(rng.randint(lo, hi) * step)


class Problem:
    def __init__(self, q, ans):
        self.q, self.ans, self.ok = q, ans, False
        if '####' not in ans: return
        body, final = ans.rsplit('####', 1)
        try: self.final = val(final.strip())
        except Exception: return
        self.anns = [(m.group(1), m.group(2)) for m in ANN.finditer(body)]
        if not self.anns: return
        res = []
        for e, v in self.anns:
            x = ev(e)
            try: y = val(v.strip())
            except Exception: return
            if x is None or x != y: return                       # the original chain must verify exactly
            res.append(y)
        if self.final not in res: return
        self.res = res
        qn = [(m.start(1), m.end(1), m.group(1), val(m.group(1))) for m in NUM.finditer(q)]
        cnt = collections.Counter(v for *_, v in qn)
        lits = {val(x) for e, _ in self.anns for x in re.findall(r'\d+(?:\.\d+)?', e)}
        # The chain must be complete: no computation outside an annotation, and every number in an annotation or in the
        # solution text must come from the question, from an earlier result, or be a constant the question names.
        plain = re.sub(r'<<[^<>]*>>\s*\$?[\d,]*\.?\d*', ' ', body)
        if UNANNOTATED.search(plain): return
        qvals = {v for *_, v in qn}; allowed = qvals | set(res) | BASE | word_consts(q)
        if not lits <= allowed: return
        try:
            if not {val(m.group(1)) for m in NUM.finditer(plain)} <= allowed: return
            raw = unseen(q) | unseen(re.sub(r'<<[^<>]*>>', ' ', body))
        except Exception: return
        if any(not re.search(r'[-+*/]', e) for e, _ in self.anns): return               # an annotation that computes nothing, e.g. <<1250=1250>>
        if not equations_hold(re.sub(r'<<[^<>]*>>', '', body).replace('–', '-').replace('×', '*')): return
        frac = lambda s, e: (q[e:e + 1] == '/' and q[e + 1:e + 2].isdigit()) or (s > 0 and q[s - 1] == '/' and q[s - 2:s - 1].isdigit()) or q[e:e + 1] == ':' or (s > 0 and q[s - 1] == ':')
        year = lambda t, v: ',' not in t and v.denominator == 1 and 1900 <= v <= 2100
        self.vars = [(s, e, t, v, q[e:e + 1] == '%' or q[e:e + 8].lstrip().startswith('percent')) for s, e, t, v in qn
                     if v in lits and cnt[v] == 1 and v not in BASE and v not in word_consts(q) and v not in res and v > 1 and not frac(s, e) and not year(t, v)]
        if raw & ({v for *_, v, _ in self.vars} | set(res)): return                  # a number written in a form the rewriter does not see ("5x", "3-day")
        self.fixed = {v for *_, v in qn} - {v for *_, v, _ in self.vars}
        self.consts = lits - {v for *_, v, _ in self.vars} - set(res)
        self.ok = len(self.vars) >= 1

    def variant(self, rng):
        for _ in range(40):
            m = {}
            for s, e, t, v, pc in self.vars:
                nv = new_value(v, t, pc, rng)
                if nv == v or nv in m.values() or nv in self.fixed: break
                m[v] = nv
            else:
                sub = lambda expr: re.sub(r'\d+(?:\.\d+)?', lambda k: str(float(m[Fraction(k.group(0))])) if Fraction(k.group(0)) in m and m[Fraction(k.group(0))].denominator != 1
                                          else (str(m[Fraction(k.group(0))].numerator) if Fraction(k.group(0)) in m else k.group(0)), expr)
                ok = True
                for (e, _), old in zip(self.anns, self.res):
                    x = ev(sub(e))
                    if x is None or x <= 0 or (old.denominator == 1 and x.denominator != 1) or abs(x) > 10 ** 8: ok = False; break
                    if old in m and m[old] != x: ok = False; break         # two different quantities shared one old value
                    m[old] = x
                if not ok: continue
                if any(k in m and m[k] != k for k in self.fixed | self.consts): continue    # a constant would be rewritten
                out = self._rewrite(m)
                if out: return out
        return None

    def _rewrite(self, m):
        def rep(text):
            bad = []
            def one(k):
                v = val(k.group(1))
                if v not in m: return k.group(0)
                s = fmt(m[v], k.group(1))
                if s is None: bad.append(1); return k.group(0)
                return k.group(0).replace(k.group(1), s)
            t = NUM.sub(one, text)
            return None if bad else t
        q = self.q; pieces = []; last = 0
        for s, e, t, v, _ in sorted(self.vars):
            ns = fmt(m[v], t)
            if ns is None: return None
            pieces.append(q[last:s] + ns); last = e
        q2 = ''.join(pieces) + q[last:]
        a2 = rep(self.ans)
        if a2 is None: return None
        body, final = a2.rsplit('####', 1)                             # verify the rewritten text itself
        for e, v in ANN.findall(body):
            x = ev(e)
            try: y = val(v.strip())
            except Exception: return None
            if x is None or x != y: return None
        try:
            if val(final.strip()) != m[self.final] or m[self.final].denominator != 1: return None
        except Exception: return None
        if not equations_hold(re.sub(r'<<[^<>]*>>', '', body).replace('–', '-').replace('×', '*')): return None
        return q2, a2


def gsm_train():
    return [(r['question'], r['answer']) for r in parquet_rows(f'{D.RAW}/gsm8k/main/train*.parquet')]


def cot_text(q, ans):
    final = ans.split('####')[-1].strip()
    para = ' '.join(l.strip() for l in re.sub(r'<<.*?>>', '', ans.split('####')[0]).strip().split('\n') if l.strip())
    return f"Q: {q}\nA: {para} The answer is {final}."


def b_gsmx(a, decon):
    rng = random.Random(1908); probs = [Problem(q, s) for q, s in gsm_train()]
    usable = [p for p in probs if p.ok]
    nat, cot = [], []
    for p in usable[:a.limit or None]:
        seen = set()
        for k in range(a.variants * 3):
            if len(seen) >= a.variants: break
            v = p.variant(rng)
            if not v or v[0] in seen: continue
            seen.add(v[0])
            (nat if len(seen) % 2 else cot).append(f"Question: {v[0]}\nAnswer: {v[1]}" if len(seen) % 2 else cot_text(*v))
    rng.shuffle(nat); rng.shuffle(cot)
    extra = dict(train_problems=len(probs), usable=len(usable), variants_per_problem=a.variants)
    w = D.Writer('gsmx19_native', decon)
    for t in D.grouped(nat, 8): w.add(t)
    w.close(dict(extra, items=len(nat)))
    w = D.Writer('gsmx19_cot', decon)
    for t in D.grouped(cot, 8): w.add(t)
    w.close(dict(extra, items=len(cot)))


def norm_ans(s):
    s = s.strip().rstrip('.').replace(',', '').replace('$', '')
    try: return str(Fraction(s))
    except Exception: return s.lower()


def b_gsmmeta(a, decon):
    gold = {q.strip(): norm_ans(s.split('####')[-1]) for q, s in gsm_train()}
    rows = json.load(open(f'{D.RAW}/metamath/MetaMathQA-395K.json')); rng = random.Random(1909)
    items = []; st = collections.Counter()
    for r in rows[:a.limit or None]:
        if r['type'] not in ('GSM_AnsAug', 'GSM_Rephrased'): continue
        st['seen'] += 1
        g = gold.get(r['original_question'].strip()); m = re.search(r'The answer is:?\s*(.+?)\s*$', r['response'].strip())
        if g is None or not m: st['no_gold_or_answer'] += 1; continue
        if norm_ans(m.group(1)) != g: st['answer_differs'] += 1; continue
        body = re.sub(r'\n?####[^\n]*$', '', r['response'].strip()[:m.start()].strip()).strip()
        if not 40 <= len(body) <= 1500 or '####' in body or '<<' in body: st['length'] += 1; continue
        body = ' '.join(l.strip() for l in body.split('\n') if l.strip())
        items.append(f"Q: {r['query'].strip()}\nA: {body} The answer is {m.group(1).strip().rstrip('.')}.")
    rng.shuffle(items); w = D.Writer('gsmmeta19', decon)
    for t in D.grouped(items, 8): w.add(t)
    w.close(dict(st, items=len(items)))


# ------------------------------------------------------------------ arithmetic
def arith_line(rng):
    k = rng.random()
    if k < 0.2:
        x, y = rng.randint(2, 10 ** rng.randint(2, 6)), rng.randint(2, 10 ** rng.randint(2, 6)); return f'{x} + {y} = {x + y}'
    if k < 0.38:
        x, y = sorted((rng.randint(2, 10 ** rng.randint(2, 6)), rng.randint(2, 10 ** rng.randint(2, 6))), reverse=True); return f'{x} - {y} = {x - y}'
    if k < 0.6:
        x, y = rng.randint(2, 10 ** rng.randint(1, 4)), rng.randint(2, 10 ** rng.randint(1, 3)); return f'{x} * {y} = {x * y}'
    if k < 0.75:
        y, q = rng.randint(2, 10 ** rng.randint(1, 3)), rng.randint(2, 10 ** rng.randint(1, 4)); return f'{y * q} / {y} = {q}'
    if k < 0.83:
        p = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 80]); n = rng.randint(1, 200) * (100 // math.gcd(p, 100)); return f'{p}% of {n} = {p * n // 100}'
    if k < 0.9:
        x, y = Fraction(rng.randint(1, 9999), 100), Fraction(rng.randint(1, 9999), 100); op = rng.choice('+-')
        if op == '-' and y > x: x, y = y, x
        r = x + y if op == '+' else x - y; return f'{float(x):.2f} {op} {float(y):.2f} = {float(r):.2f}'
    if k < 0.95:
        x, y, z = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 20); return rng.choice([f'({x} + {y}) * {z} = {(x + y) * z}', f'{x} + {y} * {z} = {x + y * z}', f'{x} * {z} - {y} = {x * z - y}'])
    x, y = Fraction(rng.randint(1, 11), rng.randint(2, 12)), Fraction(rng.randint(1, 11), rng.randint(2, 12)); r = x + y
    return f'{x.numerator}/{x.denominator} + {y.numerator}/{y.denominator} = {r.numerator}/{r.denominator}' if r.denominator != 1 else f'{x.numerator}/{x.denominator} + {y.numerator}/{y.denominator} = {r.numerator}'


def b_arith(a, decon):
    rng = random.Random(1910); w = D.Writer('arith19', None)
    for i in range(a.limit or 160_000):
        lines = [arith_line(rng) for _ in range(rng.randint(12, 24))]
        if rng.random() < 0.3:
            lines = [f"What is {l.split(' = ')[0]}? {l.split(' = ')[1]}" for l in lines]
        w.add('\n'.join(lines))
    w.close()


# ------------------------------------------------------------------ short verified solutions (NuminaMath-1.5)
def compact(s):
    return re.sub(r'[\s$]|\\boxed|\\left|\\right|\\!|\\,|\;|\\ |\{|\}|dfrac|tfrac', '', s.replace('dfrac', 'frac').replace('tfrac', 'frac'))


def b_mathshort(a, decon):
    rng = random.Random(1911); st = collections.Counter(); items = []
    for i, r in enumerate(parquet_rows(f'{D.RAW}/numina15/data/*.parquet')):
        if a.limit and i >= a.limit: break
        st['seen'] += 1
        p, s, ans = (r['problem'] or '').strip(), (r['solution'] or '').strip(), (r['answer'] or '').strip()
        if r['question_type'] != 'math-word-problem' or r['problem_is_valid'] != 'Yes' or r['solution_is_valid'] != 'Yes': st['type_or_invalid'] += 1; continue
        if ans.lower() in ('', 'proof', 'notfound') or len(ans) > 60: st['no_answer'] += 1; continue
        p = re.sub(r'^\s*(?:(?:Problem|Example|Task|Exercise|Question)\s*\d+[.:]?|\d+[.)]|[IVXL]+\.)\s*', '', p).strip()
        if not (200 <= len(s) <= 1800 and 40 <= len(p) <= 1200): st['length'] += 1; continue
        if r['source'] not in ('orca_math', 'synthetic_math', 'cn_k12', 'olympiads', 'aops_forum', 'cn_contest', 'amc_aime', 'number_theory', 'inequalities'): st['source'] += 1; continue
        if compact(ans) not in compact(s[-400:]): st['answer_not_in_solution'] += 1; continue
        if re.search(r'https?://|\[asy\]|!\[\]\(|\.jpg|\.png|\bFig(ure)?\.? ?\d|[Gg]rading|criteria|\bpoints?\)|Olympiad|\bOM\b|[\u4e00-\u9fff]', p + s): st['links_or_figures'] += 1; continue
        s = re.sub(r'^(Solution|Answer)[.:]?\s*', '', s)
        items.append((p, s, ans))
    rng.shuffle(items); n = len(items) // 2
    w = D.Writer('mathshort19_minerva', decon)
    for t in D.grouped((f"Problem:\n{p}\n\nSolution: {s}\nFinal Answer: The final answer is ${ans.strip('$')}$. I hope it is correct." for p, s, ans in items[:n]), 5):
        w.add(t)
    w.close(dict(st, items=n))
    w = D.Writer('mathshort19_plain', decon)
    for p, s, ans in items[n:]: w.add(f"Problem: {p}\n\nSolution: {s}\n\nAnswer: {ans}")
    w.close(dict(st, items=len(items) - n))


# ------------------------------------------------------------------ 10-option multiple choice (OpenScience)
OPT = re.compile(r'^([A-J])[:.)]\s*(.+)$')
SUBJ = [('biology', r'\b(cell|gene|protein|species|enzyme|dna|organism|evolution|bacteria)\b'), ('chemistry', r'\b(reaction|molecule|compound|acid|ion|solvent|catalyst|bond)\b'),
        ('physics', r'\b(velocity|energy|force|quantum|electron|wavelength|momentum|magnetic|photon)\b'), ('computer science', r'\b(algorithm|program|data structure|compiler|database|software|network protocol|python)\b'),
        ('economics', r'\b(market|inflation|gdp|monetary|fiscal|demand|supply|tariff)\b'), ('history', r'\b(century|war|empire|revolution|treaty|dynasty|colonial)\b'),
        ('law', r'\b(court|statute|contract|plaintiff|defendant|liability|constitutional)\b'), ('psychology', r'\b(cognitive|behavior|therapy|memory|personality|psycholog)\w*\b'),
        ('health', r'\b(patient|disease|clinical|symptom|treatment|diagnos\w*|drug)\b'), ('business', r'\b(company|marketing|management|strategy|investment|supply chain|customer)\b'),
        ('math', r'\b(equation|integral|matrix|theorem|polynomial|probability|derivative)\b'), ('engineering', r'\b(circuit|voltage|beam|thermodynamic|control system|signal|stress)\b'),
        ('philosophy', r'\b(ethic\w*|moral|epistem\w*|metaphys\w*|philosoph\w*)\b')]


def subject_of(q):
    best, n = 'other', 0
    ql = q.lower()
    for s, rx in SUBJ:
        k = len(re.findall(rx, ql))
        if k > n: best, n = s, k
    return best


def parse_os(r):
    lines = r['input'].strip().split('\n'); opts = []
    while lines and (m := OPT.match(lines[-1].strip())): opts.append((m.group(1), m.group(2).strip())); lines.pop()
    opts.reverse()
    if [x for x, _ in opts] != list(L[:len(opts)]) or len(opts) != 10: return None
    q = '\n'.join(lines).strip()
    out = r['output']; tail = out.split('</think>')[-1].strip() if '</think>' in out else ''
    m = re.findall(r'answer is:?\s*\(?\$?\\?(?:boxed\{)?([A-J])\b', tail) or re.findall(r'\\boxed\{([A-J])\}', tail)
    if not q or not m or len(q) > 1500 or any(len(o) > 300 for _, o in opts): return None
    rat = re.sub(r'\s*(Therefore, |Thus, |So,? )?(the )?(final |correct )?answer is:?\s*\(?\$?\\?(?:boxed\{)?[A-J]\b[^\n]*$', '', tail, flags=re.I).strip()
    rat = re.sub(r'\s*\\boxed\{[A-J]\}\s*$', '', rat).strip()
    return q, [o for _, o in opts], m[-1], ' '.join(rat.split())


def b_mcq10(a, decon):
    rng = random.Random(1912); cnt = collections.Counter(); ccnt = collections.Counter(); st = collections.Counter(); mc, cot = [], []
    cap = a.limit or 10 ** 9                       # read the whole file: the CoT layout needs every J-gold item for its letter balance
    with open(f'{D.RAW}/openscience10/OS-Q2.5-72B-10.jsonl') as f:
        for line in f:
            if len(mc) >= cap: break
            st['seen'] += 1
            try: x = parse_os(json.loads(line))
            except Exception: x = None
            if not x: st['unparsed'] += 1; continue
            q, opts, g, rat = x
            body = '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(opts))
            if not re.search(r'\b(all|none|both|neither|any|some) of the (above|options|choices)\b|\b(options?|choices?|both|and|or) \(?[A-J]\)?\b', ' '.join(opts), re.I):
                perm = list(range(10)); rng.shuffle(perm)                       # answer-only layout: options shuffled, gold letter uniform
                o2 = [opts[i] for i in perm]; g2 = L[perm.index(L.index(g))]; cnt[g2] += 1
                mc.append(f"{q}\n" + '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(o2)) + f"\nAnswer: {g2}")
            else: st['order_dependent_options'] += 1
            if 80 <= len(rat) <= 1200 and not re.search(r'</?think>', rat):
                if ccnt[g] > min(ccnt[c] for c in L) + 1500: st['cot_letter_balance'] += 1; continue   # CoT keeps the order: balance by selection
                ccnt[g] += 1
                cot.append((subject_of(q), f"Question:\n{q}\nOptions:\n{body}\nAnswer: Let's think step by step. {rat} The answer is ({g})."))
    rng.shuffle(mc); rng.shuffle(cot)
    w = D.Writer('mcq10_19', decon)
    for t in D.grouped(mc, 6): w.add(t)
    w.close(dict(st, items=len(mc), gold=dict(sorted(cnt.items()))))
    by = collections.defaultdict(list)
    for s, t in cot: by[s].append(t)
    docs = []
    for s, ts in by.items():
        for i in range(0, len(ts), 6):
            docs.append(f'The following are multiple choice questions (with answers) about {s}. Think step by step and then finish your answer with "the answer is (X)" '
                        f'where X is the correct letter choice.\n' + '\n\n'.join(ts[i:i + 6]))
    rng.shuffle(docs); w = D.Writer('mcq10cot_19', decon)
    for t in docs: w.add(t)
    w.close(dict(items=len(cot), gold=dict(sorted(ccnt.items())), subjects={s: len(v) for s, v in by.items()}))


# ------------------------------------------------------------------ textbooks
def b_textbook(a, decon):
    rng = random.Random(1913); w = D.Writer('tbr19', decon); st = collections.Counter()
    def rows():
        for r in parquet_rows(f'{D.RAW}/textbook_reasoning/data/*.parquet'):
            st['seen'] += 1
            q, ans = (r['question'] or '').strip(), (r['answer'] or '').strip()
            ans = re.sub(r"^(Certainly|Sure|Of course|Great question|Okay|Alright|Absolutely)[^\n]*\n+", '', ans).strip()
            if 30 <= len(q) <= 1500 and 80 <= len(ans) <= 3000 and not re.search(r'</?think>', ans): yield f"Question: {q}\nAnswer: {ans}"
            else: st['length'] += 1
    for i, t in enumerate(D.grouped(D.shuffled(rows(), rng), 3)):
        if a.limit and i >= a.limit: break
        w.add(t)
    w.close(dict(st))
    w = D.Writer('textbook19', decon)
    for i, r in enumerate(parquet_rows(f'{D.RAW}/open_text_books/data/*.parquet')):
        if a.limit and i >= a.limit: break
        t = (r['text'] or '').strip()
        if len(t) >= 600 and 'licensed under a Creative Commons' not in t[:300]: w.add(t[:12000])
    w.close()
    w = D.Writer('medtext19', decon)
    for f in sorted(glob.glob(f'{D.RAW}/med_textbooks/chunk/*.jsonl')):
        cur = []
        for line in open(f):
            c = json.loads(line).get('content', '').strip()
            if c: cur.append(c)
            if sum(len(x) for x in cur) >= 4000: w.add('\n'.join(cur)); cur = []
        if cur: w.add('\n'.join(cur))
    w.close()


# ------------------------------------------------------------------ PAQ
TIME_Q = re.compile(r"\b(current|currently|now|right now|latest|newest|next|upcoming|tonight|today|this (year|season|week|month)|so far|still|yet|"
                    r"(is|are|was|were) (playing|hosting|going|coming|starting|running)|going to|will be|will the)\b|"
                    r"^(when (does|do|is|are|will)|what (channel|time|day|network) (is|does|do)|who (is|are) (playing|hosting|in the|on the|the new)|how many (episodes|seasons) (are|is|of))\b")
CUT_Q = re.compile(r"(\b(in|the|of|a|an|to|for|on|at|by|with|was|is|and|or|from|as)|[,;:(])$")


def b_paq(a, decon):
    import gzip, urllib.request
    nq = f'{D.RAW}/paq/NQ-open.test.jsonl'
    if not os.path.exists(nq):
        urllib.request.urlretrieve('https://dl.fbaipublicfiles.com/paq/v1/annotated_datasets/NQ-open.test.jsonl', nq)
    tests = D.test_questions() + [json.loads(l)['question'] for l in open(nq)]
    qd = D.QDecon(tests); rng = random.Random(1914); st = collections.Counter(); seen = set()
    cap = a.limit or a.paq_pairs

    def pairs():
        with gzip.open(f'{D.RAW}/paq/PAQ.metadata.jsonl.gz', 'rt') as f:
            for line in f:
                if st['kept'] >= cap: return
                st['seen'] += 1
                r = json.loads(line); q = r['question'].strip().rstrip('?').strip(); ans = (r.get('answer') or [''])[0].strip()
                if len({x['passage_id'] for x in r['answers']}) < a.paq_passages: st['few_passages'] += 1; continue
                if TIME_Q.search(q.lower()): st['time_dependent'] += 1; continue
                if CUT_Q.search(q.lower()): st['cut_question'] += 1; continue
                if not (20 <= len(q) <= 150) or not (1 <= len(ans) <= 50) or ans.lower() in q.lower() or '\n' in ans: st['shape'] += 1; continue
                k = hash(q.lower())
                if k in seen: st['duplicate'] += 1; continue
                seen.add(k)
                if qd.dup(q): st['near_test_question'] += 1; continue
                st['kept'] += 1; yield q, ans

    def docs():
        cur = []
        for q, ans in D.shuffled(pairs(), rng, 400_000):
            cur.append((q, ans))
            if len(cur) == 16:
                if rng.random() < 0.5: yield '\n\n'.join(f'Q: {q}?\nA: {x}' for q, x in cur)
                else: yield '\n\n'.join(f'Question: {q[0].upper() + q[1:]}?\nAnswer: {x}' for q, x in cur)
                cur = []
    w = D.Writer('paq19', decon)
    for t in docs(): w.add(t)
    w.close(dict(st, test_questions=len(tests)))


BUILD = dict(paq=b_paq, wikilead=b_wikilead, wikisimple=b_wikisimple, zhwiki=b_zhwiki, gsmx=b_gsmx, gsmmeta=b_gsmmeta, arith=b_arith, mathshort=b_mathshort, mcq10=b_mcq10, textbook=b_textbook)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('names'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--variants', type=int, default=40); ap.add_argument('--paq-pairs', type=int, default=24_000_000); ap.add_argument('--paq-passages', type=int, default=3)
    a = ap.parse_args(); decon = D.Decon()
    for n in a.names.split(','):
        print('BUILD19', n, flush=True); BUILD[n](a, decon)
    print('BUILD19_DONE', a.names, flush=True)
