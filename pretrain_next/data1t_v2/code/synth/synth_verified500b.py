#!/usr/bin/env python3
"""Verified synthetic data for the 500B flagship mix (CPU only), in the style of code/synth_ifcons.py.

Every family has
  * a GENERATOR that builds a problem plus a concise, stop-terminated answer (short step lines, no LaTeX,
    last line "The answer is X." / "答案是 X。" / "الجواب هو X."),
  * an INDEPENDENT VERIFIER that re-derives the truth by a different code path (brute force, sympy, executed tests in a
    subprocess, SQL over the re-parsed table, regex over the rendered document ...) and parses the answer TEXT,
  * a difficulty ladder, level 1..5.
Rows that fail the verifier are dropped and counted. Problem phrasing is our own (templates); the 13-gram
decontamination against the eval sets is done later by the builder (build_reels_next.py / build_chat_reel.py).

Families: arith algebra combin numtheory cas code code_completion zebra graph state table longctx ifcons
usage: synth_verified500b.py --selftest
       synth_verified500b.py --out-dir DIR [--families all] [--n 20000] [--procs 48] [--seed 1] [--plain]
              [--ifcons-source text.jsonl ...]
Output: DIR/<family>/part_XXXX.jsonl with rows
  {"messages": [{"role": "user", ...}, {"role": "assistant", ...}], "source": "synv:<family>:<level>", "lang": .., "verified": true}
  or with --plain {"text": "Problem: ...\nSolution: ...", "source": .., "lang": .., "verified": true}; DIR/stats.json.
"""
import argparse, ast, collections, heapq, itertools, json, math, multiprocessing as mp, os, random, re, sqlite3, subprocess, sys, time
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FIN = {'en': 'The answer is {}.', 'zh': '答案是 {}。', 'ar': 'الجواب هو {}.'}
FIN_RE = re.compile(r'(?:The answer is (.+?)\.|答案是 (.+?)。|الجواب هو (.+?)\.)\s*$')


def fin(lang, x):
    return FIN[lang].format(x)


def final_answer(text):
    m = FIN_RE.search(text.strip())
    return None if not m else next(g for g in m.groups() if g is not None).strip()


def ival(s):
    try:
        return int(str(s).replace(',', '').strip())
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------------------- arith
NAMES = {'en': ['Lina', 'Omar', 'Maya', 'Jonas', 'Priya', 'Tom', 'Sara', 'Ken', 'Nadia', 'Leo'],
         'zh': ['小林', '王芳', '李强', '陈静', '张伟', '刘洋', '赵敏', '周杰'],
         'ar': ['أحمد', 'خالد', 'يوسف', 'سامي', 'كريم', 'عمر', 'طارق', 'ماجد']}
ITEMS = {'en': ['stamps', 'marbles', 'books', 'apples', 'pencils', 'cards', 'coins', 'stickers'],
         'zh': [('张', '邮票'), ('颗', '弹珠'), ('本', '书'), ('个', '苹果'), ('支', '铅笔'), ('张', '卡片'), ('枚', '硬币')],
         'ar': ['الطوابع', 'الكتب', 'التفاحات', 'الأقلام', 'البطاقات', 'العملات', 'الكرات']}


def _arith_story(r, lang, level):
    nsteps = {1: 2, 2: 3, 3: r.randint(4, 5), 4: r.randint(6, 7), 5: r.randint(8, 10)}[level]
    ops = ['add', 'sub', 'mul', 'div'] + (['pct'] if level >= 4 else [])
    v = r.randint(5, 30 if level < 3 else 120); expr = str(v); start = v
    steps = []
    for _ in range(nsteps):
        op = r.choice(ops)
        if op == 'add':
            n = r.randint(2, 50); nv = v + n
        elif op == 'sub':
            if v < 3: op = 'add'; n = r.randint(2, 30); nv = v + n
            else: n = r.randint(1, v - 1); nv = v - n
        elif op == 'mul':
            if v > 2000: op = 'sub'; n = r.randint(1, v - 1); nv = v - n
            else: n = r.randint(2, 6 if level < 4 else 9); nv = v * n
        elif op == 'div':
            ds = [d for d in range(2, 10) if v % d == 0]
            if not ds: op = 'add'; n = r.randint(2, 40); nv = v + n
            else: n = r.choice(ds); nv = v // n
        else:  # pct: lose p% where v*p/100 is an integer
            ps = [p for p in (10, 20, 25, 30, 40, 50, 60, 75) if (v * p) % 100 == 0 and v * p // 100 > 0]
            if not ps: op = 'add'; n = r.randint(2, 40); nv = v + n
            else: n = r.choice(ps); nv = v - v * n // 100
        if op == 'add': expr = f'({expr} + {n})'
        elif op == 'sub': expr = f'({expr} - {n})'
        elif op == 'mul': expr = f'({expr} * {n})'
        elif op == 'div': expr = f'({expr} / {n})'
        else: expr = f'({expr} - {expr} * {n} / 100)'
        steps.append((op, n, v, nv)); v = nv
    name = r.choice(NAMES[lang])
    if lang == 'en':
        item = r.choice(ITEMS['en'])
        S = {'add': '{a} buys {n} more.', 'sub': '{a} gives {n} of them to a friend.', 'mul': 'Then the number of {i} {a} has becomes {n} times as large.',
             'div': '{a} shares them equally among {n} boxes and keeps only one box.', 'pct': '{a} sells {n}% of them.'}
        q = f'{name} has {start} {item}. ' + ' '.join(S[o].format(a=name, n=n, i=item) for o, n, _, _ in steps) + f' How many {item} does {name} have now?'
    elif lang == 'zh':
        unit, item = r.choice(ITEMS['zh'])
        S = {'add': '又买了 {n} {u}。', 'sub': '送给朋友 {n} {u}。', 'mul': '然后{i}的数量变成原来的 {n} 倍。',
             'div': '把{i}平均分到 {n} 个盒子里，只留下其中一盒。', 'pct': '卖掉了其中的 {n}%。'}
        q = f'{name}有 {start} {unit}{item}。' + ''.join(S[o].format(n=n, u=unit, i=item) for o, n, _, _ in steps) + f'{name}现在有多少{unit}{item}？'
    else:
        item = r.choice(ITEMS['ar'])
        S = {'add': 'ثم زاد عدد {i} لديه بمقدار {n} بعد أن اشترى المزيد.', 'sub': 'ثم نقص عدد {i} لديه بمقدار {n} بعد أن أهدى بعضها لصديقه.',
             'mul': 'ثم أصبح عدد {i} لديه {n} أضعاف ما كان عليه.', 'div': 'ثم وزّع {i} بالتساوي على {n} صناديق واحتفظ بصندوق واحد فقط.',
             'pct': 'ثم باع {n}% منها.'}
        q = f'عدد {item} لدى {name} هو {start}. ' + ' '.join(S[o].format(n=n, i=item) for o, n, _, _ in steps) + f' كم عدد {item} لدى {name} الآن؟'
    lines = []
    for o, n, a, b in steps:
        if o == 'add': lines.append(f'{a} + {n} = {b}')
        elif o == 'sub': lines.append(f'{a} - {n} = {b}')
        elif o == 'mul': lines.append(f'{a} × {n} = {b}')
        elif o == 'div': lines.append(f'{a} ÷ {n} = {b}')
        else:
            c = a * n // 100; lines.append(f'{n}% × {a} = {c}'); lines.append(f'{a} - {c} = {b}')
    lines.append(fin(lang, v))
    return q, '\n'.join(lines), dict(expr=expr)


class _Eval(ast.NodeVisitor):     # verifier: exact rational evaluation of the expression tree
    def visit_Expression(s, n): return s.visit(n.body)
    def visit_BinOp(s, n):
        a, b = s.visit(n.left), s.visit(n.right)
        return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}.get(type(n.op)) if not isinstance(n.op, ast.Div) else a / b
    def visit_Constant(s, n): return Fraction(n.value)
    def generic_visit(s, n): raise ValueError(type(n).__name__)


STEP = re.compile(r'^(-?\d+)%? ([+\-×÷]) (-?\d+) = (-?\d+)$')


def v_arith(q, a, meta):
    truth = _Eval().visit(ast.parse(meta['expr'], mode='eval'))
    if truth.denominator != 1 or ival(final_answer(a)) != truth:
        return False
    for line in a.split('\n')[:-1]:          # every shown step must be correct arithmetic
        m = STEP.match(line.strip())
        if not m: return False
        x, op, y, z = int(m[1]), m[2], int(m[3]), int(m[4])
        if line.strip().split()[0].endswith('%'): x, y = y, x; ok = x * Fraction(y, 100) == z and op == '×'
        else: ok = {'+': x + y, '-': x - y, '×': x * y, '÷': Fraction(x, y)}[op] == z
        if not ok: return False
    return True


# -------------------------------------------------------------------------------------------------------------- algebra
def lin(coefs, vs, const=None):
    """Pretty linear/polynomial side: [3, -1], ['x', 'y'] -> '3x - y'."""
    out = ''
    for c, v in zip(coefs, vs):
        if c == 0: continue
        mag = '' if abs(c) == 1 and v else str(abs(c))
        sgn = ('-' if c < 0 else '') if not out else (' - ' if c < 0 else ' + ')
        out += sgn + mag + v
    if const:
        out += (' - ' if const < 0 else ' + ') + str(abs(const)) if out else str(const)
    return out or '0'


def _det(M):
    if len(M) == 1: return M[0][0]
    return sum((-1) ** j * M[0][j] * _det([row[:j] + row[j + 1:] for row in M[1:]]) for j in range(len(M)))


OR = {'en': ' or ', 'zh': ' 或 ', 'ar': ' أو '}


def g_algebra(r, lang, level):
    if level == 1:
        s = r.randint(-12, 12); a = r.choice([k for k in range(-9, 10) if k not in (0, 1)]); b = r.choice([k for k in range(-20, 21) if k])
        eq = f'{lin([a], ["x"], b)} = {a * s + b}'; ans = str(s)
        steps = [f'{lin([a], ["x"])} = {a * s + b} - ({b}) = {a * s}', f'x = {a * s} ÷ ({a}) = {s}']
    elif level in (2, 4):
        vs = ['x', 'y'] if level == 2 else ['x', 'y', 'z']
        sol = [r.randint(-9, 9) for _ in vs]
        while True:
            M = [[r.randint(-5, 5) for _ in vs] for _ in vs]
            D = _det(M)
            if D != 0 and all(any(row) for row in M): break
        rhs = [sum(c * x for c, x in zip(row, sol)) for row in M]
        eq = '; '.join(f'{lin(row, vs)} = {b}' for row, b in zip(M, rhs)); ans = ', '.join(f'{v} = {x}' for v, x in zip(vs, sol))
        steps = [f'D = {D}']                     # Cramer's rule
        for k, v in enumerate(vs):
            Dk = _det([row[:k] + [b] + row[k + 1:] for row, b in zip(M, rhs)])
            steps.append(f'D{v} = {Dk}, {v} = {Dk} ÷ {D} = {Dk // D}')
    elif level == 3:
        p, q_ = r.randint(-9, 9), r.randint(-9, 9)
        while q_ == p: q_ = r.randint(-9, 9)
        lo, hi = sorted((p, q_))
        eq = f'{lin([1, -(p + q_)], ["x^2", "x"], p * q_)} = 0'
        fac = lambda k: 'x' if k == 0 else (f'(x - {k})' if k > 0 else f'(x + {-k})')
        ans = f'x = {lo}{OR[lang]}x = {hi}'
        steps = [f'{fac(lo)}{fac(hi)} = 0']
    else:
        s = r.randint(-8, 8); k = r.randint(1, 6)
        while s + k == 0: s = r.randint(-8, 8)
        c = r.randint(-9, 9)
        while c == k: c = r.randint(-9, 9)
        num, den = s + c, s + k
        g = math.gcd(num, den) or 1; nn, dd = num // g, den // g
        if dd < 0: nn, dd = -nn, -dd
        rhs = str(nn) if dd == 1 else f'{nn}/{dd}'
        eq = f'({lin([1], ["x"], c)})/({lin([1], ["x"], k)}) = {rhs}'; ans = str(s)
        steps = [f'{"" if dd == 1 else dd}({lin([1], ["x"], c)}) = {nn}({lin([1], ["x"], k)})', f'{lin([dd - nn], ["x"])} = {nn * k - dd * c}', f'x = {s}']
    q = {'en': f'Solve: {eq}', 'zh': f'解方程：{eq}', 'ar': f'حل المعادلة: {eq}'}[lang]
    return q, '\n'.join(steps + [fin(lang, ans)]), dict(eq=eq, level=level)


def _sym(text):
    import sympy as sp
    t = text.replace('^', '**')
    t = re.sub(r'(\d)\s*([a-z(])', r'\1*\2', t); t = re.sub(r'\)\s*\(', ')*(', t)
    return sp.sympify(t)


def v_algebra(q, a, meta):       # sympy.solve on the equation text re-parsed from meta (implicit multiplication restored)
    import sympy as sp
    x = sp.Symbol('x')
    ans = final_answer(a)
    if ans is None: return False
    eqs = []
    for e in meta['eq'].split(';'):
        l, rr = e.split('=')
        eqs.append(_sym(l) - _sym(rr))
    vars_ = sorted(set().union(*[e.free_symbols for e in eqs]), key=str)
    sols = sp.solve(eqs, vars_, dict=True)
    if meta['level'] == 3:
        got = sorted(int(t) for t in re.findall(r'x = (-?\d+)', ans))
        return got == sorted(int(s[x]) for s in sols) and len(got) == 2
    if len(sols) != 1: return False
    got = dict(re.findall(r'([xyz]) = (-?\d+)', ans)) if '=' in ans else {'x': ans}
    try:
        return all(int(got[str(v)]) == sols[0][v] for v in vars_) and len(got) == len(vars_)
    except Exception:
        return False


# --------------------------------------------------------------------------------------------------- combinatorics
def g_combin(r, lang, level):
    kind = r.choice(['subset_sum', 'arrange', 'lattice', 'incl_excl', 'committee'])
    if kind == 'subset_sum':
        n = 5 + 2 * level; k = r.randint(2, min(5, n - 1)); m = r.randint(2, 7)
        dp = [[0] * m for _ in range(k + 1)]; dp[0][0] = 1          # generator: DP over (size, residue)
        for v in range(1, n + 1):
            for j in range(k, 0, -1):
                for res in range(m): dp[j][(res + v) % m] += dp[j - 1][res]
        ansv = dp[k][0]
        q = {'en': f'How many {k}-element subsets of {{1, 2, ..., {n}}} have a sum divisible by {m}?',
             'zh': f'集合 {{1, 2, ..., {n}}} 中有多少个 {k} 元子集的元素和能被 {m} 整除？',
             'ar': f'كم عدد المجموعات الجزئية ذات {k} عناصر من المجموعة {{1, 2, ..., {n}}} التي يقبل مجموع عناصرها القسمة على {m}؟'}[lang]
        steps = [f'dp[size][sum mod {m}], size 0..{k}, numbers 1..{n}', f'dp[{k}][0] = {ansv}']
        meta = dict(kind=kind, n=n, k=k, m=m)
    elif kind == 'arrange':
        L = 3 + level if level < 5 else 8
        word = ''.join(r.choice('AABBCDEE') for _ in range(L)); cnt = collections.Counter(word)
        ansv = math.factorial(L)
        for c in cnt.values(): ansv //= math.factorial(c)
        rep = ' · '.join(f'{c}!' for c in sorted(cnt.values(), reverse=True) if c > 1) or '1'
        q = {'en': f'How many different strings can be made by rearranging all the letters of {word}?',
             'zh': f'把 {word} 的所有字母重新排列，能得到多少个不同的字符串？',
             'ar': f'كم سلسلة مختلفة يمكن تكوينها بإعادة ترتيب جميع حروف {word}؟'}[lang]
        steps = [f'{L}! ÷ ({rep}) = {ansv}']
        meta = dict(kind=kind, word=word)
    elif kind == 'lattice':
        a, b = r.randint(2, 3 + level), r.randint(2, 3 + level)
        bx, by = r.randint(0, a), r.randint(0, b)
        while (bx, by) in ((0, 0), (a, b)): bx, by = r.randint(0, a), r.randint(0, b)
        tot = math.comb(a + b, a); through = math.comb(bx + by, bx) * math.comb(a - bx + b - by, a - bx); ansv = tot - through
        q = {'en': f'A path goes from (0, 0) to ({a}, {b}) using unit steps right or up. How many such paths avoid the point ({bx}, {by})?',
             'zh': f'从 (0, 0) 走到 ({a}, {b})，每步向右或向上走一格。不经过点 ({bx}, {by}) 的路径有多少条？',
             'ar': f'يسير مسار من (0, 0) إلى ({a}, {b}) بخطوات وحدة إلى اليمين أو إلى الأعلى. كم مسارًا لا يمر بالنقطة ({bx}, {by})؟'}[lang]
        steps = [f'All paths: C({a + b}, {a}) = {tot}', f'Through ({bx}, {by}): C({bx + by}, {bx}) × C({a - bx + b - by}, {a - bx}) = {through}', f'{tot} - {through} = {ansv}']
        meta = dict(kind=kind, a=a, b=b, bx=bx, by=by)
    elif kind == 'incl_excl':
        N = r.choice([100, 200, 500, 1000, 2000][:level + 0] or [100]) if level > 1 else 100
        p, s = r.sample([2, 3, 5, 7, 11], 2); c = r.choice([t for t in (4, 6, 9, 10, 13) if t not in (p, s)])
        f = lambda d: N // d
        L = lambda u, v: u * v // math.gcd(u, v)
        aob = f(p) + f(s) - f(L(p, s))
        aobc = f(L(p, c)) + f(L(s, c)) - f(L(L(p, s), c))
        ansv = aob - aobc
        q = {'en': f'How many integers from 1 to {N} are divisible by {p} or {s} but not by {c}?',
             'zh': f'1 到 {N} 中有多少个整数能被 {p} 或 {s} 整除，但不能被 {c} 整除？',
             'ar': f'كم عددًا صحيحًا من 1 إلى {N} يقبل القسمة على {p} أو {s} ولا يقبل القسمة على {c}؟'}[lang]
        steps = [f'Divisible by {p} or {s}: {f(p)} + {f(s)} - {f(L(p, s))} = {aob}', f'Of these, divisible by {c}: {f(L(p, c))} + {f(L(s, c))} - {f(L(L(p, s), c))} = {aobc}', f'{aob} - {aobc} = {ansv}']
        meta = dict(kind=kind, N=N, p=p, s=s, c=c)
    else:
        m_, w_ = r.randint(3, 4 + level), r.randint(2, 3 + level); k = r.randint(2, min(5, m_ + w_ - 1))
        tot = math.comb(m_ + w_, k); none = math.comb(m_, k); ansv = tot - none
        q = {'en': f'A club has {m_} men and {w_} women. In how many ways can a committee of {k} be chosen with at least one woman?',
             'zh': f'一个俱乐部有 {m_} 名男性和 {w_} 名女性。选出 {k} 人的委员会且至少有一名女性，有多少种选法？',
             'ar': f'في نادٍ {m_} رجال و{w_} نساء. بكم طريقة يمكن اختيار لجنة من {k} أشخاص تضم امرأة واحدة على الأقل؟'}[lang]
        steps = [f'C({m_ + w_}, {k}) - C({m_}, {k}) = {tot} - {none} = {ansv}']
        meta = dict(kind=kind, m=m_, w=w_, k=k)
    return q, '\n'.join(steps + [fin(lang, ansv)]), meta


def v_combin(q, a, meta):      # brute force enumeration
    got = ival(final_answer(a)); k = meta['kind']
    if k == 'subset_sum':
        t = sum(1 for c in itertools.combinations(range(1, meta['n'] + 1), meta['k']) if sum(c) % meta['m'] == 0)
    elif k == 'arrange':
        t = len(set(itertools.permutations(meta['word'])))
    elif k == 'lattice':
        A, B, blk = meta['a'], meta['b'], (meta['bx'], meta['by'])
        def walk(x, y):
            if (x, y) == blk: return 0
            if (x, y) == (A, B): return 1
            return (walk(x + 1, y) if x < A else 0) + (walk(x, y + 1) if y < B else 0)
        t = walk(0, 0)
    elif k == 'incl_excl':
        t = sum(1 for i in range(1, meta['N'] + 1) if (i % meta['p'] == 0 or i % meta['s'] == 0) and i % meta['c'])
    else:
        people = ['m'] * meta['m'] + ['w'] * meta['w']
        t = sum(1 for c in itertools.combinations(range(len(people)), meta['k']) if any(people[i] == 'w' for i in c))
    return got == t


# ---------------------------------------------------------------------------------------------------- number theory
def _factor(n):
    f, d = {}, 2
    while d * d <= n:
        while n % d == 0: f[d] = f.get(d, 0) + 1; n //= d
        d += 1
    if n > 1: f[n] = f.get(n, 0) + 1
    return f


def g_numtheory(r, lang, level):
    kind = r.choice(['divisors', 'modpow', 'crt', 'gcdlcm'])
    if kind == 'divisors':
        N = r.randint(10 ** (level), 10 ** (level + 1) // 2) if level < 5 else r.randint(10 ** 5, 10 ** 6)
        f = _factor(N); ansv = math.prod(e + 1 for e in f.values())
        fs = ' · '.join(f'{p}^{e}' if e > 1 else str(p) for p, e in sorted(f.items()))
        q = {'en': f'How many positive divisors does {N} have?', 'zh': f'{N} 有多少个正因数？', 'ar': f'كم عدد القواسم الموجبة للعدد {N}؟'}[lang]
        steps = [f'{N} = {fs}', ' × '.join(f'({e} + 1)' for _, e in sorted(f.items())) + f' = {ansv}']
        meta = dict(kind=kind, N=N)
    elif kind == 'modpow':
        a, b, m = r.randint(2, 50), r.randint(5, 10 ** (level + 1)), r.choice([7, 9, 10, 11, 13, 100, 1000, 17, 19][:3 + level])
        ansv = pow(a, b, m)
        q = {'en': f'What is the remainder when {a}^{b} is divided by {m}?', 'zh': f'{a}^{b} 除以 {m} 的余数是多少？',
             'ar': f'ما باقي قسمة {a}^{b} على {m}؟'}[lang]
        # short derivation: cycle of powers
        cyc, seen, v = [], {}, 1
        for i in range(1, 400):
            v = v * a % m
            if v in seen: break
            seen[v] = i; cyc.append(v)
        steps = [f'Powers of {a} mod {m}: ' + ', '.join(map(str, cyc[:12])) + (' ...' if len(cyc) > 12 else ''), f'{a}^{b} mod {m} = {ansv}']
        meta = dict(kind=kind, a=a, b=b, m=m)
    elif kind == 'crt':
        mods = r.sample([3, 4, 5, 7, 9, 11, 13], 2 if level < 4 else 3)
        while any(math.gcd(u, v) > 1 for u, v in itertools.combinations(mods, 2)):
            mods = r.sample([3, 4, 5, 7, 9, 11, 13], 2 if level < 4 else 3)
        res = [r.randint(0, m - 1) for m in mods]
        M = math.prod(mods); x = 0
        for ri, mi in zip(res, mods):
            Mi = M // mi; x += ri * Mi * pow(Mi, -1, mi)
        ansv = x % M or M
        conds = ', '.join(f'x ≡ {ri} (mod {mi})' for ri, mi in zip(res, mods))
        q = {'en': f'Find the smallest positive integer x with {conds}.', 'zh': f'求满足 {conds} 的最小正整数 x。',
             'ar': f'أوجد أصغر عدد صحيح موجب x يحقق {conds}.'}[lang]
        steps = [f'The moduli are pairwise coprime, so x is unique mod {M}.', f'x = {ansv}']
        meta = dict(kind=kind, mods=mods, res=res)
    else:
        g = r.randint(2, 12 * level); u, v = r.sample(range(2, 10 + 5 * level), 2)
        while math.gcd(u, v) != 1: u, v = r.sample(range(2, 10 + 5 * level), 2)
        A, B = g * u, g * v; ansv = A * B // g
        q = {'en': f'What is the least common multiple of {A} and {B}?', 'zh': f'{A} 和 {B} 的最小公倍数是多少？',
             'ar': f'ما المضاعف المشترك الأصغر للعددين {A} و{B}؟'}[lang]
        steps = [f'gcd({A}, {B}) = {g}', f'lcm = {A} × {B} ÷ {g} = {ansv}']
        meta = dict(kind=kind, A=A, B=B)
    return q, '\n'.join(steps + [fin(lang, ansv)]), meta


def v_numtheory(q, a, meta):
    got = ival(final_answer(a)); k = meta['kind']
    if k == 'divisors':
        N = meta['N']; t = 0; i = 1
        while i * i <= N:
            if N % i == 0: t += 1 if i * i == N else 2
            i += 1
    elif k == 'modpow':
        t = 1
        for _ in range(meta['b']): t = t * meta['a'] % meta['m']
    elif k == 'crt':
        t = next(x for x in range(1, math.prod(meta['mods']) + 1) if all(x % m == rr for m, rr in zip(meta['mods'], meta['res'])))
    else:
        t = next(x for x in range(max(meta['A'], meta['B']), meta['A'] * meta['B'] + 1) if x % meta['A'] == 0 and x % meta['B'] == 0)
    return got == t


# ---------------------------------------------------------------------------------------------------------- CAS (sympy)
def _poly(r, sp, x, deg, coef=6):
    return sum(r.randint(-coef, coef) * x ** i for i in range(deg + 1)) + x ** deg


def _s(e):
    return str(e).replace('**', '^')


def g_cas(r, lang, level):
    import sympy as sp
    x = sp.Symbol('x')
    kind = r.choice(['expand', 'factor', 'diff', 'integrate', 'solve'])
    if kind == 'expand':
        fs = [x + r.randint(-6, 6) for _ in range(1 + level)]
        if level >= 3: fs[0] = r.randint(2, 4) * x + r.randint(-5, 5)
        e = sp.Mul(*fs); res = sp.expand(e)
        task = {'en': f'Expand {_s(e)}.', 'zh': f'展开 {_s(e)}。', 'ar': f'انشر المقدار {_s(e)}.'}[lang]
    elif kind == 'factor':
        roots = [r.randint(-7, 7) for _ in range(1 + min(level, 4))]
        e = sp.expand(sp.Mul(*[x - k for k in roots]) * (r.randint(1, 3) if level >= 4 else 1)); res = sp.factor(e)
        task = {'en': f'Factor {_s(e)}.', 'zh': f'因式分解 {_s(e)}。', 'ar': f'حلّل المقدار {_s(e)}.'}[lang]
    elif kind == 'diff':
        base = [_poly(r, sp, x, level + 1), sp.sin(r.randint(1, 4) * x) * x ** r.randint(1, 2), sp.exp(r.randint(1, 3) * x) * (x + r.randint(-3, 3)),
                sp.log(x ** 2 + r.randint(1, 5)), (x ** 2 + 1) / (x + r.randint(2, 5))]
        e = r.choice(base[:max(1, level)]); res = sp.simplify(sp.diff(e, x))
        task = {'en': f'Differentiate f(x) = {_s(e)} with respect to x.', 'zh': f'求 f(x) = {_s(e)} 对 x 的导数。', 'ar': f'أوجد مشتقة f(x) = {_s(e)} بالنسبة إلى x.'}[lang]
    elif kind == 'integrate':
        base = [_poly(r, sp, x, level + 1), x * sp.cos(r.randint(1, 3) * x), x * sp.exp(r.randint(1, 3) * x), 2 * x / (x ** 2 + r.randint(1, 6)),
                sp.sin(x) ** 2]
        e = r.choice(base[:max(1, level)]); res = sp.integrate(e, x)
        task = {'en': f'Find an antiderivative of {_s(e)} (omit the constant).', 'zh': f'求 {_s(e)} 的一个原函数（省略常数）。',
                'ar': f'أوجد دالة أصلية للدالة {_s(e)} (بدون الثابت).'}[lang]
    else:
        roots = sorted(set(r.randint(-8, 8) for _ in range(min(level, 3) + 1)))
        e = sp.expand(sp.Mul(*[x - k for k in roots])); res = ', '.join(map(str, roots))
        task = {'en': f'Find all real roots of {_s(e)} = 0. List them in increasing order.', 'zh': f'求 {_s(e)} = 0 的所有实根，按从小到大列出。',
                'ar': f'أوجد جميع الجذور الحقيقية للمعادلة {_s(e)} = 0 مرتبة تصاعديًا.'}[lang]
        return task, fin(lang, res), dict(kind=kind, e=str(e))
    return task, fin(lang, _s(res)), dict(kind=kind, e=str(e))


def v_cas(q, a, meta):
    import sympy as sp
    x = sp.Symbol('x'); ans = final_answer(a)
    if ans is None: return False
    e = sp.sympify(meta['e']); k = meta['kind']
    if k == 'solve':
        try: got = [sp.Integer(t) for t in ans.split(',')]
        except Exception: return False
        real = sorted(set(sp.Integer(t) for t in sp.real_roots(sp.Poly(e, x))))
        return got == real
    try: y = sp.sympify(ans.replace('^', '**'))
    except Exception: return False
    pts = [Fraction(3, 7), Fraction(11, 5), Fraction(-5, 3), Fraction(13, 4)]
    def num(expr, p): return complex(expr.subs(x, sp.Rational(p.numerator, p.denominator)).evalf(30))
    if k in ('expand', 'factor'):
        if any(abs(num(y, p) - num(e, p)) > 1e-9 * (1 + abs(num(e, p))) for p in pts): return False
        if k == 'expand': return y == sp.expand(y) and not isinstance(y, sp.Mul)
        return len([f for f, _ in sp.factor_list(y)[1]]) >= 2 or sp.factor_list(y)[1][0][1] > 1
    if k == 'diff':      # numeric central difference, independent of sympy.diff
        h = 1e-6
        for p in pts:
            p = float(p)
            fd = (complex(e.subs(x, p + h).evalf(30)) - complex(e.subs(x, p - h).evalf(30))) / (2 * h)
            if abs(fd - complex(y.subs(x, p).evalf(30))) > 1e-4 * (1 + abs(fd)): return False
        return True
    return sp.simplify(sp.diff(y, x) - e) == 0       # integrate: derivative of the answer is the integrand


# -------------------------------------------------------------------------------------------------------------- code
# Each task: (level, name, signature args, doc template, reference body, oracle (independent implementation), input generator)
def _code_tasks():
    T = []
    def add(level, name, args, doc, body, oracle, gen):
        T.append(dict(level=level, name=name, args=args, doc=doc, body=body, oracle=oracle, gen=gen))
    add(1, 'sum_multiples', 'nums, k', 'Return the sum of the numbers in nums that are divisible by k.',
        'return sum(x for x in nums if x % k == 0)',
        lambda nums, k: _sum_div(nums, k),
        lambda r: ([r.randint(-50, 50) for _ in range(r.randint(0, 12))], r.randint(2, 9)))
    add(1, 'count_vowels', 's', 'Return how many characters of s are vowels (a, e, i, o, u, either case).',
        "return sum(1 for c in s.lower() if c in 'aeiou')",
        lambda s: len(re.findall(r'[aeiouAEIOU]', s)),
        lambda r: (''.join(r.choice('abcdeIOUxyz ') for _ in range(r.randint(0, 25))),))
    add(1, 'dedupe', 'items', 'Return a list of the items in their original order with later duplicates removed.',
        'seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out',
        lambda items: list(dict.fromkeys(items)),
        lambda r: ([r.randint(0, 6) for _ in range(r.randint(0, 15))],))
    add(1, 'second_largest', 'nums', 'Return the second largest distinct value in nums, or None if there is none.',
        'vals = sorted(set(nums))\n    return vals[-2] if len(vals) >= 2 else None',
        lambda nums: (lambda s: None if len(s) < 2 else max(v for v in s if v != max(s)))(set(nums)),
        lambda r: ([r.randint(-9, 9) for _ in range(r.randint(0, 8))],))
    add(2, 'rotate_right', 'items, k', 'Return a new list with items rotated to the right by k positions.',
        'if not items:\n        return []\n    k %= len(items)\n    return items[-k:] + items[:-k] if k else list(items)',
        lambda items, k: [items[(i - k) % len(items)] for i in range(len(items))] if items else [],
        lambda r: ([r.randint(0, 9) for _ in range(r.randint(0, 9))], r.randint(0, 20)))
    add(2, 'rle_encode', 's', 'Run-length encode s: each run of a character c of length n becomes c followed by n, e.g. "aaab" -> "a3b1".',
        "out = []\n    i = 0\n    while i < len(s):\n        j = i\n        while j < len(s) and s[j] == s[i]:\n            j += 1\n        out.append(s[i] + str(j - i))\n        i = j\n    return ''.join(out)",
        lambda s: ''.join(m.group(1) + str(len(m.group(0))) for m in re.finditer(r'(.)\1*', s, re.S)),
        lambda r: (''.join(r.choice('aab c') for _ in range(r.randint(0, 20))),))
    add(2, 'caesar', 's, k', 'Shift every ASCII letter of s forward by k places in the alphabet (wrapping, keeping case); other characters stay.',
        "def sh(c):\n        if 'a' <= c <= 'z':\n            return chr((ord(c) - 97 + k) % 26 + 97)\n        if 'A' <= c <= 'Z':\n            return chr((ord(c) - 65 + k) % 26 + 65)\n        return c\n    return ''.join(sh(c) for c in s)",
        lambda s, k: s.translate(str.maketrans('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ',
                                               ''.join(chr(97 + (i + k) % 26) for i in range(26)) + ''.join(chr(65 + (i + k) % 26) for i in range(26)))),
        lambda r: (''.join(r.choice('abcxyzXYZ !,') for _ in range(r.randint(0, 20))), r.randint(-30, 30)))
    add(2, 'roman_to_int', 's', 'Convert the Roman numeral s (1 to 3999) to an integer.',
        "v = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n    total = 0\n    for a, b in zip(s, s[1:] + ' '):\n        total += -v[a] if b != ' ' and v[a] < v[b] else v[a]\n    return total",
        None, lambda r: (r.randint(1, 3999),))
    add(2, 'common_prefix', 'words', 'Return the longest common prefix of the strings in words ("" for an empty list).',
        "if not words:\n        return ''\n    p = words[0]\n    for w in words[1:]:\n        while not w.startswith(p):\n            p = p[:-1]\n    return p",
        lambda words: os.path.commonprefix(words) if words else '',
        lambda r: ([r.choice(['inter', 'inte', 'in']) + ''.join(r.choice('abn') for _ in range(r.randint(0, 4))) for _ in range(r.randint(0, 5))],))
    add(3, 'balanced', 's', 'Return True if the brackets (), [] and {} in s are balanced and properly nested; ignore other characters.',
        "pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for c in s:\n        if c in '([{':\n            stack.append(c)\n        elif c in pairs:\n            if not stack or stack.pop() != pairs[c]:\n                return False\n    return not stack",
        lambda s: _balanced_oracle(s),
        lambda r: (''.join(r.choice('()[]{}a') for _ in range(r.randint(0, 14))),))
    add(3, 'fib_mod', 'n, m', 'Return the n-th Fibonacci number modulo m, with fib(0) = 0 and fib(1) = 1.',
        'a, b = 0, 1\n    for _ in range(n):\n        a, b = b, (a + b) % m\n    return a % m',
        lambda n, m: _fib_doubling(n, m),
        lambda r: (r.randint(0, 300), r.randint(2, 1000)))
    add(3, 'prime_factors', 'n', 'Return the prime factors of n (n >= 2) in non-decreasing order, with multiplicity.',
        'out = []\n    d = 2\n    while d * d <= n:\n        while n % d == 0:\n            out.append(d)\n            n //= d\n        d += 1\n    if n > 1:\n        out.append(n)\n    return out',
        lambda n: [p for p in range(2, n + 1) if all(p % q for q in range(2, int(p ** 0.5) + 1)) for _ in range(_mult(n, p))],
        lambda r: (r.randint(2, 3000),))
    add(3, 'max_subarray', 'nums', 'Return the largest sum of a non-empty contiguous sub-list of nums.',
        'best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best',
        lambda nums: max(sum(nums[i:j]) for i in range(len(nums)) for j in range(i + 1, len(nums) + 1)),
        lambda r: ([r.randint(-20, 20) for _ in range(r.randint(1, 12))],))
    add(3, 'is_ipv4', 's', 'Return True if s is a valid dotted IPv4 address: four decimal parts 0-255 without leading zeros.',
        "parts = s.split('.')\n    if len(parts) != 4:\n        return False\n    for p in parts:\n        if not p.isdigit() or (len(p) > 1 and p[0] == '0') or int(p) > 255:\n            return False\n    return True",
        lambda s: bool(re.fullmatch(r'((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)', s)),
        lambda r: ('.'.join(r.choice(['0', '1', '01', '255', '256', '99', '7', 'a', '']) for _ in range(r.choice([3, 4, 4, 4, 5]))),))
    add(4, 'merge_intervals', 'intervals', 'Merge overlapping closed intervals [a, b] and return them sorted by start.',
        'out = []\n    for a, b in sorted(intervals):\n        if out and a <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n        else:\n            out.append([a, b])\n    return out',
        lambda iv: _merge_oracle(iv),
        lambda r: ([sorted([r.randint(0, 30), r.randint(0, 30)]) for _ in range(r.randint(0, 7))],))
    add(4, 'lis_length', 'nums', 'Return the length of the longest strictly increasing subsequence of nums.',
        'import bisect\n    tails = []\n    for x in nums:\n        i = bisect.bisect_left(tails, x)\n        if i == len(tails):\n            tails.append(x)\n        else:\n            tails[i] = x\n    return len(tails)',
        lambda nums: max([0] + [len(c) for k in range(1, len(nums) + 1) for c in itertools.combinations(nums, k) if all(a < b for a, b in zip(c, c[1:]))]),
        lambda r: ([r.randint(0, 9) for _ in range(r.randint(0, 9))],))
    add(4, 'count_islands', 'grid', 'grid is a list of strings of "#" (land) and "." (water). Return the number of islands (4-connected land regions).',
        "seen = set()\n    n = 0\n    for i, row in enumerate(grid):\n        for j, c in enumerate(row):\n            if c == '#' and (i, j) not in seen:\n                n += 1\n                stack = [(i, j)]\n                seen.add((i, j))\n                while stack:\n                    a, b = stack.pop()\n                    for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):\n                        if 0 <= x < len(grid) and 0 <= y < len(grid[x]) and grid[x][y] == '#' and (x, y) not in seen:\n                            seen.add((x, y))\n                            stack.append((x, y))\n    return n",
        lambda grid: _islands_uf(grid),
        lambda r: ((lambda h, w: [''.join(r.choice('#..') for _ in range(w)) for _ in range(h)])(r.randint(1, 7), r.randint(1, 7)),))
    add(4, 'top_words', 'text, k', 'Return the k most frequent lowercase words of text (words are runs of letters), ties broken alphabetically.',
        "import collections, re\n    c = collections.Counter(re.findall(r'[a-z]+', text.lower()))\n    return [w for w, _ in sorted(c.items(), key=lambda t: (-t[1], t[0]))[:k]]",
        lambda text, k: sorted(set(re.findall(r'[a-z]+', text.lower())), key=lambda w: (-re.findall(r'[a-z]+', text.lower()).count(w), w))[:k],
        lambda r: (' '.join(r.choice(['the', 'cat', 'Dog', 'a', 'sat', 'mat', 'on']) for _ in range(r.randint(0, 20))), r.randint(1, 4)))
    add(5, 'edit_distance', 'a, b', 'Return the Levenshtein edit distance between strings a and b.',
        'prev = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        cur = [i]\n        for j, cb in enumerate(b, 1):\n            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))\n        prev = cur\n    return prev[-1]',
        lambda a, b: _lev_rec(a, b),
        lambda r: (''.join(r.choice('abc') for _ in range(r.randint(0, 6))), ''.join(r.choice('abc') for _ in range(r.randint(0, 6)))))
    add(5, 'spiral', 'matrix', 'Return the elements of the rectangular matrix (list of rows) in clockwise spiral order starting top-left.',
        'out = []\n    m = [list(r) for r in matrix]\n    while m:\n        out += m.pop(0)\n        m = [list(r) for r in zip(*m)][::-1]\n    return out',
        lambda matrix: _spiral_walk(matrix),
        lambda r: ((lambda h, w: [[r.randint(0, 9) for _ in range(w)] for _ in range(h)])(r.randint(1, 5), r.randint(1, 5)),))
    add(5, 'coin_ways', 'coins, total', 'Return the number of ways to make total from unlimited coins of the given distinct values (order does not matter).',
        'ways = [1] + [0] * total\n    for c in coins:\n        for v in range(c, total + 1):\n            ways[v] += ways[v - c]\n    return ways[total]',
        lambda coins, total: _coin_rec(tuple(sorted(coins)), total),
        lambda r: (sorted(r.sample([1, 2, 3, 5, 7, 10], r.randint(1, 4))), r.randint(0, 30)))
    return T


def _sum_div(nums, k):
    t = 0
    for x in nums:
        if x - (x // k) * k == 0: t += x
    return t


def _balanced_oracle(s):          # repeatedly delete innermost pairs
    t = re.sub(r'[^()\[\]{}]', '', s)
    while True:
        u = t.replace('()', '').replace('[]', '').replace('{}', '')
        if u == t: return t == ''
        t = u


def _fib_doubling(n, m):
    def fd(k):
        if k == 0: return (0, 1)
        a, b = fd(k // 2); c = a * (2 * b - a); d = a * a + b * b
        return (d, c + d) if k % 2 else (c, d)
    return fd(n)[0] % m


def _mult(n, p):
    k = 0
    while n % p == 0: n //= p; k += 1
    return k


def _merge_oracle(iv):
    pts = sorted(set(x for a, b in iv for x in (a, b)))
    cover = [any(a <= x <= b for a, b in iv) for x in pts]
    # walk points; consecutive covered points are in one interval if some interval spans both
    out = []
    for i, x in enumerate(pts):
        if not cover[i]: continue
        if out and any(a <= out[-1][1] and b >= x for a, b in iv): out[-1][1] = x
        else: out.append([x, x])
    return out


def _islands_uf(grid):
    cells = [(i, j) for i, row in enumerate(grid) for j, c in enumerate(row) if c == '#']
    p = {c: c for c in cells}
    def f(c):
        while p[c] != c: c = p[c]
        return c
    for i, j in cells:
        for n in ((i + 1, j), (i, j + 1)):
            if n in p: p[f(n)] = f((i, j))
    return len({f(c) for c in cells})


def _lev_rec(a, b):
    import functools
    @functools.lru_cache(None)
    def d(i, j):
        if i == 0: return j
        if j == 0: return i
        return min(d(i - 1, j) + 1, d(i, j - 1) + 1, d(i - 1, j - 1) + (a[i - 1] != b[j - 1]))
    return d(len(a), len(b))


def _spiral_walk(mat):
    h, w = len(mat), len(mat[0]); seen = set(); out = []; i = j = 0; di, dj = 0, 1
    for _ in range(h * w):
        out.append(mat[i][j]); seen.add((i, j))
        ni, nj = i + di, j + dj
        if not (0 <= ni < h and 0 <= nj < w) or (ni, nj) in seen:
            di, dj = dj, -di; ni, nj = i + di, j + dj
        i, j = ni, nj
    return out


def _coin_rec(coins, total):
    if total == 0: return 1
    if not coins or total < 0: return 0
    return _coin_rec(coins, total - coins[-1]) + _coin_rec(coins[:-1], total)


def _roman(n):
    out = ''
    for v, s in ((1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')):
        while n >= v: out += s; n -= v
    return out


CODE_TASKS = None
FNAMES = {'sum_multiples': ['sum_multiples', 'total_divisible', 'add_multiples'], 'count_vowels': ['count_vowels', 'vowel_count', 'num_vowels']}


def _code_item(r, level, completion):
    global CODE_TASKS
    CODE_TASKS = CODE_TASKS or _code_tasks()
    t = r.choice([t for t in CODE_TASKS if t['level'] == level])
    fname = r.choice(FNAMES.get(t['name'], [t['name']]))
    cases = []
    for _ in range(40):
        inp = t['gen'](r)
        if t['name'] == 'roman_to_int':
            exp = inp[0]; inp = (_roman(inp[0]),)
        else:
            exp = t['oracle'](*[json.loads(json.dumps(x)) for x in inp])
        if (inp, exp) not in cases: cases.append((inp, exp))
        if len(cases) >= 8: break
    ex = cases[:2]
    sig = f'def {fname}({t["args"]}):'
    body = '    ' + t['body']
    exs = '\n'.join(f'    >>> {fname}({", ".join(map(repr, i))})\n    {e!r}' for i, e in ex)
    if completion:
        prompt = f'{sig}\n    """{t["doc"]}\n{exs}\n    """\n'
        q = f'Complete the body of this Python function. Reply with the body only.\n\n```python\n{prompt}```'
        a = f'```python\n{body}\n```'
    else:
        exl = '\n'.join(f'{fname}({", ".join(map(repr, i))}) == {e!r}' for i, e in ex)
        q = f'Write a Python function `{sig[4:-1]}`. {t["doc"]}\nExamples:\n{exl}'
        a = f'```python\n{sig}\n{body}\n```'
        prompt = ''
    return q, a, dict(fname=fname, prompt=prompt, cases=[[list(i), e] for i, e in cases], completion=completion, task=t['name'])


def _code_src(a, meta):
    m = re.search(r'```python\n(.*?)```', a, re.S)
    if not m: return None
    return (meta['prompt'] + m.group(1)) if meta['completion'] else m.group(1)


def v_code(q, a, meta, timeout=10):
    src = _code_src(a, meta)
    if src is None: return False
    test = src + '\n\nimport json, sys\ncases = json.loads(sys.stdin.read())\nfor args, exp in cases:\n    got = ' + meta['fname'] + \
        '(*args)\n    got = json.loads(json.dumps(got))\n    assert got == exp, (args, got, exp)\nprint("ALLPASS")\n'
    try:
        p = subprocess.run([sys.executable, '-I', '-c', test], input=json.dumps(meta['cases']), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    return p.returncode == 0 and p.stdout.strip().endswith('ALLPASS')


# --- list-pipeline DSL: combinatorial variety of specs; reference = generated Python, oracle = separate interpreter
def _dsl_ops(r, k):
    ops = []
    for _ in range(k):
        t = r.choice(['gt', 'div', 'parity', 'lin', 'abs', 'sq', 'clip', 'sort', 'rev', 'uniq', 'take', 'drop', 'cumsum', 'diff'])
        while ops and t == ops[-1][0]:
            t = r.choice(['gt', 'div', 'parity', 'lin', 'abs', 'sq', 'clip', 'sort', 'rev', 'uniq', 'take', 'drop', 'cumsum', 'diff'])
        if t == 'gt': ops.append((t, r.randint(-5, 8)))
        elif t == 'div': ops.append((t, r.randint(2, 5)))
        elif t == 'parity': ops.append((t, r.choice(['even', 'odd'])))
        elif t == 'lin': ops.append((t, r.choice([-3, -2, 2, 3, 4]), r.randint(-5, 5)))
        elif t == 'clip': lo = r.randint(-10, 0); ops.append((t, lo, lo + r.randint(5, 20)))
        elif t == 'sort': ops.append((t, r.random() < 0.5))
        elif t in ('take', 'drop'): ops.append((t, r.randint(1, 4)))
        else: ops.append((t,))
    fin_ = r.choice([('sum',), ('max_or', r.randint(-1, 0)), ('len',), ('prod_mod', r.choice([7, 10, 97, 1000])), ('list',), ('count_even',)])
    return ops, fin_


def _dsl_text(o):
    t = o[0]
    return {'gt': lambda: f'keep only the numbers greater than {o[1]}', 'div': lambda: f'keep only the numbers divisible by {o[1]}',
            'parity': lambda: f'keep only the {o[1]} numbers', 'lin': lambda: f'replace each number x by {o[1]}*x {"+" if o[2] >= 0 else "-"} {abs(o[2])}',
            'abs': lambda: 'replace each number by its absolute value', 'sq': lambda: 'replace each number by its square',
            'clip': lambda: f'clamp each number to the range [{o[1]}, {o[2]}]', 'sort': lambda: f'sort the list in {"descending" if o[1] else "ascending"} order',
            'rev': lambda: 'reverse the list', 'uniq': lambda: 'remove repeated values, keeping the first occurrence of each',
            'take': lambda: f'keep only the first {o[1]} elements', 'drop': lambda: f'remove the first {o[1]} elements',
            'cumsum': lambda: 'replace the list by its running totals', 'diff': lambda: 'replace the list by the differences between consecutive elements (next minus previous)',
            'sum': lambda: 'return the sum of the list', 'max_or': lambda: f'return the largest element, or {o[1]} if the list is empty',
            'len': lambda: 'return the number of elements', 'prod_mod': lambda: f'return the product of the elements modulo {o[1]} (the product of an empty list is 1)',
            'list': lambda: 'return the resulting list', 'count_even': lambda: 'return how many elements are even'}[t]()


def _dsl_code(o):
    t = o[0]
    return {'gt': lambda: f'nums = [x for x in nums if x > {o[1]}]', 'div': lambda: f'nums = [x for x in nums if x % {o[1]} == 0]',
            'parity': lambda: f'nums = [x for x in nums if x % 2 == {0 if o[1] == "even" else 1}]', 'lin': lambda: f'nums = [{o[1]} * x + ({o[2]}) for x in nums]',
            'abs': lambda: 'nums = [abs(x) for x in nums]', 'sq': lambda: 'nums = [x * x for x in nums]',
            'clip': lambda: f'nums = [min(max(x, {o[1]}), {o[2]}) for x in nums]', 'sort': lambda: f'nums = sorted(nums, reverse={o[1]})',
            'rev': lambda: 'nums = nums[::-1]', 'uniq': lambda: 'nums = list(dict.fromkeys(nums))', 'take': lambda: f'nums = nums[:{o[1]}]',
            'drop': lambda: f'nums = nums[{o[1]}:]', 'cumsum': lambda: 'total, out = 0, []\n    for x in nums:\n        total += x\n        out.append(total)\n    nums = out',
            'diff': lambda: 'nums = [b - a for a, b in zip(nums, nums[1:])]', 'sum': lambda: 'return sum(nums)',
            'max_or': lambda: f'return max(nums) if nums else {o[1]}', 'len': lambda: 'return len(nums)',
            'prod_mod': lambda: f'p = 1\n    for x in nums:\n        p = p * x % {o[1]}\n    return p % {o[1]}', 'list': lambda: 'return nums',
            'count_even': lambda: 'return sum(1 for x in nums if x % 2 == 0)'}[t]()


def _dsl_run(ops, fin_, nums):     # oracle interpreter (functional style, different code path)
    import functools
    v = list(nums)
    for o in ops:
        t = o[0]
        if t == 'gt': v = list(filter(lambda x: x > o[1], v))
        elif t == 'div': v = [x for x in v if not x % o[1]]
        elif t == 'parity': v = [x for x in v if (x & 1) == (o[1] == 'odd')]
        elif t == 'lin': v = list(map(lambda x: o[1] * x + o[2], v))
        elif t == 'abs': v = [-x if x < 0 else x for x in v]
        elif t == 'sq': v = [x ** 2 for x in v]
        elif t == 'clip': v = [o[1] if x < o[1] else o[2] if x > o[2] else x for x in v]
        elif t == 'sort': v.sort(); v = v[::-1] if o[1] else v
        elif t == 'rev': v.reverse()
        elif t == 'uniq':
            w = []
            for x in v:
                if x not in w: w.append(x)
            v = w
        elif t == 'take': v = v[:o[1]] if len(v) > o[1] else v
        elif t == 'drop': v = v[o[1]:] if len(v) > o[1] else []
        elif t == 'cumsum': v = list(itertools.accumulate(v))
        elif t == 'diff': v = [v[i + 1] - v[i] for i in range(len(v) - 1)]
    t = fin_[0]
    if t == 'sum': return functools.reduce(lambda a, b: a + b, v, 0)
    if t == 'max_or': return functools.reduce(lambda a, b: a if a > b else b, v) if v else fin_[1]
    if t == 'len': return functools.reduce(lambda a, _: a + 1, v, 0)
    if t == 'prod_mod': return functools.reduce(lambda a, b: a * b, v, 1) % fin_[1]
    if t == 'list': return v
    return len([x for x in v if x % 2 == 0])


def _dsl_item(r, level, completion):
    k = {1: 1, 2: 2, 3: 3, 4: 4, 5: r.randint(5, 6)}[level]
    ops, fin_ = _dsl_ops(r, k)
    fname = r.choice(['process', 'transform', 'compute', 'pipeline', 'solve', 'reduce_list', 'apply_steps'])
    cases = []
    for _ in range(40):
        inp = ([r.randint(-20, 20) for _ in range(r.randint(0, 12))],)
        exp = _dsl_run(ops, fin_, inp[0])
        if (inp, exp) not in cases: cases.append((inp, exp))
        if len(cases) >= 8: break
    doc = 'Given a list of integers nums, ' + '; then '.join(_dsl_text(o) for o in ops) + '; finally ' + _dsl_text(fin_) + '.'
    body = '    ' + '\n    '.join(_dsl_code(o) for o in ops + [fin_])
    sig = f'def {fname}(nums):'; ex = cases[:2]
    if completion:
        exs = '\n'.join(f'    >>> {fname}({i[0]!r})\n    {e!r}' for i, e in ex)
        prompt = f'{sig}\n    """{doc}\n{exs}\n    """\n'
        q = f'Complete the body of this Python function. Reply with the body only.\n\n```python\n{prompt}```'; a = f'```python\n{body}\n```'
    else:
        exl = '\n'.join(f'{fname}({i[0]!r}) == {e!r}' for i, e in ex)
        q = f'Write a Python function `{fname}(nums)`. {doc}\nExamples:\n{exl}'; a = f'```python\n{sig}\n{body}\n```'; prompt = ''
    return q, a, dict(fname=fname, prompt=prompt, cases=[[list(i), e] for i, e in cases], completion=completion, task='dsl')


def g_code(r, lang, level): return _dsl_item(r, level, False) if r.random() < 0.6 else _code_item(r, level, False)
def g_code_completion(r, lang, level): return _dsl_item(r, level, True) if r.random() < 0.6 else _code_item(r, level, True)


# ----------------------------------------------------------------------------------------------------- zebra puzzles
ZATTR = {'name': ['Alice', 'Bruno', 'Chen', 'Dalia', 'Emil'], 'color': ['red', 'green', 'blue', 'white', 'yellow'],
         'pet': ['cat', 'dog', 'fish', 'bird', 'horse'], 'drink': ['tea', 'coffee', 'milk', 'juice', 'water'],
         'job': ['doctor', 'teacher', 'baker', 'pilot', 'farmer']}
ZPHR = {'name': '{v}', 'color': 'the person in the {v} house', 'pet': 'the {v} owner', 'drink': 'the {v} drinker', 'job': 'the {v}'}
ZSIZE = {1: (3, 3), 2: (3, 4), 3: (4, 3), 4: (4, 4), 5: (5, 3)}


def _z_holds(c, pos):        # pos[(attr, val)] -> house index
    t = c[0]
    if t == 'pos': return pos[c[1]] == c[2]
    if t == 'notpos': return pos[c[1]] != c[2]
    a, b = pos[c[1]], pos[c[2]]
    return {'same': a == b, 'left': a + 1 == b, 'next': abs(a - b) == 1, 'before': a < b, 'diff': a != b}[t]


def _z_solve_gen(n, attrs, clues, limit=2):   # generator solver: attribute-major backtracking over permutations
    perms = list(itertools.permutations(range(n))); sols = []; pos = {}
    def need(c): return {c[1][0]} | ({c[2][0]} if c[0] not in ('pos', 'notpos') else set())
    def rec(k):
        if len(sols) >= limit: return
        if k == len(attrs): sols.append(dict(pos)); return
        at = attrs[k]; done = set(attrs[:k + 1])
        check = [c for c in clues if at in need(c) and need(c) <= done]
        for p in perms:
            for i, v in enumerate(ZATTR[at][:n]): pos[(at, v)] = p[i]
            if all(_z_holds(c, pos) for c in check): rec(k + 1)
        for v in ZATTR[at][:n]: pos.pop((at, v), None)
    rec(0)
    return sols


def g_zebra(r, lang, level):
    n, na = ZSIZE[level]
    attrs = ['name'] + r.sample(['color', 'pet', 'drink', 'job'], na - 1)
    truth = {}
    for at in attrs:
        p = list(range(n)); r.shuffle(p)
        for i, v in enumerate(ZATTR[at][:n]): truth[(at, v)] = p[i]
    keys = list(truth)
    def rand_clue():
        t = r.choice(['pos', 'notpos', 'same', 'same', 'left', 'next', 'before', 'diff'])
        if t in ('pos', 'notpos'):
            k = r.choice(keys); h = truth[k] if t == 'pos' else r.choice([i for i in range(n) if i != truth[k]])
            return (t, k, h)
        a, b = r.sample(keys, 2)
        c = (t, a, b)
        return c if _z_holds(c, truth) else None
    clues = []
    for _ in range(200):
        c = rand_clue()
        if c and c not in clues:
            clues.append(c)
            if len(_z_solve_gen(n, attrs, clues)) == 1: break
    else:
        return None
    if len(_z_solve_gen(n, attrs, clues)) != 1: return None
    for c in list(clues):         # drop redundant clues: harder, shorter puzzles
        rest = [x for x in clues if x != c]
        if len(_z_solve_gen(n, attrs, rest)) == 1: clues = rest
    def ph(k): return ZPHR[k[0]].format(v=k[1])
    def txt(c):
        t = c[0]
        if t == 'pos': return f'{ph(c[1])[0].upper() + ph(c[1])[1:]} lives in house {c[2] + 1}.'
        if t == 'notpos': return f'{ph(c[1])[0].upper() + ph(c[1])[1:]} does not live in house {c[2] + 1}.'
        A, B = ph(c[1]), ph(c[2]); A = A[0].upper() + A[1:]
        return {'same': f'{A} is {B}.', 'left': f'{A} lives directly left of {B}.', 'next': f'{A} lives next to {B}.',
                'before': f'{A} lives somewhere to the left of {B}.', 'diff': f'{A} is not {B}.'}[t]
    qa = r.choice([a for a in attrs if a != 'name']); qv = r.choice(ZATTR[qa][:n])
    target = next(v for (at, v), h in truth.items() if at == 'name' and h == truth[(qa, qv)])
    head = f'There are {n} houses in a row, numbered 1 to {n} from left to right. Each house has one person, and each of the attributes ' + \
        ', '.join(f'{at} ({", ".join(ZATTR[at][:n])})' for at in attrs) + ' takes each value exactly once.'
    ask = {'color': f'Who lives in the {qv} house?', 'pet': f'Who owns the {qv}?', 'drink': f'Who drinks {qv}?', 'job': f'Who is the {qv}?'}[qa]
    q = head + '\nClues:\n' + '\n'.join(f'{i + 1}. {txt(c)}' for i, c in enumerate(clues)) + '\n' + ask
    rows = []
    for h in range(n):
        rows.append(f'House {h + 1}: ' + ', '.join(next(v for (at2, v), hh in truth.items() if at2 == at and hh == h) for at in attrs))
    return q, '\n'.join(rows + [fin('en', target)]), dict(n=n, attrs=attrs, clues=[[c[0], list(c[1]), (list(c[2]) if isinstance(c[2], tuple) else c[2])] for c in clues],
                                                         qa=qa, qv=qv)


def v_zebra(q, a, meta):       # verifier: house-major enumeration of all full assignments, then check uniqueness + answer
    n, attrs = meta['n'], meta['attrs']
    clues = [(c[0], tuple(c[1]), tuple(c[2]) if isinstance(c[2], list) else c[2]) for c in meta['clues']]
    vals = [ZATTR[at][:n] for at in attrs]
    sols = []
    for combo in itertools.product(*[list(itertools.permutations(v)) for v in vals]):
        pos = {(at, combo[k][h]): h for k, at in enumerate(attrs) for h in range(n)}
        if all(_z_holds(c, pos) for c in clues):
            sols.append(pos)
            if len(sols) > 1: return False
    if len(sols) != 1: return False
    pos = sols[0]; h = pos[(meta['qa'], meta['qv'])]
    want = next(v for (at, v), hh in pos.items() if at == 'name' and hh == h)
    return final_answer(a) == want


# ---------------------------------------------------------------------------------------------------------- graphs
def g_graph(r, lang, level):
    n = [5, 7, 10, 14, 20][level - 1]; labels = [f'N{i}' for i in range(n)] if n > 12 else [chr(65 + i) for i in range(n)]
    m = int(n * r.uniform(1.4, 2.2))
    if r.random() < 0.65:          # weighted shortest path
        edges = {}
        perm = list(range(n)); r.shuffle(perm)
        for i in range(1, n): edges[tuple(sorted((perm[i], perm[r.randrange(i)])))] = r.randint(1, 9 + level)
        while len(edges) < m:
            u, v = r.sample(range(n), 2); edges.setdefault(tuple(sorted((u, v))), r.randint(1, 9 + level))
        s, t = r.sample(range(n), 2)
        adj = collections.defaultdict(list)
        for (u, v), w in edges.items(): adj[u].append((v, w)); adj[v].append((u, w))
        dist = {s: 0}; prev = {}; pq = [(0, s)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, 1e18): continue
            for v, w in adj[u]:
                if d + w < dist.get(v, 1e18): dist[v] = d + w; prev[v] = u; heapq.heappush(pq, (d + w, v))
        path = [t]
        while path[-1] != s: path.append(prev[path[-1]])
        path = path[::-1]
        el = sorted(edges.items(), key=lambda kv: r.random())
        q = 'Undirected weighted graph, edges as "u - v: weight":\n' + '\n'.join(f'{labels[u]} - {labels[v]}: {w}' for (u, v), w in el) + \
            f'\nWhat is the length of the shortest path from {labels[s]} to {labels[t]}?'
        ws = [edges[tuple(sorted((path[i], path[i + 1])))] for i in range(len(path) - 1)]
        a = f'Path: {" -> ".join(labels[x] for x in path)}\nLength: {" + ".join(map(str, ws))} = {dist[t]}\n' + fin('en', dist[t])
        return q, a, dict(kind='sp', n=n, labels=labels, edges=[[u, v, w] for (u, v), w in edges.items()], s=s, t=t)
    edges = set()
    while len(edges) < m:
        u, v = r.sample(range(n), 2); edges.add((u, v))
    s, t = r.sample(range(n), 2)
    seen = {s: None}; dq = collections.deque([s])
    while dq:
        u = dq.popleft()
        for (x, y) in edges:
            if x == u and y not in seen: seen[y] = u; dq.append(y)
    q = 'Directed graph, edges as "u -> v":\n' + '\n'.join(f'{labels[u]} -> {labels[v]}' for u, v in sorted(edges, key=lambda e: r.random())) + \
        f'\nCan you reach {labels[t]} from {labels[s]} by following edges? Answer yes or no.'
    if t in seen:
        path = [t]
        while path[-1] != s: path.append(seen[path[-1]])
        a = f'Path: {" -> ".join(labels[x] for x in path[::-1])}\n' + fin('en', 'yes')
    else:
        a = f'Nodes reachable from {labels[s]}: {", ".join(sorted(labels[x] for x in seen if x != s)) or "none"}\n' + fin('en', 'no')
    return q, a, dict(kind='reach', n=n, labels=labels, edges=sorted(map(list, edges)), s=s, t=t)


def v_graph(q, a, meta):      # Floyd-Warshall / Warshall closure; also re-parse the edge list from the problem text
    n, L = meta['n'], meta['labels']; idx = {x: i for i, x in enumerate(L)}
    INF = float('inf'); ans = final_answer(a)
    if meta['kind'] == 'sp':
        D = [[0 if i == j else INF for j in range(n)] for i in range(n)]
        for u, v, w in re.findall(r'^(\w+) - (\w+): (\d+)$', q, re.M):
            u, v, w = idx[u], idx[v], int(w); D[u][v] = min(D[u][v], w); D[v][u] = min(D[v][u], w)
        W = [row[:] for row in D]
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if D[i][k] + D[k][j] < D[i][j]: D[i][j] = D[i][k] + D[k][j]
        best = D[meta['s']][meta['t']]
        m = re.search(r'Path: (.*)', a)
        if not m or ival(ans) != best: return False
        p = [idx[x] for x in m.group(1).split(' -> ')]
        return p[0] == meta['s'] and p[-1] == meta['t'] and sum(W[p[i]][p[i + 1]] for i in range(len(p) - 1)) == best
    R = [[i == j for j in range(n)] for i in range(n)]
    for u, v in re.findall(r'^(\w+) -> (\w+)$', q, re.M): R[idx[u]][idx[v]] = True
    for k in range(n):
        for i in range(n):
            if R[i][k]:
                for j in range(n):
                    if R[k][j]: R[i][j] = True
    return ans == ('yes' if R[meta['s']][meta['t']] else 'no')


# ---------------------------------------------------------------------------------------------------- state tracking
OBJS = {'en': ['key', 'coin', 'ring', 'shell', 'marble', 'stamp', 'button', 'pebble', 'bead', 'ticket'],
        'zh': ['钥匙', '硬币', '戒指', '贝壳', '弹珠', '邮票', '纽扣', '石子', '珠子', '车票']}


def g_vars(r, lang, level):
    lang = 'en' if lang == 'ar' else lang
    nv = 2 + level; nops = [3, 6, 10, 15, 22][level - 1]; names = list('abcdefgh')[:nv]
    vals = {v: r.randint(-9, 20) for v in names}; prog = [f'{v} = {vals[v]}' for v in names]; tr = list(prog)
    for _ in range(nops):
        t = r.choice(names); u, w = r.choice(names), r.choice(names); op = r.choice(['+', '-', '*', '+'])
        c = r.randint(1, 9) if r.random() < 0.4 else None
        rhs = vals[w] if c is None else c
        if op == '*' and abs(vals[u] * rhs) > 10 ** 6: op = '+'
        vals[t] = vals[u] + rhs if op == '+' else vals[u] - rhs if op == '-' else vals[u] * rhs
        prog.append(f'{t} = {u} {op} {w if c is None else c}'); tr.append(f'{t} = {vals[t]}')
    target = r.choice(names)
    q = {'en': 'Run this program in your head. All values are integers.\n', 'zh': '在脑中执行下面的程序，所有值都是整数。\n'}[lang] + '\n'.join(prog) + \
        {'en': f'\nWhat is the final value of {target}?', 'zh': f'\n最后 {target} 的值是多少？'}[lang]
    return q, '\n'.join(tr[nv:] + [fin(lang, vals[target])]), dict(kind='vars', prog=prog, target=target)


def g_boxes(r, lang, level):
    lang = 'en' if lang == 'ar' else lang
    nb = 2 + level; nops = [4, 8, 14, 22, 32][level - 1]; objs = OBJS[lang]
    boxes = [[] for _ in range(nb)]; pool = list(objs); r.shuffle(pool)
    for o in pool[:nb + level]: boxes[r.randrange(nb)].append(o)
    init = [list(b) for b in boxes]; ops = []
    for _ in range(nops):
        kind = r.choice(['move', 'move', 'swap', 'remove', 'add']); full = [i for i in range(nb) if boxes[i]]
        if kind == 'move' and full:
            i = r.choice(full); o = r.choice(boxes[i]); j = r.choice([x for x in range(nb) if x != i]); boxes[i].remove(o); boxes[j].append(o); ops.append(('move', o, i, j))
        elif kind == 'swap':
            i, j = r.sample(range(nb), 2); boxes[i], boxes[j] = boxes[j], boxes[i]; ops.append(('swap', i, j))
        elif kind == 'remove' and full:
            i = r.choice(full); o = r.choice(boxes[i]); boxes[i].remove(o); ops.append(('remove', o, i))
        else:
            free = [o for o in objs if all(o not in b for b in boxes)]
            if free: o = r.choice(free); i = r.randrange(nb); boxes[i].append(o); ops.append(('add', o, i))
    k = r.randrange(nb); none = 'nothing' if lang == 'en' else '空'
    fmt = lambda b: ', '.join(sorted(b)) or none
    if lang == 'en':
        q = f'There are {nb} boxes, numbered 1 to {nb}.\n' + '\n'.join(f'Box {i + 1} contains: {fmt(b)}.' for i, b in enumerate(init)) + '\nThen:\n' + '\n'.join(
            {'move': lambda o: f'Move the {o[1]} from box {o[2] + 1} to box {o[3] + 1}.', 'swap': lambda o: f'Swap the contents of box {o[1] + 1} and box {o[2] + 1}.',
             'remove': lambda o: f'Take the {o[1]} out of box {o[2] + 1} and throw it away.', 'add': lambda o: f'Put a {o[1]} into box {o[2] + 1}.'}[o[0]](o) for o in ops) + \
            f'\nWhat does box {k + 1} contain now? List the objects in alphabetical order, or say nothing.'
        rows = [f'Box {i + 1}: {fmt(b)}' for i, b in enumerate(boxes)]
    else:
        q = f'有 {nb} 个盒子，编号 1 到 {nb}。\n' + '\n'.join(f'{i + 1} 号盒里有：{fmt(b)}。' for i, b in enumerate(init)) + '\n然后：\n' + '\n'.join(
            {'move': lambda o: f'把{o[1]}从 {o[2] + 1} 号盒移到 {o[3] + 1} 号盒。', 'swap': lambda o: f'交换 {o[1] + 1} 号盒和 {o[2] + 1} 号盒里的东西。',
             'remove': lambda o: f'把{o[1]}从 {o[2] + 1} 号盒里拿出来扔掉。', 'add': lambda o: f'往 {o[2] + 1} 号盒里放一个{o[1]}。'}[o[0]](o) for o in ops) + \
            f'\n现在 {k + 1} 号盒里有什么？按 Unicode 顺序列出，没有就写"空"。'
        rows = [f'{i + 1} 号盒：{fmt(b)}' for i, b in enumerate(boxes)]
    return q, '\n'.join(rows + [fin(lang, fmt(boxes[k]))]), dict(kind='boxes', nb=nb, init=init, ops=[list(o) for o in ops], k=k, none=none)


def g_state_any(r, lang, level):
    if r.random() < 0.5: return g_boxes(r, lang, level)
    return g_vars(r, lang, level)


def v_state(q, a, meta):
    ans = final_answer(a)
    if meta['kind'] == 'vars':        # execute the program text as Python
        ns = {}
        exec('\n'.join(meta['prog']), {'__builtins__': {}}, ns)
        return ival(ans) == ns[meta['target']]
    where = {o: i for i, b in enumerate(meta['init']) for o in b}     # object -> box map (other representation)
    for o in meta['ops']:
        if o[0] == 'move': where[o[1]] = o[3]
        elif o[0] == 'remove': where.pop(o[1])
        elif o[0] == 'add': where[o[1]] = o[2]
        else:
            i, j = o[1], o[2]
            where = {x: (j if b == i else i if b == j else b) for x, b in where.items()}
    want = ', '.join(sorted(x for x, b in where.items() if b == meta['k'])) or meta['none']
    return ans == want


# ------------------------------------------------------------------------------------------------------------- tables
CITIES = ['Lisbon', 'Oslo', 'Cairo', 'Lima', 'Seoul', 'Perth', 'Quito', 'Dakar', 'Hanoi', 'Riga']
FIRST = ['Ana', 'Ben', 'Cleo', 'Dev', 'Eli', 'Fay', 'Gus', 'Hana', 'Ivo', 'Jade', 'Kai', 'Lea', 'Mo', 'Nia', 'Oto', 'Pia', 'Rui', 'Suki', 'Teo', 'Uma']


def g_table(r, lang, level):
    nrows = [6, 12, 20, 35, 60][level - 1]
    rows = []; used = set()
    for _ in range(nrows):
        nm = r.choice(FIRST) + str(r.randint(1, 99))
        while nm in used: nm = r.choice(FIRST) + str(r.randint(1, 99))
        used.add(nm); rows.append(dict(name=nm, city=r.choice(CITIES[:3 + level]), year=r.randint(2015, 2024), units=r.randint(1, 80), price=r.randint(5, 200)))
    city = r.choice(CITIES[:3 + level]); yr = r.randint(2016, 2023); u = r.randint(10, 60)
    kind = r.choice(['count', 'sum', 'avg', 'argmax', 'group'][:max(2, level)])
    cond = [lambda x: x['city'] == city] + ([lambda x: x['year'] >= yr] if level >= 3 else []) + ([lambda x: x['units'] > u] if level >= 4 else [])
    cdesc = [f'city is {city}'] + ([f'year is {yr} or later'] if level >= 3 else []) + ([f'units is more than {u}'] if level >= 4 else [])
    sel = [x for x in rows if all(c(x) for c in cond)]
    if kind == 'group':
        tot = collections.Counter()
        for x in rows:
            if x['year'] >= yr: tot[x['city']] += x['units']
        if not tot: return None
        best = max(tot.values()); top = sorted(c for c, v in tot.items() if v == best)
        if len(top) > 1: return None
        ques = f'Considering only rows with year {yr} or later, which city has the largest total units?'
        steps = [f'{c}: {v}' for c, v in sorted(tot.items())]; ans = top[0]
    else:
        if not sel: return None
        if kind == 'count': ques = f'How many rows have {" and ".join(cdesc)}?'; ans = len(sel); steps = [f'Matching rows: {", ".join(x["name"] for x in sel)}']
        elif kind == 'sum': ques = f'What is the total of units over rows where {" and ".join(cdesc)}?'; ans = sum(x['units'] for x in sel); steps = [' + '.join(str(x['units']) for x in sel) + f' = {ans}']
        elif kind == 'avg':
            tot = sum(x['price'] for x in sel); ans = f'{tot / len(sel):.2f}'
            ques = f'What is the average price over rows where {" and ".join(cdesc)}? Round to 2 decimals.'; steps = [f'({" + ".join(str(x["price"]) for x in sel)}) ÷ {len(sel)} = {ans}']
        else:
            mx = max(x['units'] * x['price'] for x in sel); top = [x for x in sel if x['units'] * x['price'] == mx]
            if len(top) > 1: return None
            ques = f'Among rows where {" and ".join(cdesc)}, whose units × price is the largest? Give the name.'
            steps = [f'{x["name"]}: {x["units"]} × {x["price"]} = {x["units"] * x["price"]}' for x in sel]; ans = top[0]['name']
    if len(steps) > 25: return None
    tbl = '| name | city | year | units | price |\n|---|---|---|---|---|\n' + '\n'.join(f'| {x["name"]} | {x["city"]} | {x["year"]} | {x["units"]} | {x["price"]} |' for x in rows)
    return f'{tbl}\n\n{ques}', '\n'.join(steps + [fin('en', ans)]), dict(kind=kind, city=city, yr=yr, u=u, level=level)


def v_table(q, a, meta):          # re-parse the markdown table from the question text and answer with SQL
    db = sqlite3.connect(':memory:'); db.execute('create table t(name text, city text, year int, units int, price int)')
    for line in q.split('\n'):
        m = re.match(r'^\| (\w+) \| (\w+) \| (\d+) \| (\d+) \| (\d+) \|$', line)
        if m: db.execute('insert into t values (?,?,?,?,?)', (m[1], m[2], int(m[3]), int(m[4]), int(m[5])))
    L = meta['level']; w = 'city = ?'; args = [meta['city']]
    if L >= 3: w += ' and year >= ?'; args.append(meta['yr'])
    if L >= 4: w += ' and units > ?'; args.append(meta['u'])
    k = meta['kind']; ans = final_answer(a)
    if k == 'count': t = db.execute(f'select count(*) from t where {w}', args).fetchone()[0]; return ival(ans) == t
    if k == 'sum': t = db.execute(f'select sum(units) from t where {w}', args).fetchone()[0]; return ival(ans) == t
    if k == 'avg':
        s, c = db.execute(f'select sum(price), count(*) from t where {w}', args).fetchone()
        return ans == f'{s / c:.2f}'
    if k == 'argmax':
        rows = db.execute(f'select name from t where {w} order by units * price desc limit 2', args).fetchall()
        return ans == rows[0][0]
    rows = db.execute('select city, sum(units) s from t where year >= ? group by city order by s desc limit 1', (meta['yr'],)).fetchall()
    return ans == rows[0][0]


# ---------------------------------------------------------------------------------------------------- long context
GOODS = ['copper', 'tin', 'salt', 'wool', 'silk', 'coffee', 'rice', 'cotton', 'timber', 'glass', 'olive oil', 'iron', 'tea', 'paper', 'cocoa', 'zinc']
PORTS = ['Lisbon', 'Oslo', 'Cairo', 'Lima', 'Seoul', 'Perth', 'Quito', 'Dakar', 'Hanoi', 'Riga', 'Accra', 'Bergen', 'Tunis', 'Manila', 'Porto', 'Valparaiso']
VAULTS = ['amber', 'birch', 'cobalt', 'delta', 'ember', 'falcon', 'garnet', 'harbor', 'indigo', 'juniper', 'kestrel', 'lotus']


def g_longctx(r, lang, level, haystack=None):
    target = [8000, 16000, 32000, 48000, 64000, 96000, 128000][level - 1]   # characters (~2k-32k tokens); levels 6-7 added for s3 32K (data1t_v2)
    lines = []; nrec = 0; size = 0
    while size < target:
        nrec += 1
        ln = f'Record {nrec:04d}: {r.randint(1, 99)} crates of {r.choice(GOODS)} shipped from {r.choice(PORTS)} to {r.choice(PORTS)} on day {r.randint(1, 365)}.'
        if haystack and r.random() < 0.15: ln = r.choice(haystack)
        lines.append(ln); size += len(ln) + 1
    if r.random() < 0.5:        # retrieval of k needles
        k = min(level, 4); vs = r.sample(VAULTS, k + 2); codes = {v: r.randint(1000, 99999) for v in vs}
        for v in vs: lines.insert(r.randrange(len(lines) + 1), f'Note: the access code for vault {v} is {codes[v]}.')
        ask = vs[:k]
        q = 'Read the log below.\n\n' + '\n'.join(lines) + f'\n\nWhat are the access codes for vault{"s" if k > 1 else ""} {", ".join(ask)}? Answer in that order, separated by commas.'
        ans = ', '.join(str(codes[v]) for v in ask)
        return q, fin('en', ans), dict(kind='needle', ask=ask)
    recs = [l for l in lines if l.startswith('Record ')]
    m0 = re.match(r'Record \d+: \d+ crates of (.+?) shipped from \w+ to (\w+)', r.choice(recs))
    good, dst = m0[1], m0[2]
    hits = [(re.match(r'Record (\d+)', l)[1], int(re.match(r'Record \d+: (\d+)', l)[1])) for l in recs if f'crates of {good} shipped' in l and l.split(' to ')[1].startswith(dst + ' ')]
    tot = sum(x for _, x in hits)
    q = 'Read the shipping log below.\n\n' + '\n'.join(lines) + f'\n\nHow many crates of {good} were shipped to {dst} in total?'
    a = 'Records: ' + ', '.join(f'{i} ({x})' for i, x in hits) + f'\n{" + ".join(str(x) for _, x in hits)} = {tot}\n' + fin('en', tot)
    return q, a, dict(kind='agg', good=good, dst=dst)


def v_longctx(q, a, meta):     # rescan the rendered document text
    ans = final_answer(a)
    if meta['kind'] == 'needle':
        codes = dict(re.findall(r'^Note: the access code for vault (\w+) is (\d+)\.$', q, re.M))
        return ans == ', '.join(codes[v] for v in meta['ask'])
    pat = re.compile(r'^Record \d+: (\d+) crates of ' + re.escape(meta['good']) + r' shipped from \w+ to ' + re.escape(meta['dst']) + r' on day', re.M)
    return ival(ans) == sum(int(x) for x in pat.findall(q))


# ------------------------------------------------------------------------------------------------------- ifcons (zh/en/ar)
def g_ifcons(r, lang, level, paras=None):
    import synth_ifcons500b as S
    p = r.choice(paras[lang] if paras and paras.get(lang) else S.BUILTIN[lang])
    x = S.make500(p, r, lang)
    if x is None: return None
    return x['q'], x['a'], dict(task=x['task'], p=p, lang=lang)


def v_ifcons(q, a, meta):
    import synth_ifcons500b as S
    return S.verify500(meta['task'], meta['p'], a)


# ----------------------------------------------------------------------------------------------------------- registry
FAM = {
    'arith': (lambda r, l, v: _arith_story(r, l, v), v_arith, ['en', 'zh', 'ar']),
    'algebra': (g_algebra, v_algebra, ['en', 'zh', 'ar']),
    'combin': (g_combin, v_combin, ['en', 'zh', 'ar']),
    'numtheory': (g_numtheory, v_numtheory, ['en', 'zh', 'ar']),
    'cas': (g_cas, v_cas, ['en', 'zh', 'ar']),
    'code': (g_code, v_code, ['en']),
    'code_completion': (g_code_completion, v_code, ['en']),
    'zebra': (g_zebra, v_zebra, ['en']),
    'graph': (g_graph, v_graph, ['en']),
    'state': (g_state_any, v_state, ['en', 'zh']),
    'table': (g_table, v_table, ['en']),
    'longctx': (g_longctx, v_longctx, ['en']),
    'ifcons': (g_ifcons, v_ifcons, ['en', 'zh', 'ar']),
}
PLAIN_HEAD = {'en': ('Problem:', 'Solution:'), 'zh': ('问题：', '解答：'), 'ar': ('المسألة:', 'الحل:')}


def make(fam, r, level, lang, extra=None):
    g, v, _ = FAM[fam]
    try:
        out = g(r, lang, level, extra) if fam in ('ifcons', 'longctx') and extra is not None else g(r, lang, level)
    except (ValueError, ZeroDivisionError, StopIteration, KeyError, IndexError):
        return None, 'gen_error'
    if out is None: return None, 'gen_none'
    q, a, meta = out
    try:
        ok = v(q, a, meta)
    except Exception:
        ok = False
    if not ok: return None, 'verify_fail'
    return (q, a, meta), 'ok'


def corrupt(fam, a):
    """Deliberately wrong answer for the negative control: change the final answer."""
    if fam in ('code', 'code_completion'):
        i = a.rfind('return ')
        return a[:i] + 'return None' + a[a.index('\n', i):] if i >= 0 else a
    if fam == 'ifcons':
        import synth_ifcons500b
        return synth_ifcons500b.corrupt(a)
    m = FIN_RE.search(a.strip()); x = next(g for g in m.groups() if g is not None)
    n = ival(x)
    if n is not None: y = str(n + 1)
    elif x in ('yes', 'no'): y = 'no' if x == 'yes' else 'yes'
    elif re.fullmatch(r'[\d, ]+', x): y = x[:-1] + str((int(x[-1]) + 1) % 10)
    else: y = x + ' + x' if fam == 'cas' else ('x = 99' if fam == 'algebra' else 'Nobody')
    return a[:m.start()] + a[m.start():].replace(x, y, 1)


def row(fam, level, lang, q, a, plain):
    src = f'synv:{fam}:{level}'
    if plain:
        h1, h2 = PLAIN_HEAD[lang]
        return dict(text=f'{h1} {q}\n{h2}\n{a}', source=src, lang=lang, verified=True)
    return dict(messages=[dict(role='user', content=q), dict(role='assistant', content=a)], source=src, lang=lang, verified=True)


def est_tokens(text, lang):      # rough estimate, tokenizer-independent: en bytes/3.5, zh chars*0.7, ar bytes/5
    if lang == 'zh': return len(text) * 0.7
    if lang == 'ar': return len(text.encode()) / 5
    return len(text.encode()) / 3.5


def worker(job):
    fam, part, n, seed, out_dir, plain, src_paras = job
    r = random.Random(seed * 1000003 + part)
    paras = None
    if fam == 'ifcons' and src_paras:
        paras = json.load(open(src_paras))
    st = collections.Counter(); alen = []; tok = 0.; byts = 0; lvl = collections.Counter(); langs = collections.Counter()
    t0 = time.time(); os.makedirs(f'{out_dir}/{fam}', exist_ok=True); seen_q = set()
    fn = f'{out_dir}/{fam}/part_{part:04d}.jsonl'
    with open(fn + '.tmp', 'w') as f:
        i = 0
        while st['ok'] < n and i < n * 6:
            level = 1 + i % 5; lang = FAM[fam][2][(i // 5) % len(FAM[fam][2])]; i += 1
            res, why = make(fam, r, level, lang, paras)
            st[why] += 1
            if res is None: continue
            q, a, meta = res
            hq = hash(q)
            if hq in seen_q:          # exact duplicate problem inside this worker (small parameter spaces at low levels)
                st['dup_q'] += 1; continue
            seen_q.add(hq)
            rw = row(fam, level, lang, q, a, plain); s = json.dumps(rw, ensure_ascii=False)
            f.write(s + '\n'); alen.append(len(a)); tok += est_tokens(q + a, lang); byts += len(s.encode()); lvl[level] += 1; langs[lang] += 1
    os.replace(fn + '.tmp', fn)
    return dict(fam=fam, part=part, stats=dict(st), secs=time.time() - t0, alen=alen, tokens=tok, bytes=byts, levels=dict(lvl), langs=dict(langs))


def selftest(n=12):
    r = random.Random(7); report = {}
    for fam in FAM:
        ok = bad_caught = tried = 0
        for i in range(n * 3):
            level = 1 + i % 5; lang = FAM[fam][2][i % len(FAM[fam][2])]
            res, why = make(fam, r, level, lang)
            if res is None: continue
            tried += 1; q, a, meta = res; ok += 1
            if not FAM[fam][1](q, corrupt(fam, a), meta): bad_caught += 1
            if ok >= n: break
        report[fam] = (ok, bad_caught)
        assert ok >= n // 2, (fam, ok)
        assert bad_caught == ok, (fam, 'corrupted answers that passed the verifier:', ok - bad_caught)
    import synth_ifcons500b
    synth_ifcons500b.selftest()
    print('synth_verified500b selftest OK (family: verified rows, corrupted rows rejected):', report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir'); ap.add_argument('--families', default='all'); ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--procs', type=int, default=48); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--plain', action='store_true')
    ap.add_argument('--per-part', type=int, default=500); ap.add_argument('--ifcons-paras', default='', help='json {"en":[...],"zh":[...],"ar":[...]}')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    fams = list(FAM) if a.families == 'all' else a.families.split(',')
    jobs = []
    for fam in fams:
        per = min(a.per_part, a.n)
        for part in range((a.n + per - 1) // per):
            jobs.append((fam, part, min(per, a.n - part * per), a.seed, a.out_dir, a.plain, a.ifcons_paras))
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time(); res = collections.defaultdict(list)
    with mp.Pool(a.procs) as pool:
        for x in pool.imap_unordered(worker, jobs):
            res[x['fam']].append(x)
            print(f"{x['fam']} part {x['part']} {x['stats']} {x['secs']:.1f}s", flush=True)
    summ = {}
    for fam, xs in res.items():
        st = collections.Counter()
        for x in xs: st.update(x['stats'])
        alen = sorted(l for x in xs for l in x['alen']); secs = sum(x['secs'] for x in xs); tried = sum(st.values())
        lv = collections.Counter(); lg = collections.Counter()
        for x in xs: lv.update(x['levels']); lg.update(x['langs'])
        summ[fam] = dict(rows=st['ok'], attempts=tried, pass_rate=round(st['ok'] / max(1, tried), 4), gen_none=st['gen_none'], gen_error=st['gen_error'],
                         verify_fail=st['verify_fail'], dup_q=st['dup_q'], verify_pass_of_generated=round(st['ok'] / max(1, st['ok'] + st['verify_fail']), 4),
                         rows_per_s_per_core=round(st['ok'] / max(1e-9, secs), 2), ans_chars_p50=alen[len(alen) // 2] if alen else 0,
                         ans_chars_p90=alen[int(len(alen) * 0.9)] if alen else 0, est_tokens=int(sum(x['tokens'] for x in xs)),
                         bytes=sum(x['bytes'] for x in xs), levels=dict(sorted(lv.items())), langs=dict(lg))
    json.dump(dict(wall_s=round(time.time() - t0, 1), procs=a.procs, plain=a.plain, families=summ), open(f'{a.out_dir}/stats.json', 'w'), indent=1, ensure_ascii=False)
    print('SYNV_DONE', json.dumps(summ, ensure_ascii=False))


if __name__ == '__main__':
    main()
