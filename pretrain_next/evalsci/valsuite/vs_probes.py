"""Probe generators of the validation suite. Every item is plain data (text spans); scoring is in score_valsuite.py.

Procedural items (maths, code with tests) are generated here with fresh random numbers and names, so no model has seen
them; their answers are computed by code and checked (maths: independent recomputation; code: the correct body passes
its tests and every corrupted body fails at least one test). Text-derived items (cloze, fact pairs, stop and repetition
probes, held-out functions) inherit the contamination status of their source document (see build_valsuite.py).
"""
import ast, random, re, textwrap

# ----------------------------------------------------------------------------------------------------------- maths
NAMES_EN = ['Ava', 'Ben', 'Chloe', 'Dmitri', 'Elena', 'Farid', 'Grace', 'Hiro', 'Imani', 'Jonas', 'Kavya', 'Liam', 'Maya',
            'Nikolai', 'Omar', 'Priya', 'Quinn', 'Rosa', 'Sven', 'Tariq', 'Uma', 'Victor', 'Wen', 'Yara', 'Zoe']
NAMES_ZH = ['小明', '小红', '李华', '王芳', '张伟', '刘洋', '陈静', '赵磊', '孙丽', '周杰', '吴敏', '郑强']
ITEMS_EN = [('pencils', 'notebooks'), ('apples', 'oranges'), ('tickets', 'programs'), ('stamps', 'envelopes'),
            ('cups', 'plates'), ('bolts', 'nuts'), ('seeds', 'pots'), ('cables', 'adapters')]
ITEMS_ZH = [('铅笔', '笔记本'), ('苹果', '橙子'), ('门票', '节目单'), ('邮票', '信封'), ('杯子', '盘子')]


def _m_shop(r, zh):
    a, b, x, y = r.randint(2, 19), r.randint(3, 29), r.randint(2, 12), r.randint(2, 9)
    s1, s2 = a * x, b * y; tot = s1 + s2; z = (tot // 50 + 1 + r.randint(0, 2)) * 50; ch = z - tot
    if zh:
        n = r.choice(NAMES_ZH); i1, i2 = r.choice(ITEMS_ZH)
        q = f'商店里{i1}每支{a}元，{i2}每本{b}元。{n}买了{x}支{i1}和{y}本{i2}，付了{z}元。应找回多少元？'
        st = [f'{i1}的钱：{a} × {x} = {s1}', f'{i2}的钱：{b} × {y} = {s2}', f'一共：{s1} + {s2} = {tot}', f'找回：{z} - {tot} = {ch}']
    else:
        n = r.choice(NAMES_EN); i1, i2 = r.choice(ITEMS_EN)
        q = f'A shop sells {i1} at ${a} each and {i2} at ${b} each. {n} buys {x} {i1} and {y} {i2} and pays with ${z}. How much change does {n} get?'
        st = [f'{i1.capitalize()}: {a} * {x} = {s1}', f'{i2.capitalize()}: {b} * {y} = {s2}', f'Total: {s1} + {s2} = {tot}', f'Change: {z} - {tot} = {ch}']
    return q, st, ch, [(a * x, s1), (b * y, s2), (s1 + s2, tot), (z - tot, ch)]


def _m_rate(r, zh):
    v1, t1, v2, t2 = r.randint(30, 90), r.randint(2, 6), r.randint(20, 80), r.randint(1, 5)
    d1, d2 = v1 * t1, v2 * t2; d = d1 + d2
    if zh:
        q = f'一辆车先以每小时{v1}千米的速度行驶{t1}小时，再以每小时{v2}千米的速度行驶{t2}小时。一共行驶了多少千米？'
        st = [f'第一段：{v1} × {t1} = {d1}', f'第二段：{v2} × {t2} = {d2}', f'一共：{d1} + {d2} = {d}']
    else:
        q = f'A truck drives at {v1} km per hour for {t1} hours and then at {v2} km per hour for {t2} hours. How many kilometres does it drive in total?'
        st = [f'First part: {v1} * {t1} = {d1}', f'Second part: {v2} * {t2} = {d2}', f'Total: {d1} + {d2} = {d}']
    return q, st, d, [(d1, d1), (d2, d2), (d, d)]


def _m_discount(r, zh):
    p = r.randint(4, 40) * 10; pct = r.choice([10, 20, 25, 30, 40, 50]); k = r.randint(2, 6)
    off = p * pct // 100; np_ = p - off; tot = np_ * k
    if zh:
        q = f'一件外套原价{p}元，打折后便宜{pct}%。买{k}件一共要多少元？'
        st = [f'每件便宜：{p} × {pct} ÷ 100 = {off}', f'每件现价：{p} - {off} = {np_}', f'{k}件：{np_} × {k} = {tot}']
    else:
        q = f'A jacket costs ${p}. During a sale the price is reduced by {pct}%. How much do {k} jackets cost at the sale price?'
        st = [f'Discount per jacket: {p} * {pct} / 100 = {off}', f'Sale price: {p} - {off} = {np_}', f'{k} jackets: {np_} * {k} = {tot}']
    return q, st, tot, [(off, off), (np_, np_), (tot, tot)]


def _m_ages(r, zh):
    a = r.randint(6, 30); d = r.randint(2, 25); y = r.randint(2, 15)
    b = a + d; sa, sb = a + y, b + y; s = sa + sb
    if zh:
        n1, n2 = r.sample(NAMES_ZH, 2)
        q = f'{n1}今年{a}岁，{n2}比{n1}大{d}岁。{y}年后两人的年龄之和是多少？'
        st = [f'{n2}今年：{a} + {d} = {b}', f'{y}年后{n1}：{a} + {y} = {sa}', f'{y}年后{n2}：{b} + {y} = {sb}', f'和：{sa} + {sb} = {s}']
    else:
        n1, n2 = r.sample(NAMES_EN, 2)
        q = f'{n1} is {a} years old. {n2} is {d} years older than {n1}. What will the sum of their ages be in {y} years?'
        st = [f'{n2} now: {a} + {d} = {b}', f'{n1} in {y} years: {a} + {y} = {sa}', f'{n2} in {y} years: {b} + {y} = {sb}', f'Sum: {sa} + {sb} = {s}']
    return q, st, s, [(b, b), (sa, sa), (sb, sb), (s, s)]


def _m_rect(r, zh):
    w, l = r.randint(3, 40), r.randint(4, 60); k = r.randint(2, 9)
    ar = w * l; c = ar * k
    if zh:
        q = f'一块长方形地长{l}米、宽{w}米。每平方米要{k}千克肥料，一共需要多少千克？'
        st = [f'面积：{l} × {w} = {ar}', f'肥料：{ar} × {k} = {c}']
    else:
        q = f'A rectangular field is {l} m long and {w} m wide. Each square metre needs {k} kg of fertiliser. How many kilograms are needed?'
        st = [f'Area: {l} * {w} = {ar}', f'Fertiliser: {ar} * {k} = {c}']
    return q, st, c, [(ar, ar), (c, c)]


def _m_avg(r, zh):
    n = r.randint(3, 5); m = r.randint(40, 95)
    xs = [m + r.randint(-12, 12) for _ in range(n - 1)]; last = m * n - sum(xs)
    if last <= 0 or last > 200:
        last = abs(last) % 100 + 1
    tot = sum(xs) + last; avg_num = tot
    if tot % n:
        xs[0] += n - tot % n; tot = sum(xs) + last
    avg = tot // n; s0 = sum(xs)
    if zh:
        q = f'{n}次测验的分数是{"、".join(map(str, xs + [last]))}。平均分是多少？'
        st = [f'总分：{" + ".join(map(str, xs + [last]))} = {tot}', f'平均：{tot} ÷ {n} = {avg}']
    else:
        q = f'The scores of {n} tests are {", ".join(map(str, xs + [last]))}. What is the mean score?'
        st = [f'Sum: {" + ".join(map(str, xs + [last]))} = {tot}', f'Mean: {tot} / {n} = {avg}']
    return q, st, avg, [(tot, tot), (avg, avg)]


def _m_seq(r, zh):
    a, d, n = r.randint(1, 30), r.randint(2, 15), r.randint(8, 40)
    t = a + (n - 1) * d
    if zh:
        q = f'一个等差数列的首项是{a}，公差是{d}。第{n}项是多少？'
        st = [f'第{n}项：{a} + ({n} - 1) × {d} = {a} + {(n - 1) * d} = {t}']
    else:
        q = f'An arithmetic sequence starts at {a} and increases by {d} each term. What is term number {n}?'
        st = [f'(n - 1) * d: ({n} - 1) * {d} = {(n - 1) * d}', f'Term {n}: {a} + {(n - 1) * d} = {t}']
    return q, st, t, [((n - 1) * d, (n - 1) * d), (t, t)]


def _m_frac(r, zh):
    den = r.choice([3, 4, 5, 6, 8]); num = r.randint(1, den - 1); tot = den * r.randint(5, 40); u = r.randint(2, 9)
    part = tot * num // den; rest = tot - part; c = rest * u
    if zh:
        q = f'仓库里有{tot}箱货，先运走了{num}/{den}。剩下的每箱运费{u}元，剩下的一共要多少运费？'
        st = [f'运走：{tot} × {num} ÷ {den} = {part}', f'剩下：{tot} - {part} = {rest}', f'运费：{rest} × {u} = {c}']
    else:
        q = f'A warehouse has {tot} boxes. {num}/{den} of them are shipped on Monday. Shipping the rest costs ${u} per box. What does shipping the rest cost?'
        st = [f'Shipped Monday: {tot} * {num} / {den} = {part}', f'Rest: {tot} - {part} = {rest}', f'Cost: {rest} * {u} = {c}']
    return q, st, c, [(part, part), (rest, rest), (c, c)]


def _m_share(r, zh):
    k = r.randint(3, 9); per = r.randint(4, 30); extra = r.randint(1, k - 1); tot = k * per + extra
    if zh:
        q = f'把{tot}颗糖平均分给{k}个小朋友，每人最多分几颗？还剩几颗？请回答每人分到的颗数。'
        st = [f'{tot} ÷ {k} = {per} 余 {extra}']
    else:
        q = f'{tot} marbles are shared equally among {k} children, as many as possible each. How many marbles does each child get?'
        st = [f'{tot} / {k} = {per} remainder {extra}', f'Check: {k} * {per} + {extra} = {tot}']
    return q, st, per, [(per, per)]


def _m_work(r, zh):
    a, b, h = r.randint(5, 30), r.randint(5, 30), r.randint(2, 8)
    pa, pb = a * h, b * h; s = pa + pb; left = r.randint(1, 10) * 10 + s; rem = left - s
    if zh:
        q = f'甲每小时做{a}个零件，乙每小时做{b}个零件。两人一起做{h}小时后，离{left}个零件的任务还差多少个？'
        st = [f'甲：{a} × {h} = {pa}', f'乙：{b} × {h} = {pb}', f'一共：{pa} + {pb} = {s}', f'还差：{left} - {s} = {rem}']
    else:
        q = f'Worker A makes {a} parts per hour and worker B makes {b} parts per hour. After working together for {h} hours, how many parts are still missing from an order of {left}?'
        st = [f'A: {a} * {h} = {pa}', f'B: {b} * {h} = {pb}', f'Together: {pa} + {pb} = {s}', f'Missing: {left} - {s} = {rem}']
    return q, st, rem, [(pa, pa), (pb, pb), (s, s), (rem, rem)]


MATH_FAMILIES = [_m_shop, _m_rate, _m_discount, _m_ages, _m_rect, _m_avg, _m_seq, _m_frac, _m_share, _m_work]


def _check_step(step):
    """Independent recomputation: the part after the label is split on '='; every segment that is pure arithmetic must
    evaluate to the same value (handles chains such as 'a + (n - 1) * d = a + 70 = 75')."""
    s = step.replace('×', '*').replace('÷', '/')
    s = re.split(r'[:：]', s)[-1]
    s = re.split(r'余|remainder', s)[0]
    vals = []
    for seg in s.split('='):
        seg = seg.strip()
        if seg and re.fullmatch(r'[0-9 +\-*/().]+', seg):
            try:
                vals.append(eval(seg, {'__builtins__': {}}))     # noqa: S307  digits and operators only (regex above)
            except Exception:
                return False
    return len(vals) >= 2 and all(abs(v - vals[0]) < 1e-9 for v in vals)


def math_items(rng, n, zh_share):
    out, seen = [], set()
    while len(out) < n:
        zh = rng.random() < zh_share; fam = rng.choice(MATH_FAMILIES)
        q, steps, ans, _ = fam(rng, zh)
        if q in seen or not all(_check_step(s) for s in steps if not (('remainder' in s or '余' in s) and '/' in s or '÷' in s and '余' in s)):
            continue
        seen.add(q)
        last_num = [int(x) for x in re.findall(r'= (\d+)', steps[-1])]
        assert ans in last_num or fam is _m_share, (q, steps, ans)
        # corruption 1: one step's result wrong by a small amount (later steps unchanged => an inconsistent solution)
        k = rng.randrange(len(steps)); s = steps[k]; mm = list(re.finditer(r'= (\d+)', s))
        m = mm[-1] if mm else None
        bad_steps = None
        if m:
            v = int(m.group(1)); dv = rng.choice([-10, -2, -1, 1, 2, 10]); wv = max(0, v + dv)
            if wv != v:
                bad_steps = steps[:k] + [s[:m.start(1)] + str(wv) + s[m.end(1):]] + steps[k + 1:]
        # corruption 2: final answer wrong
        dv = rng.choice([-10, -3, -1, 1, 3, 10]); wa = max(0, ans + dv) if ans + dv != ans else ans + 1
        if wa == ans:
            wa = ans + 1
        opts = sorted({ans, wa, ans + rng.choice([5, 7, 11]), max(0, ans - rng.choice([4, 6, 9])), ans * 2 if ans else 3})
        opts = [o for o in opts if o != ans][:3] + [ans]; rng.shuffle(opts)
        out.append(dict(id=f'math{len(out):05d}', lang='zh' if zh else 'en', family=fam.__name__[3:], question=q, steps=steps,
                        answer=ans, bad_step_index=k if bad_steps else None, bad_steps=bad_steps, bad_answer=wa,
                        mc_options=opts, mc_gold=opts.index(ans), verified=True))
    return out


def render_math(item, steps=None, answer=None):
    """Plain (base-model) rendering: prefix, list of step strings, answer line."""
    zh = item['lang'] == 'zh'
    prefix = (f'问题：{item["question"]}\n解答：\n' if zh else f'Question: {item["question"]}\nAnswer:\n')
    st = steps if steps is not None else item['steps']
    a = item['answer'] if answer is None else answer
    ans = (f'答案是 {a}。' if zh else f'The answer is {a}.')
    return prefix, st, ans


# ----------------------------------------------------------------------------------------------- code with tests
CODE_TEMPLATES = [
    # (name stem, args, docstring, correct body, list of corrupted bodies, test inputs generator)
    ('sum_even', 'nums', 'Return the sum of the even numbers in nums.',
     ['total = 0', 'for x in nums:', '    if x % 2 == 0:', '        total += x', 'return total'],
     [['total = 0', 'for x in nums:', '    if x % 2 == 1:', '        total += x', 'return total'],
      ['total = 1', 'for x in nums:', '    if x % 2 == 0:', '        total += x', 'return total']],
     lambda r: [([r.randint(-20, 20) for _ in range(r.randint(3, 8))],) for _ in range(6)]),
    ('count_above', 'nums, k', 'Return how many numbers in nums are strictly greater than k.',
     ['count = 0', 'for x in nums:', '    if x > k:', '        count += 1', 'return count'],
     [['count = 0', 'for x in nums:', '    if x >= k:', '        count += 1', 'return count'],
      ['count = 0', 'for x in nums:', '    if x < k:', '        count += 1', 'return count']],
     lambda r: [([r.randint(0, 9) for _ in range(r.randint(4, 9))], r.randint(2, 7)) for _ in range(6)]),
    ('running_max', 'nums', 'Return a list whose i-th item is the largest of nums[0..i].',
     ['out = []', 'best = None', 'for x in nums:', '    if best is None or x > best:', '        best = x', '    out.append(best)', 'return out'],
     [['out = []', 'best = None', 'for x in nums:', '    if best is None or x < best:', '        best = x', '    out.append(best)', 'return out'],
      ['out = []', 'best = None', 'for x in nums:', '    if best is None or x > best:', '        best = x', 'out.append(best)', 'return out']],
     lambda r: [([r.randint(-9, 9) for _ in range(r.randint(3, 7))],) for _ in range(6)]),
    ('reverse_words', 's', 'Return s with the order of its space-separated words reversed.',
     ['words = s.split()', 'return " ".join(reversed(words))'],
     [['words = s.split()', 'return " ".join(words)'], ['words = s.split()', 'return "".join(reversed(words))']],
     lambda r: [(' '.join(r.sample(['red', 'fox', 'sky', 'tea', 'map', 'owl', 'ink', 'sun'], r.randint(2, 5))),) for _ in range(6)]),
    ('count_vowels', 's', 'Return the number of vowels (a, e, i, o, u, lower or upper case) in s.',
     ['return sum(1 for ch in s.lower() if ch in "aeiou")'],
     [['return sum(1 for ch in s if ch in "aeiou")'], ['return sum(1 for ch in s.lower() if ch not in "aeiou")']],
     lambda r: [(''.join(r.choice('aEbIcOdUxyz') for _ in range(r.randint(4, 12))),) for _ in range(6)]),
    ('second_largest', 'nums', 'Return the second largest distinct value in nums (nums has at least two distinct values).',
     ['vals = sorted(set(nums))', 'return vals[-2]'],
     [['vals = sorted(set(nums))', 'return vals[-1]'], ['vals = sorted(nums)', 'return vals[-2]']],
     lambda r: [(r.sample(range(-30, 30), r.randint(3, 6)) + [0, 0],) for _ in range(6)]),
    ('clamp_all', 'nums, lo, hi', 'Return a new list with every value of nums limited to the range [lo, hi].',
     ['return [min(max(x, lo), hi) for x in nums]'],
     [['return [max(min(x, lo), hi) for x in nums]'], ['return [min(max(x, lo), hi) for x in nums[1:]]']],
     lambda r: [([r.randint(-20, 20) for _ in range(5)], -5, r.randint(1, 9)) for _ in range(6)]),
    ('is_palindrome', 's', 'Return True if s reads the same forwards and backwards, ignoring case and spaces.',
     ['t = s.replace(" ", "").lower()', 'return t == t[::-1]'],
     [['t = s.replace(" ", "")', 'return t == t[::-1]'], ['t = s.replace(" ", "").lower()', 'return t == t[1:][::-1]']],
     lambda r: [(w,) for w in ['Level', 'nurses run', 'abca', 'Step on no pets', 'xyz', 'Aa']]),
    ('pairs_sum', 'nums, target', 'Return the number of index pairs i < j with nums[i] + nums[j] == target.',
     ['n = 0', 'for i in range(len(nums)):', '    for j in range(i + 1, len(nums)):', '        if nums[i] + nums[j] == target:', '            n += 1', 'return n'],
     [['n = 0', 'for i in range(len(nums)):', '    for j in range(i, len(nums)):', '        if nums[i] + nums[j] == target:', '            n += 1', 'return n'],
      ['n = 0', 'for i in range(len(nums)):', '    for j in range(i + 1, len(nums) - 1):', '        if nums[i] + nums[j] == target:', '            n += 1', 'return n']],
     lambda r: [([r.randint(0, 6) for _ in range(r.randint(4, 8))], r.randint(3, 8)) for _ in range(6)]),
    ('chunk', 'items, size', 'Split items into consecutive lists of length size; the last list may be shorter.',
     ['return [items[i:i + size] for i in range(0, len(items), size)]'],
     [['return [items[i:i + size] for i in range(0, len(items) - 1, size)]'], ['return [items[i:i + size - 1] for i in range(0, len(items), size)]']],
     lambda r: [(list(range(r.randint(3, 11))), r.randint(2, 4)) for _ in range(6)]),
    ('dedupe_keep_order', 'items', 'Return items without duplicates, keeping the first occurrence of each value.',
     ['seen = set()', 'out = []', 'for x in items:', '    if x not in seen:', '        seen.add(x)', '        out.append(x)', 'return out'],
     [['seen = set()', 'out = []', 'for x in items:', '    if x in seen:', '        seen.add(x)', '        out.append(x)', 'return out'],
      ['return sorted(set(items))']],
     lambda r: [([r.choice([5, 3, 9, 1, 7]) for _ in range(r.randint(4, 9))],) for _ in range(6)]),
    ('digit_sum', 'n', 'Return the sum of the decimal digits of the non-negative integer n.',
     ['total = 0', 'while n > 0:', '    total += n % 10', '    n //= 10', 'return total'],
     [['total = 0', 'while n > 9:', '    total += n % 10', '    n //= 10', 'return total'],
      ['total = 0', 'while n > 0:', '    total += n // 10', '    n //= 10', 'return total']],
     lambda r: [(r.randint(10, 99999),) for _ in range(6)]),
]
FN_PREFIX = ['', 'get_', 'compute_', 'calc_', 'find_']


def _func_src(name, args, doc, body):
    return f'def {name}({args}):\n    """{doc}"""\n' + ''.join('    ' + l + '\n' for l in body)


def _run(src, name, inputs):
    ns = {}
    exec(src, ns)                                           # noqa: S102  our own generated template code only
    f = ns[name]; out = []
    for a in inputs:
        try:
            out.append(repr(f(*[list(x) if isinstance(x, list) else x for x in a])))
        except Exception as e:                                 # a crash counts as a different result
            out.append('EXC:' + type(e).__name__)
    return out


def code_pair_items(rng, n):
    out = []
    while len(out) < n:
        stem, args, doc, good, bads, gen = rng.choice(CODE_TEMPLATES)
        name = rng.choice(FN_PREFIX) + stem + ('' if rng.random() < 0.5 else f'_{rng.randint(2, 99)}')
        inputs = gen(rng); ref = _run(_func_src(name, args, doc, good), name, inputs)
        bad = rng.choice(bads); got = _run(_func_src(name, args, doc, bad), name, inputs)
        if got == ref:                                     # this corruption is not caught by these inputs: try again
            continue
        tests = [f'assert {name}({", ".join(map(repr, a))}) == {v}' for a, v in zip(inputs[:3], ref[:3])]
        header = f'def {name}({args}):\n    """{doc}"""\n'
        out.append(dict(id=f'cpair{len(out):05d}', lang='python', template=stem, prompt=header,
                        good=''.join('    ' + l + '\n' for l in good), bad=''.join('    ' + l + '\n' for l in bad),
                        tests=tests, verified=True))
    return out


def code_fn_items(docs, rng, n, max_prefix=3000):
    """Held-out functions from real Python files: prefix (file up to and including the def line and docstring), body."""
    out = []
    for d in docs:
        src = d['text']
        try:
            tree = ast.parse(src)
        except Exception:
            continue
        lines = src.splitlines(keepends=True)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.body:
                continue
            b0 = node.body[0]
            has_doc = isinstance(b0, ast.Expr) and isinstance(getattr(b0, 'value', None), ast.Constant) and isinstance(b0.value.value, str)
            body_nodes = node.body[1:] if has_doc else node.body
            if not body_nodes:
                continue
            start = body_nodes[0].lineno - 1; end = node.end_lineno
            body = ''.join(lines[start:end])
            nl = body.count('\n')
            if nl < 3 or nl > 40 or len(body) > 2500 or body.strip().startswith('pass'):
                continue
            prefix = ''.join(lines[:start])[-max_prefix:]
            ind = re.match(r'\s*', lines[start]).group(0)
            out.append(dict(id=f'cfn{len(out):05d}', lang='python', src_doc=d['id'], prefix=prefix, body=body, indent=ind,
                            contam=d.get('contam')))
            break                                          # one function per file keeps the items diverse
        if len(out) >= n:
            break
    return out


# ----------------------------------------------------------------------------------------------- text-derived probes
YEAR_EN = re.compile(r'(?<![\d$£€])(1[0-9]{3}|20[0-2][0-9])(?![\d%])')
YEAR_ZH = re.compile(r'(1[0-9]{3}|20[0-2][0-9])(?=年)')
ENT_EN = re.compile(r'(?<=[a-z,;] )((?:[A-Z][a-z]{2,}\s){1,2}[A-Z][a-z]{2,})')


def _sentences(text, zh):
    if zh:
        return [s for s in re.split(r'(?<=[。！？])', text) if s.strip()]
    return [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z])', text) if s.strip()]


def cloze_items(docs, rng, n, kind):
    """Year cloze (en/zh) and entity cloze (en) with 3 same-type distractors; ctx = last <=800 chars before the span."""
    pool_ent = []
    if kind == 'entity':
        for d in docs:
            pool_ent += ENT_EN.findall(d['text'][:20000])
        pool_ent = sorted(set(pool_ent))
    out = []
    order = list(range(len(docs))); rng.shuffle(order)
    for i in order:
        d = docs[i]; t = d['text'][:30000]; zh = d['lang'] == 'zh'
        rx = (YEAR_ZH if zh else YEAR_EN) if kind == 'year' else ENT_EN
        ms = [m for m in rx.finditer(t) if m.start() > 200]
        if not ms:
            continue
        m = rng.choice(ms); gold = m.group(1)
        if kind == 'year':
            y = int(gold); ds = set()
            while len(ds) < 3:
                c = y + rng.choice([-1, 1]) * rng.randint(1, 40)
                if c != y and 1000 <= c <= 2029:
                    ds.add(str(c))
            ds = sorted(ds)
        else:
            cand = [e for e in rng.sample(pool_ent, min(400, len(pool_ent))) if e != gold and abs(len(e) - len(gold)) <= 6
                    and e.split()[0] != gold.split()[0]]
            if len(cand) < 3:
                continue
            ds = cand[:3]
        sent_end = t.find('。' if zh else '. ', m.end())
        sent_end = len(t) if sent_end < 0 else sent_end + 1
        rest = t[m.end():min(sent_end, m.end() + 300)]
        opts = ds + [gold]; rng.shuffle(opts)
        out.append(dict(id=f'cloze_{kind}_{d["lang"]}_{len(out):05d}', lang=d['lang'], kind=kind, src_doc=d['id'],
                        ctx=t[max(0, m.start() - 800):m.start()], options=opts, gold=opts.index(gold), rest=rest,
                        contam=d.get('contam')))
        if len(out) >= n:
            break
    return out


def eot_items(docs, rng, n):
    """Whole short documents (natural end). Scorer compares P(EOT) at the true end vs at a mid-document paragraph break."""
    out = []
    for d in docs:
        t = d['text'].rstrip()
        if not (800 <= len(t.encode()) <= 6000):
            continue
        cuts = [m.end() for m in re.finditer(r'\n\n|\n', t) if 0.25 * len(t) < m.end() < 0.8 * len(t)]
        if not cuts:
            continue
        out.append(dict(id=f'eot{len(out):05d}', lang=d['lang'], domain=d['domain'], src_doc=d['id'], text=t,
                        mid_cut=rng.choice(cuts), contam=d.get('contam')))
        if len(out) >= n:
            break
    return out


def rep_items(docs, rng, n):
    """Repetition propensity: context = sentences s0..sk (+ sk repeated r times); continuation A = sk again (the loop),
    B = s(k+1) (the truth). Healthy: B more likely than A, and the preference survives r = 1, 2 repeats."""
    out = []
    for d in docs:
        zh = d['lang'] == 'zh'; ss = _sentences(d['text'][:8000], zh)
        ss = [s.strip() for s in ss if 25 <= len(s.strip()) <= 300]
        if len(ss) < 5:
            continue
        k = rng.randint(2, min(len(ss) - 2, 6))
        out.append(dict(id=f'rep{len(out):05d}', lang=d['lang'], domain=d['domain'], src_doc=d['id'], sents=ss[:k + 1],
                        true_next=ss[k + 1], sep='' if zh else ' ', contam=d.get('contam')))
        if len(out) >= n:
            break
    return out


def fact_pairs(cloze):
    """Contrastive fact pairs from cloze items: the whole sentence remainder with the gold vs one distractor."""
    out = []
    for c in cloze:
        bad = c['options'][(c['gold'] + 1) % len(c['options'])]
        out.append(dict(id='fact_' + c['id'], lang=c['lang'], kind=c['kind'], ctx=c['ctx'], good=c['options'][c['gold']] + c['rest'],
                        bad=bad + c['rest'], contam=c.get('contam')))
    return out


def chat_end_items(math):
    """Chat stop probe: user = maths question, assistant = concise steps + answer. Scorer compares P(END) after the
    answer line (should be high) with P(END) after the first step (should be low)."""
    out = []
    for m in math:
        p, st, ans = render_math(m)
        if len(st) < 2:
            continue
        out.append(dict(id='chatend_' + m['id'], lang=m['lang'], user=m['question'], steps=st, answer_line=ans))
    return out
