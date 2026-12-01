#!/usr/bin/env python3
"""gen_codetable.py - programmatic CODE-OUTPUT-PREDICTION (code_io), TABLE/DATA QUESTION (table) and STRING-MANIPULATION (string)
task generators for the fmt_follow / concise_reason slices (2026-12-01).

Contract: fmt_item.py (Items only, no format instruction; builder adds it).
  GENERATORS = {"<family>.<subtask>": dict(fn=f(rng, lang) -> Item | None, langs=(...), weight=w)}

code_io : short Python programs assembled from ~35 composable snippet templates with random identifiers / constants / data.
          The template predicts its own stdout and writes the trace steps from the same computation; the program is then
          EXECUTED in a sandbox (restricted builtins, only `math` importable, sys.settrace step budget) and the item is
          rejected unless the executed stdout equals the template's prediction (so steps and gold always agree).
table   : small realistic tables (14 en + 12 zh domains), rendered as Markdown / CSV / aligned text / JSON records;
          lookup, extreme, aggregate, count, percent, top-k, filter (table gold), derived column, group-by (json), timetable.
string  : character / word level tasks on a built-in pool of hand-written + grammar-composed sentences (en and zh).

Self-test:  nice -n 19 python3 gen_codetable.py --n 2000 --seed 1
"""
import builtins, collections, json, math, os, re, sys, time
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fmt_item  # noqa: E402

SRC = "gen_codetable"
STATS = collections.Counter()  # internal reject reasons (self-test diagnostics only)


def mk(task, family, lang, question, atype, gold, steps=(), diff="medium", **kw):
    return fmt_item.item(task, family, lang, question, atype, gold, steps=steps, difficulty=diff, source=SRC,
                         license="generated", **kw)


def tl(z, en, zh):
    return en if z == "en" else zh


def jn(z, xs):
    return (", " if z == "en" else "、").join(map(str, xs))


def arrow(xs):
    return " → ".join(map(str, xs))


def fnum(x):
    """canonical number string for an exact value (int / Fraction) with <= 2 decimals, else None"""
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    for d in (1, 2):
        y = x * 10 ** d
        if y.denominator == 1:
            n = y.numerator
            s = "-" if n < 0 else ""
            n = abs(n)
            return s + f"{n // 10 ** d}.{n % 10 ** d:0{d}d}".rstrip("0").rstrip(".")
    return None


def round_half_up(x, nd):
    """round an exact Fraction to nd decimals; None when exactly on a .5 boundary (ambiguous rounding)"""
    y = Fraction(x) * 10 ** nd
    fl = y.numerator // y.denominator
    frac = y - fl
    if frac == Fraction(1, 2):
        return None
    v = fl + (1 if frac > Fraction(1, 2) else 0)
    return fnum(Fraction(v, 10 ** nd))


# ======================================================================================================================
# sandbox
# ======================================================================================================================
_SAFE = ["abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "int", "isinstance", "len", "list",
         "map", "max", "min", "range", "repr", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip", "chr", "ord",
         "pow", "ValueError", "KeyError", "IndexError", "ZeroDivisionError", "TypeError", "Exception", "AttributeError",
         "__build_class__", "object", "None", "True", "False"]
_SAFE_B = {n: getattr(builtins, n) for n in _SAFE if hasattr(builtins, n)}
_IMPORTABLE = {"math": math}


class _Budget(Exception):
    pass


def _imp(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    if name in _IMPORTABLE and level == 0:
        return _IMPORTABLE[name]
    raise ImportError("blocked: " + name)


def run_prog(code, ret_expr=None, limit=30000):
    """execute generated code; returns (stdout_text, ret_value) or None on any error / budget overflow"""
    buf = []
    nchar = [0]

    def _print(*args, sep=" ", end="\n"):
        s = sep.join(map(str, args)) + end
        nchar[0] += len(s)
        if nchar[0] > 2000 or len(buf) > 60:
            raise _Budget()
        buf.append(s)

    b = dict(_SAFE_B)
    b["print"] = _print
    b["__import__"] = _imp
    g = {"__builtins__": b, "__name__": "prog"}
    cnt = [0]

    def tracer(frame, event, arg):
        cnt[0] += 1
        if cnt[0] > limit:
            raise _Budget()
        return tracer

    old = sys.gettrace()
    try:
        co = compile(code, "<prog>", "exec")
        ce = compile(ret_expr, "<ret>", "eval") if ret_expr else None
        sys.settrace(tracer)
        try:
            exec(co, g)
            ret = eval(ce, g) if ce is not None else None
        finally:
            sys.settrace(old)
    except BaseException:  # noqa
        sys.settrace(old)
        return None
    return "".join(buf), ret


def clean_out(text):
    lines = [ln.rstrip() for ln in text.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


# ======================================================================================================================
# code_io: identifier pools + snippet templates
# ======================================================================================================================
LISTN = ["nums", "values", "data", "items", "scores", "arr", "xs", "vals", "seq", "numbers", "points", "marks", "temps",
         "prices", "readings", "weights", "ages", "sizes", "levels", "costs", "heights", "votes", "loads", "lst", "series",
         "samples", "amounts", "ranks", "grid_row", "queue"]
LISTN2 = ["ys", "picked", "kept", "chosen", "out", "filtered", "mapped", "selected", "bucket", "res_list", "zs", "result",
          "subset", "trimmed", "found", "tmp", "new_list", "batch", "good", "keep"]
SCAL = ["total", "acc", "result", "s", "count", "res", "agg", "running", "score", "tally", "hits", "cur", "value", "m", "z",
        "out", "summed", "acc_val", "t", "q", "w", "level", "budget", "pos"]
LOOPV = ["x", "v", "n", "item", "num", "val", "e", "el", "k", "a", "y", "p", "d", "u"]
CNTN = ["n", "steps", "rounds", "iters", "count", "c", "loops", "turns", "moves", "k"]
FUNCN = ["f", "g", "h", "helper", "compute", "transform", "process", "calc", "step", "combine", "mystery", "solve", "walk",
         "fold", "shrink", "grow", "twist", "scan", "build", "update", "apply_rule", "crunch", "reduce_it", "go", "run",
         "work", "visit", "churn", "spin", "mix"]
STRN = ["s", "text", "word", "msg", "line", "label", "phrase", "raw", "token", "caption", "entry", "note", "src", "tag"]
STRN2 = ["t", "clean", "out", "res", "norm", "fixed", "tidy", "result", "new_s", "u", "cooked", "shaped"]
DICTN = ["d", "counts", "freq", "table", "lookup", "inventory", "stock", "mapping", "tally_map", "seen", "registry", "book",
         "index", "info", "hist", "bins"]
PAIRS = [("a", "b"), ("p", "q"), ("m", "n"), ("x", "y"), ("u", "w"), ("lo", "hi"), ("i", "j"), ("big", "small")]
CW = ["apple", "banana", "cherry", "kiwi", "mango", "pear", "plum", "grape", "lemon", "lime", "melon", "peach", "fig", "date",
      "olive", "onion", "carrot", "pepper", "bean", "rice", "bread", "cake", "tea", "milk", "salt", "honey", "river", "stone",
      "cloud", "storm", "tiger", "eagle", "otter", "panda", "whale", "horse", "mouse", "zebra", "camel", "robin", "red", "blue",
      "green", "amber", "ivory", "coral", "teal", "navy", "gold", "silver", "north", "south", "east", "west", "alpha", "delta",
      "gamma", "omega", "pixel", "vector", "matrix", "laser", "rocket", "planet", "comet", "orbit", "garden", "window", "pencil",
      "paper", "table", "chair", "lamp", "clock", "piano", "violin", "drum", "flute", "sun", "moon", "star", "sky", "sea",
      "owl", "fox", "cat", "dog", "bee", "ant", "oak", "pine", "rose", "lily", "jade", "ruby", "opal", "iron", "copper",
      "bridge", "tower", "castle", "valley", "island", "desert", "forest", "meadow", "harbor", "canyon"]
NAMES_CODE = ["ana", "ben", "cara", "dev", "eli", "finn", "gia", "hugo", "ivy", "jay", "kim", "leo", "mia", "nora", "omar",
              "pia", "quin", "ray", "sara", "tom", "uma", "vic", "wes", "xena", "yan", "zoe", "lena", "max", "ola", "raj",
              "sven", "tara", "ugo", "vera", "will", "yuki", "zane", "bo", "cy", "di"]


class Names:
    def __init__(self, r):
        self.r = r
        self.used = set()

    def get(self, pool):
        c = [p for p in pool if p not in self.used]
        n = self.r.choice(c)
        self.used.add(n)
        return n

    def pair(self):
        c = [p for p in PAIRS if p[0] not in self.used and p[1] not in self.used]
        a, b = self.r.choice(c)
        self.used.update((a, b))
        return a, b


def S(lines, out, steps, lvl=1, loop_print=False):
    return dict(lines=lines, out=[str(o) for o in out], steps=steps, lvl=lvl, loop_print=loop_print)


def _cond(r, v, allow_neg=False):
    k = r.choice(["even", "odd", "gt", "lt", "mod", "ge", "le"])
    if k == "even":
        return f"{v} % 2 == 0", (lambda a: a % 2 == 0)
    if k == "odd":
        return r.choice([f"{v} % 2 == 1", f"{v} % 2 != 0"]), (lambda a: a % 2 == 1)
    if k in ("gt", "ge", "lt", "le"):
        t = r.randint(4, 14)
        op = {"gt": ">", "ge": ">=", "lt": "<", "le": "<="}[k]
        f = {"gt": lambda a: a > t, "ge": lambda a: a >= t, "lt": lambda a: a < t, "le": lambda a: a <= t}[k]
        return f"{v} {op} {t}", f
    m = r.randint(3, 5)
    return f"{v} % {m} == 0", (lambda a: a % m == 0)


def _ints(r, lo, hi, n_lo, n_hi):
    return [r.randint(lo, hi) for _ in range(r.randint(n_lo, n_hi))]


# ---------------------------------------------------------------- loops with accumulators
def sn_acc(r, z, N):
    xs, acc, v = N.get(LISTN), N.get(SCAL), N.get(LOOPV)
    data = _ints(r, 1, 20, 4, 7)
    cond, p = _cond(r, v)
    c = r.randint(2, 5)
    ex = r.choice(["v", "v", "mul", "sq", "add"])
    expr = {"v": v, "mul": f"{v} * {c}", "sq": f"{v} * {v}", "add": f"{v} + {c}"}[ex]
    fx = {"v": lambda a: a, "mul": lambda a: a * c, "sq": lambda a: a * a, "add": lambda a: a + c}[ex]
    fs = {"v": None, "mul": lambda a: f"{a} * {c}", "sq": lambda a: f"{a} * {a}", "add": lambda a: f"{a} + {c}"}[ex]
    use_else = r.random() < 0.3
    init = r.choice([0, 0, 0, r.randint(1, 10)])
    hit = [a for a in data if p(a)]
    miss = [a for a in data if not p(a)]
    if not hit or (use_else and not miss):
        return None
    contrib = [fx(a) for a in hit]
    res = init + sum(contrib) - (sum(miss) if use_else else 0)
    lines = [f"{xs} = {data!r}", f"{acc} = {init}", f"for {v} in {xs}:", f"    if {cond}:", f"        {acc} += {expr}"]
    if use_else:
        lines += ["    else:", f"        {acc} -= {v}"]
    lines.append(f"print({acc})")
    st = [r.choice([tl(z, f"Values of {xs} with {cond}: {jn(z, hit)}.", f"{xs} 中满足 {cond} 的值：{jn(z, hit)}。"),
                    tl(z, f"The condition {cond} holds for {jn(z, hit)}.", f"条件 {cond} 对 {jn(z, hit)} 成立。")])]
    if fs:
        st.append(tl(z, f"Each of them adds {expr}: " + ", ".join(f"{fs(a)} = {fx(a)}" for a in hit) + ".",
                     f"每个这样的值累加 {expr}：" + "，".join(f"{fs(a)} = {fx(a)}" for a in hit) + "。"))
    if use_else:
        st.append(tl(z, f"The other values are subtracted: {jn(z, miss)}.", f"其余的值被减去：{jn(z, miss)}。"))
    parts = [str(init)] if init else []
    for q in contrib:
        parts.append(("+ " if parts else "") + str(q))
    if use_else:
        parts += [f"- {m}" for m in miss]
    e = " ".join(parts)
    st.append(tl(z, f"{acc} = {e} = {res}." if e != str(res) else f"{acc} = {res}.",
                 f"{acc} = {e} = {res}。" if e != str(res) else f"{acc} = {res}。"))
    return S(lines, [res], st, 0 if (not use_else and ex == "v") else 1)


def sn_while(r, z, N):
    k = r.choice(["grow", "revdig", "digsum", "gcd", "collatz", "halve"])
    if k == "grow":
        x, n = N.get(SCAL), N.get(CNTN)
        x0, m, c, lim = r.randint(1, 5), r.randint(2, 3), r.randint(0, 3), r.randint(20, 150)
        seq = [x0]
        while seq[-1] < lim and len(seq) < 12:
            seq.append(seq[-1] * m + c)
        it = len(seq) - 1
        if seq[-1] < lim or it < 2:
            return None
        upd = f"{x} = {x} * {m} + {c}" if c else r.choice([f"{x} = {x} * {m}", f"{x} *= {m}"])
        lines = [f"{x} = {x0}", f"{n} = 0", f"while {x} < {lim}:", f"    {upd}", f"    {n} += 1", f"print({n}, {x})"]
        st = [tl(z, f"{x} takes the values {arrow(seq)}.", f"{x} 依次取值 {arrow(seq)}。"),
              tl(z, f"At {x} = {seq[-1]} the test {x} < {lim} fails; the body ran {it} times, so {n} = {it}.",
                 f"{x} = {seq[-1]} 时 {x} < {lim} 不成立，循环体执行了 {it} 次，{n} = {it}。")]
        return S(lines, [f"{it} {seq[-1]}"], st, 1)
    if k in ("revdig", "digsum"):
        n = N.get(["n", "num", "x", "m", "code"])
        a = N.get(["rev", "out", "res", "flipped", "back"] if k == "revdig" else ["acc", "s", "total", "digit_sum", "dsum"])
        n0 = r.randint(100, 99999)
        if k == "digsum" and r.random() < 0.5:
            n0 = r.randint(1000, 999999)
        digs = [int(d) for d in str(n0)][::-1]
        seq = [0]
        for d in digs:
            seq.append(seq[-1] * 10 + d if k == "revdig" else seq[-1] + d)
        body = f"    {a} = {a} * 10 + {n} % 10" if k == "revdig" else r.choice([f"    {a} += {n} % 10", f"    {a} = {a} + {n} % 10"])
        lines = [f"{n} = {n0}", f"{a} = 0", f"while {n} > 0:", body, r.choice([f"    {n} //= 10", f"    {n} = {n} // 10"]),
                 f"print({a})"]
        st = [tl(z, f"{n} % 10 peels digits from the right: {jn(z, digs)}.", f"{n} % 10 从右往左依次取出各位数字：{jn(z, digs)}。"),
              tl(z, f"{a} goes {arrow(seq)}, and the loop ends when {n} reaches 0.", f"{a} 依次变为 {arrow(seq)}，{n} 变成 0 时循环结束。")]
        return S(lines, [seq[-1]], st, 1)
    if k == "gcd":
        a, b = N.pair()
        g = r.randint(2, 15)
        p, q = r.randint(2, 15) * g, r.randint(2, 15) * g
        if p == q:
            return None
        pairs = [(p, q)]
        while pairs[-1][1]:
            u, w = pairs[-1]
            pairs.append((w, u % w))
        if len(pairs) > 8:
            return None
        lines = [f"{a}, {b} = {p}, {q}", f"while {b}:", f"    {a}, {b} = {b}, {a} % {b}", f"print({a})"]
        st = [tl(z, f"({a}, {b}) goes " + arrow(f"({u}, {w})" for u, w in pairs) + ".", f"({a}, {b}) 依次为 " + arrow(f"({u}, {w})" for u, w in pairs) + "。"),
              tl(z, f"When {b} becomes 0 the loop stops with {a} = {pairs[-1][0]} (the gcd).", f"{b} 变为 0 时循环停止，此时 {a} = {pairs[-1][0]}（即最大公约数）。")]
        return S(lines, [pairs[-1][0]], st, 1)
    if k == "collatz":
        n, c = N.get(["n", "x", "val", "num"]), N.get(["c", "steps", "count", "moves", "turns"])
        n0 = r.randint(3, 40)
        seq = [n0]
        while seq[-1] != 1 and len(seq) < 14:
            u = seq[-1]
            seq.append(u // 2 if u % 2 == 0 else 3 * u + 1)
        if seq[-1] != 1:
            return None
        lines = [f"{n} = {n0}", f"{c} = 0", f"while {n} != 1:", f"    if {n} % 2 == 0:", f"        {n} = {n} // 2", "    else:",
                 f"        {n} = 3 * {n} + 1", f"    {c} += 1", f"print({c})"]
        st = [tl(z, f"{n}: {arrow(seq)}.", f"{n} 的变化：{arrow(seq)}。"),
              tl(z, f"That is {len(seq) - 1} updates before {n} = 1, so {c} = {len(seq) - 1}.", f"到 {n} = 1 共更新 {len(seq) - 1} 次，所以 {c} = {len(seq) - 1}。")]
        return S(lines, [len(seq) - 1], st, 1)
    n, c = N.get(["n", "x", "size", "val"]), N.get(CNTN)
    dv = r.choice([2, 2, 3])
    n0 = r.randint(10, 500)
    seq = [n0]
    while seq[-1] >= dv:
        seq.append(seq[-1] // dv)
    show_n = r.random() < 0.4
    lines = [f"{n} = {n0}", f"{c} = 0", f"while {n} >= {dv}:", r.choice([f"    {n} //= {dv}", f"    {n} = {n} // {dv}"]), f"    {c} += 1",
             f"print({c}, {n})" if show_n else f"print({c})"]
    st = [tl(z, f"Integer division by {dv}: {arrow(seq)}.", f"每次整除 {dv}：{arrow(seq)}。"),
          tl(z, f"{len(seq) - 1} divisions happen before {n} < {dv}.", f"在 {n} < {dv} 之前共整除 {len(seq) - 1} 次。")]
    return S(lines, [f"{len(seq) - 1} {seq[-1]}" if show_n else len(seq) - 1], st, 0)


# ---------------------------------------------------------------- comprehensions
_MAPS = [("{v} * {c}", lambda a, c: a * c), ("{v} + {c}", lambda a, c: a + c), ("{v} * {v}", lambda a, c: a * a),
         ("{v} // {c}", lambda a, c: a // c), ("{v} % {c}", lambda a, c: a % c), ("{v} - {c}", lambda a, c: a - c),
         ("-{v}", lambda a, c: -a), ("2 * {v} + 1", lambda a, c: 2 * a + 1)]


def sn_listcomp(r, z, N):
    xs, ys, v = N.get(LISTN), N.get(LISTN2), N.get(LOOPV)
    data = _ints(r, -9 if r.random() < 0.2 else 1, 20, 5, 8)
    use_cond = r.random() < 0.75
    cond, p = _cond(r, v) if use_cond else ("", lambda a: True)
    c = r.randint(2, 5)
    mt, mf = r.choice(_MAPS)
    me = mt.format(v=v, c=c)
    kept = [a for a in data if p(a)]
    if not kept or (use_cond and len(kept) == len(data)):
        return None
    res = [mf(a, c) for a in kept]
    form = r.choice(["list", "list", "lensum", "last", "spread"])
    lines = [f"{xs} = {data!r}", f"{ys} = [{me} for {v} in {xs}" + (f" if {cond}]" if use_cond else "]")]
    st = []
    if use_cond:
        st.append(tl(z, f"Elements passing {cond}: {jn(z, kept)}.", f"通过 {cond} 筛选的元素：{jn(z, kept)}。"))
    st.append(tl(z, f"Applying {me} gives {ys} = {res!r}.", f"再计算 {me}，得到 {ys} = {res!r}。"))
    if form == "list":
        lines.append(f"print({ys})")
        out = [repr(res)]
    elif form == "lensum":
        lines.append(f"print(len({ys}), sum({ys}))")
        out = [f"{len(res)} {sum(res)}"]
        st.append(tl(z, f"It has {len(res)} elements summing to {sum(res)}.", f"共 {len(res)} 个元素，和为 {sum(res)}。"))
    elif form == "last":
        lines.append(f"print({ys}[-1], {ys}[0])")
        out = [f"{res[-1]} {res[0]}"]
        st.append(tl(z, f"Last element {res[-1]}, first element {res[0]}.", f"最后一个元素是 {res[-1]}，第一个是 {res[0]}。"))
    else:
        lines.append(f"print(max({ys}) - min({ys}))")
        out = [max(res) - min(res)]
        mn = f"({min(res)})" if min(res) < 0 else str(min(res))
        st.append(tl(z, f"max - min = {max(res)} - {mn} = {max(res) - min(res)}.", f"最大值减最小值：{max(res)} - {mn} = {max(res) - min(res)}。"))
    return S(lines, out, st, 0 if not use_cond and form == "list" else 1)


def sn_pairs(r, z, N):
    i, j = r.choice([("i", "j"), ("a", "b"), ("r", "c"), ("x", "y"), ("p", "q")])
    if i in N.used or j in N.used:
        return None
    N.used.update((i, j))
    nm = N.get(LISTN2 + ["pairs", "combos", "hits_list"])
    A, B = r.randint(2, 5), r.randint(2, 6)
    k = r.randint(2, 5)
    kind = r.choice(["sum", "lt", "prod"])
    cond = {"sum": f"({i} + {j}) % {k} == 0", "lt": f"{i} < {j}", "prod": f"{i} * {j} > {k + 3}"}[kind]
    f = {"sum": lambda a, b: (a + b) % k == 0, "lt": lambda a, b: a < b, "prod": lambda a, b: a * b > k + 3}[kind]
    res = [(a, b) for a in range(A) for b in range(B) if f(a, b)]
    if not res:
        return None
    lines = [f"{nm} = [({i}, {j}) for {i} in range({A}) for {j} in range({B}) if {cond}]"]
    per = [(a, sum(1 for b in range(B) if f(a, b))) for a in range(A)]
    if len(res) <= 4 and r.random() < 0.6:
        lines.append(f"print({nm})")
        out = [repr(res)]
        st = [tl(z, f"{i} runs over 0..{A - 1} (outer), {j} over 0..{B - 1} (inner); kept pairs in order: {jn(z, res)}.",
                 f"外层 {i} 取 0..{A - 1}，内层 {j} 取 0..{B - 1}；按顺序保留的对：{jn(z, res)}。")]
    else:
        lines.append(f"print(len({nm}))")
        out = [len(res)]
        st = [tl(z, f"Matches per {i}: " + ", ".join(f"{i}={a}: {c}" for a, c in per) + ".",
                 f"按 {i} 统计满足 {cond} 的个数：" + "，".join(f"{i}={a} 时 {c} 个" for a, c in per) + "。"),
              tl(z, f"Total {' + '.join(str(c) for _, c in per)} = {len(res)}.", f"合计 {' + '.join(str(c) for _, c in per)} = {len(res)}。")]
    return S(lines, out, st, 2)


def sn_dictcomp(r, z, N):
    k = r.choice(["len", "zipfilter", "squares", "invert"])
    d = N.get(DICTN)
    if k == "len":
        w = N.get(["words", "names", "tags", "keys", "labels"])
        ws = r.sample(CW, r.randint(3, 5))
        dup = r.random() < 0.3
        if dup:
            ws.insert(r.randint(1, len(ws)), r.choice(ws))
        x = N.get(["w", "s", "word", "key"])
        dd = {q: len(q) for q in ws}
        lines = [f"{w} = {ws!r}", f"{d} = {{{x}: len({x}) for {x} in {w}}}"]
        st = [tl(z, f"{d} maps each word to its length: {dd!r}.", f"{d} 把每个单词映射到它的长度：{dd!r}。")]
        if dup:
            st.insert(0, tl(z, "A repeated key is stored only once.", "重复的键只保留一个。"))
        if r.random() < 0.5:
            lines.append(f"print(len({d}), sum({d}.values()))")
            out = [f"{len(dd)} {sum(dd.values())}"]
            st.append(tl(z, f"{len(dd)} keys; lengths sum to {sum(dd.values())}.", f"共 {len(dd)} 个键，长度之和为 {sum(dd.values())}。"))
        else:
            lines.append(f"print({d})")
            out = [repr(dd)]
        return S(lines, out, st, 1 if dup else 0)
    if k == "zipfilter":
        ka, va = N.get(["keys", "names", "labels", "ids"]), N.get(["vals", "scores", "nums", "counts_l", "marks"])
        ks = r.sample(NAMES_CODE, r.randint(3, 6))
        vs = [r.randint(1, 30) for _ in ks]
        cond, p = _cond(r, "v")
        dd = {q: w for q, w in zip(ks, vs) if p(w)}
        if not dd or len(dd) == len(ks):
            return None
        lines = [f"{ka} = {ks!r}", f"{va} = {vs!r}", f"{d} = {{k: v for k, v in zip({ka}, {va}) if {cond}}}", f"print({d})"]
        st = [tl(z, "Pairs: " + ", ".join(f"{q}={w}" for q, w in zip(ks, vs)) + ".", "配对：" + "，".join(f"{q}={w}" for q, w in zip(ks, vs)) + "。"),
              tl(z, f"Keeping those with {cond}: {dd!r}.", f"保留满足 {cond} 的：{dd!r}。")]
        return S(lines, [repr(dd)], st, 1)
    if k == "squares":
        i = N.get(["i", "n", "k", "x"])
        a = r.randint(0, 4)
        b = a + r.randint(2, 5)
        dd = {q: q * q for q in range(a, b)}
        q = r.choice(list(dd))
        lines = [f"{d} = {{{i}: {i} * {i} for {i} in range({a}, {b})}}"]
        if r.random() < 0.5:
            lines.append(f"print(sum({d}.values()), {d}[{q}])")
            out = [f"{sum(dd.values())} {dd[q]}"]
            st = [tl(z, f"{d} = {dd!r}.", f"{d} = {dd!r}。"),
                  tl(z, f"Values sum to {' + '.join(map(str, dd.values()))} = {sum(dd.values())}; {d}[{q}] = {dd[q]}.",
                     f"值之和 {' + '.join(map(str, dd.values()))} = {sum(dd.values())}；{d}[{q}] = {dd[q]}。")]
        else:
            lines.append(f"print({d})")
            out = [repr(dd)]
            st = [tl(z, f"range({a}, {b}) gives {jn(z, range(a, b))}; each maps to its square.", f"range({a}, {b}) 产生 {jn(z, range(a, b))}，每个映射到自身的平方。")]
        return S(lines, out, st, 0)
    src = N.get(["colors", "owner", "pets", "team", "home"])
    ks = r.sample(NAMES_CODE, r.randint(3, 5))
    vals = r.sample(CW[:40], 3)
    vs = [r.choice(vals) for _ in ks]
    sd = dict(zip(ks, vs))
    inv = {w: q for q, w in sd.items()}
    if len(inv) == len(sd):
        return None
    lines = [f"{src} = {sd!r}", f"{d} = {{v: k for k, v in {src}.items()}}", f"print({d})"]
    st = [tl(z, "Inverting swaps keys and values; a repeated value keeps the LAST key written.", "反转字典时键值互换；重复的值只保留最后写入的键。"),
          tl(z, f"Result: {inv!r}.", f"结果：{inv!r}。")]
    return S(lines, [repr(inv)], st, 2)


# ---------------------------------------------------------------- slicing
def _slice_spec(r, n, neg_ok=True):
    k = r.choice(["ab", "negtail", "head", "step", "rev", "trim", "negneg", "startstep", "revstep"])
    if k == "ab":
        a = r.randint(0, n - 2); b = r.randint(a + 1, n); return (a, b, None)
    if k == "negtail":
        return (-r.randint(1, n - 1), None, None)
    if k == "head":
        return (None, r.randint(1, n - 1), None)
    if k == "step":
        return (None, None, r.randint(2, 3))
    if k == "rev":
        return (None, None, -1)
    if k == "trim":
        return (r.randint(1, 2), -r.randint(1, 2), None)
    if k == "negneg":
        a = r.randint(2, n); b = r.randint(1, a - 1); return (-a, -b, None)
    if k == "startstep":
        return (r.randint(1, 3), None, r.randint(2, 3))
    return (None, None, -r.randint(2, 3))


def _spec_str(sp):
    a, b, c = sp
    s = ("" if a is None else str(a)) + ":" + ("" if b is None else str(b))
    if c is not None:
        s += ":" + str(c)
    return s


def sn_slice(r, z, N):
    use_str = r.random() < 0.4
    if use_str:
        nm = N.get(STRN)
        val = r.choice(CW) + (r.choice(CW) if r.random() < 0.5 else "")
        if len(val) < 5:
            return None
    else:
        nm = N.get(LISTN)
        val = _ints(r, 0, 30, 6, 9)
    n = len(val)
    k = r.choice([1, 2, 2, 3])
    lines = [f"{nm} = {val!r}"]
    st, out = [], []
    seen = set()
    for _ in range(k):
        if r.random() < 0.2 and not use_str:
            ix = r.choice([-1, -2, -3, r.randint(0, n - 1)])
            e = f"{nm}[{ix}]"
            res = val[ix]
            sstep = tl(z, f"{e}: index {ix} → {res}.", f"{e}：下标 {ix} 对应 {res}。")
        else:
            sp = _slice_spec(r, n)
            e = f"{nm}[{_spec_str(sp)}]"
            res = val[slice(*sp)]
            idx = list(range(n))[slice(*sp)]
            if not res:
                return None
            sstep = tl(z, f"{e} takes indices {jn(z, idx)} → {res!r}.", f"{e} 取下标 {jn(z, idx)} → {res!r}。")
        if e in seen:
            continue
        seen.add(e)
        lines.append(f"print({e})")
        out.append(str(res))
        st.append(sstep)
    if use_str:
        st.insert(0, tl(z, f"{nm} has {n} characters, indices 0..{n - 1}.", f"{nm} 共 {n} 个字符，下标 0..{n - 1}。"))
    return S(lines, out, st, 0 if k == 1 else 1)


# ---------------------------------------------------------------- string methods
def _style(r, ws):
    s = r.choice(["title", "upper", "lower", "mixed", "lower"])
    if s == "title":
        return [w.capitalize() for w in ws]
    if s == "upper":
        return [w.upper() for w in ws]
    if s == "lower":
        return ws
    return [w.upper() if r.random() < 0.4 else w.capitalize() if r.random() < 0.5 else w for w in ws]


def sn_str(r, z, N):
    sv, tv = N.get(STRN), N.get(STRN2)
    ws = _style(r, r.sample(CW, r.randint(2, 4)))
    s = " " * r.randint(0, 3) + " ".join(ws) + " " * r.randint(0, 3)
    first = r.choice(["strip().lower()", "strip().lower()", "strip().upper()", "strip()", "lower().strip()"])
    t = {"strip().lower()": s.strip().lower(), "strip().upper()": s.strip().upper(), "strip()": s.strip(),
         "lower().strip()": s.lower().strip()}[first]
    lines = [f"{sv} = {s!r}", f"{tv} = {sv}.{first}"]
    st = [tl(z, f"{tv} = {t!r}.", f"{tv} = {t!r}。")]
    out = []
    letters = sorted(set(c for c in t if c.isalpha()))
    ops = r.sample(["join", "replace", "find", "count", "len", "lastword", "title", "starts", "rev", "upperhead"], r.randint(1, 3))
    for op in ops:
        if op == "join":
            sep = r.choice(["-", "_", "+", ", ", "/", "", "|"])
            res = sep.join(t.split())
            lines.append(f"print({sep!r}.join({tv}.split()))")
            st.append(tl(z, f"split() gives {t.split()!r}; joined with {sep!r}: {res}.", f"split() 得到 {t.split()!r}，用 {sep!r} 连接：{res}。"))
        elif op == "replace":
            old = r.choice(letters)
            new = r.choice(["*", "#", "0", "@", "_", "!", "?"])
            res = t.replace(old, new)
            lines.append(f"print({tv}.replace({old!r}, {new!r}))")
            st.append(tl(z, f"Every {old!r} ({t.count(old)} of them) becomes {new!r}: {res}.", f"把所有 {old!r}（共 {t.count(old)} 个）替换为 {new!r}：{res}。"))
        elif op == "find":
            ch = r.choice(letters) if r.random() < 0.8 else r.choice("qxzjvk")
            if ch.isalpha() and ch.islower() != t.islower() and ch not in t:
                ch = ch.upper() if t.isupper() else ch
            res = t.find(ch)
            lines.append(f"print({tv}.find({ch!r}))")
            st.append(tl(z, f"The first {ch!r} is at index {res}." if res >= 0 else f"{ch!r} does not occur, so find returns -1.",
                         f"第一个 {ch!r} 位于下标 {res}。" if res >= 0 else f"{ch!r} 没有出现，find 返回 -1。"))
        elif op == "count":
            ch = r.choice(letters)
            res = t.count(ch)
            lines.append(f"print({tv}.count({ch!r}))")
            st.append(tl(z, f"{ch!r} appears {res} time{'s' if res != 1 else ''}.", f"{ch!r} 出现了 {res} 次。"))
        elif op == "len":
            res = len(t)
            lines.append(f"print(len({tv}))")
            st.append(tl(z, f"len({tv}) = {res} (spaces count).", f"len({tv}) = {res}（空格也计入）。"))
        elif op == "lastword":
            ix = r.choice([-1, 0, 1]) if len(t.split()) > 1 else -1
            res = t.split()[ix]
            lines.append(f"print({tv}.split()[{ix}])")
            st.append(tl(z, f"Word {ix} of the split list is {res!r}.", f"split 后下标 {ix} 的单词是 {res!r}。"))
        elif op == "title":
            res = t.title()
            lines.append(f"print({tv}.title())")
            st.append(tl(z, f"title() capitalises each word: {res}.", f"title() 把每个单词首字母大写：{res}。"))
        elif op == "starts":
            w = t.split()[0][:r.randint(1, 3)] if r.random() < 0.6 else t.split()[-1][:2]
            res = t.startswith(w)
            lines.append(f"print({tv}.startswith({w!r}))")
            st.append(tl(z, f"{tv} {'starts' if res else 'does not start'} with {w!r} → {res}.", f"{tv} {'以' if res else '不以'} {w!r} 开头 → {res}。"))
        elif op == "rev":
            res = t[::-1]
            lines.append(f"print({tv}[::-1])")
            st.append(tl(z, f"Reversed: {res}.", f"反转后：{res}。"))
        else:
            kk = r.randint(2, 4)
            res = t[:kk].upper() + t[kk:]
            lines.append(f"print({tv}[:{kk}].upper() + {tv}[{kk}:])")
            st.append(tl(z, f"First {kk} characters upper-cased: {res}.", f"前 {kk} 个字符转大写：{res}。"))
        out.append(str(res))
    st[0] = tl(z, f"{sv}.{first} gives {tv} = {t!r}.", f"{sv}.{first} 得到 {tv} = {t!r}。")
    return S(lines, out, st, 0 if len(ops) == 1 else 1)


def sn_fstr(r, z, N):
    k = r.choice(["price", "pad", "pct", "comma", "width"])
    if k == "price":
        a, b, c = N.get(["name", "item", "label", "what"]), N.get(["qty", "n", "count", "units"]), N.get(["price", "cost", "rate", "unit"])
        nm = r.choice(CW)
        q = r.randint(2, 12)
        cents = r.randint(105, 1999)
        lit = f"{cents // 100}.{cents % 100:02d}"
        tot = q * cents
        tots = f"{tot // 100}.{tot % 100:02d}"
        lines = [f"{a} = {nm!r}", f"{b} = {q}", f"{c} = {lit}", f'print(f"{{{a}}}: {{{b}}} x {{{c}:.2f}} = {{{b} * {c}:.2f}}")']
        out = [f"{nm}: {q} x {lit} = {tots}"]
        st = [tl(z, f"{b} * {c} = {q} × {lit} = {tots}; :.2f shows two decimals.", f"{b} * {c} = {q} × {lit} = {tots}；:.2f 保留两位小数。")]
        return S(lines, out, st, 0)
    if k == "pad":
        i = N.get(["i", "idx", "n", "num"])
        vals = r.sample(range(1, 999), r.randint(2, 3))
        w = r.choice([3, 4, 5])
        pre = r.choice(["ID-", "#", "item", "No.", "x"])
        lines = [f"for {i} in {vals!r}:", f'    print(f"{pre}{{{i}:0{w}d}}")']
        out = [f"{pre}{v:0{w}d}" for v in vals]
        st = [tl(z, f":0{w}d pads each number with zeros to width {w}: " + ", ".join(out) + ".", f":0{w}d 把每个数用 0 补足到 {w} 位：" + "，".join(out) + "。")]
        return S(lines, out, st, 1, loop_print=True)
    if k == "pct":
        a, b = N.pair()
        whole = r.choice([4, 5, 8, 10, 16, 20, 25, 40, 50, 80, 200])
        part = r.randint(1, whole - 1)
        lines = [f"{a}, {b} = {part}, {whole}", f'print(f"share: {{{a} / {b}:.1%}}")']
        pc = Fraction(part * 100, whole)
        out = [f"share: {part / whole:.1%}"]
        if fnum(pc) is None or (pc * 10).denominator != 1:
            return None
        st = [tl(z, f"{part} / {whole} = {float(Fraction(part, whole))}; .1% multiplies by 100 and keeps one decimal: {part / whole:.1%}.",
                 f"{part} / {whole} = {float(Fraction(part, whole))}；.1% 乘以 100 并保留一位小数：{part / whole:.1%}。")]
        return S(lines, out, st, 1)
    if k == "comma":
        a = N.get(["big", "pop", "total", "amount", "views"])
        v = r.randint(1000, 99999999)
        lines = [f"{a} = {v}", f'print(f"{{{a}:,}}")']
        st = [tl(z, ":, inserts a comma every three digits from the right.", ":, 从右往左每三位插入一个逗号。")]
        return S(lines, [f"{v:,}"], st, 0)
    a = N.get(["w", "word", "tag", "name"])
    v = r.choice(CW)
    al = r.choice(["<", ">", "^"])
    wd = len(v) + r.randint(2, 5)
    res = f"[{v:{al}{wd}}]"
    lpad = len(res) - len(res.lstrip("[ ")) - 1
    rpad = wd - len(v) - lpad
    lines = [f"{a} = {v!r}", f'print(f"[{{{a}:{al}{wd}}}]")']
    st = [tl(z, f"{v!r} has {len(v)} characters; width {wd} adds {wd - len(v)} spaces: {lpad} on the left, {rpad} on the right.",
             f"{v!r} 有 {len(v)} 个字符，宽度 {wd} 需补 {wd - len(v)} 个空格：左边 {lpad} 个，右边 {rpad} 个。")]
    return S(lines, [res], st, 1)


# ---------------------------------------------------------------- sorting / min / max
def sn_sort(r, z, N):
    k = r.choice(["len", "num", "pairs", "last", "abs", "tuple"])
    if k in ("len", "last", "tuple"):
        w = N.get(["words", "names", "tags", "items", "fruits"])
        ws = r.sample(CW, r.randint(4, 6))
        rev = r.random() < 0.4
        if k == "len":
            kf, kd, ks = len, tl(z, "length", "长度"), "len"
        elif k == "last":
            kf, kd, ks = (lambda q: q[-1]), tl(z, "last letter", "最后一个字母"), "lambda s: s[-1]"
        else:
            kf, kd, ks = (lambda q: (len(q), q)), tl(z, "(length, word)", "（长度, 单词）"), "lambda s: (len(s), s)"
        keys = [kf(q) for q in ws]
        ties = len(set(keys)) < len(keys)
        res = sorted(ws, key=kf, reverse=rev)
        inplace = r.random() < 0.5
        call = f"{w}.sort(key={ks}{', reverse=True' if rev else ''})" if inplace else None
        lines = [f"{w} = {ws!r}"]
        if inplace:
            lines += [call, f"print({w})"]
        else:
            lines.append(f"print(sorted({w}, key={ks}{', reverse=True' if rev else ''}))")
        kshow = ", ".join(f"{q} {kf(q)!r}" if k != "tuple" else q for q in ws)
        st = []
        if k != "tuple":
            st.append(tl(z, f"Keys ({kd}): {kshow}.", f"排序键（{kd}）：{kshow}。"))
        st.append(tl(z, f"Sorted {'descending' if rev else 'ascending'} by {kd}" + (" (ties keep their original order)" if ties else "") + f": {res!r}.",
                     f"按{kd}{'降序' if rev else '升序'}排列" + ("（键相同的保持原顺序）" if ties else "") + f"：{res!r}。"))
        return S(lines, [repr(res)], st, 2 if ties else 1)
    if k in ("num", "abs"):
        xs = N.get(LISTN)
        data = _ints(r, -12 if k == "abs" else 0, 40, 5, 8)
        if k == "abs" and not any(a < 0 for a in data):
            data[r.randrange(len(data))] = -r.randint(1, 12)
        rev = r.random() < 0.5
        kk = r.randint(2, 3)
        if k == "num":
            res = sorted(data, reverse=rev)[:kk]
            lines = [f"{xs} = {data!r}", f"print(sorted({xs}{', reverse=True' if rev else ''})[:{kk}])"]
            st = [tl(z, f"Sorted {'descending' if rev else 'ascending'}: {sorted(data, reverse=rev)!r}.", f"{'降序' if rev else '升序'}排序：{sorted(data, reverse=rev)!r}。"),
                  tl(z, f"The first {kk}: {res!r}.", f"取前 {kk} 个：{res!r}。")]
            return S(lines, [repr(res)], st, 0)
        res = sorted(data, key=abs, reverse=rev)
        ties = len(set(map(abs, data))) < len(data)
        lines = [f"{xs} = {data!r}", f"print(sorted({xs}, key=abs{', reverse=True' if rev else ''}))"]
        st = [tl(z, f"Absolute values: {jn(z, map(abs, data))}.", f"绝对值依次为：{jn(z, map(abs, data))}。"),
              tl(z, f"Ordered by absolute value{' (largest first)' if rev else ''}" + (", ties in original order" if ties else "") + f": {res!r}.",
                 f"按绝对值{'从大到小' if rev else '从小到大'}排列" + ("，相同的保持原顺序" if ties else "") + f"：{res!r}。")]
        return S(lines, [repr(res)], st, 2)
    pv = N.get(["pairs", "records", "rows", "entries", "people"])
    nms = r.sample(NAMES_CODE, r.randint(3, 5))
    vs = r.sample(range(1, 60), len(nms))
    pr = list(zip(nms, vs))
    rev = r.random() < 0.5
    res = [q for q, _ in sorted(pr, key=lambda t: t[1], reverse=rev)]
    lines = [f"{pv} = {pr!r}", f"{pv}.sort(key=lambda p: p[1]{', reverse=True' if rev else ''})", f"print([p[0] for p in {pv}])"]
    st = [tl(z, f"Sorting by the number {'from high to low' if rev else 'from low to high'}: " + ", ".join(f"{q} {w}" for q, w in sorted(pr, key=lambda t: t[1], reverse=rev)) + ".",
             f"按数字{'从大到小' if rev else '从小到大'}排序：" + "，".join(f"{q} {w}" for q, w in sorted(pr, key=lambda t: t[1], reverse=rev)) + "。")]
    return S(lines, [repr(res)], st, 1)


def sn_minmax(r, z, N):
    k = r.choice(["len", "close", "dictget", "pair"])
    if k == "len":
        w = N.get(["words", "names", "tags", "items"])
        ws = r.sample(CW, r.randint(3, 6))
        lens = [len(q) for q in ws]
        fn = r.choice(["max", "min"])
        tgt = max(lens) if fn == "max" else min(lens)
        if lens.count(tgt) > 1:
            return None
        res = ws[lens.index(tgt)]
        lines = [f"{w} = {ws!r}", f"print({fn}({w}, key=len))"]
        st = [tl(z, "Lengths: " + ", ".join(f"{q} {len(q)}" for q in ws) + ".", "长度：" + "，".join(f"{q} {len(q)}" for q in ws) + "。"),
              tl(z, f"The {'longest' if fn == 'max' else 'shortest'} is {res}.", f"{'最长' if fn == 'max' else '最短'}的是 {res}。")]
        return S(lines, [res], st, 0)
    if k == "close":
        xs, t = N.get(LISTN), N.get(["target", "goal", "ref", "aim"])
        data = r.sample(range(0, 60), r.randint(4, 7))
        tg = r.randint(5, 55)
        ds = [abs(a - tg) for a in data]
        if ds.count(min(ds)) > 1:
            return None
        res = data[ds.index(min(ds))]
        lines = [f"{xs} = {data!r}", f"{t} = {tg}", f"print(min({xs}, key=lambda v: abs(v - {t})))"]
        st = [tl(z, f"Distances to {tg}: " + ", ".join(f"{a}→{q}" for a, q in zip(data, ds)) + ".", f"与 {tg} 的距离：" + "，".join(f"{a}→{q}" for a, q in zip(data, ds)) + "。"),
              tl(z, f"Smallest distance {min(ds)} belongs to {res}.", f"距离最小为 {min(ds)}，对应 {res}。")]
        return S(lines, [res], st, 1)
    if k == "dictget":
        d = N.get(DICTN)
        ks = r.sample(NAMES_CODE, r.randint(3, 5))
        vs = [r.randint(1, 50) for _ in ks]
        fn = r.choice(["max", "min"])
        tgt = max(vs) if fn == "max" else min(vs)
        if vs.count(tgt) > 1:
            return None
        dd = dict(zip(ks, vs))
        res = ks[vs.index(tgt)]
        lines = [f"{d} = {dd!r}", f"print({fn}({d}, key={d}.get))"]
        st = [tl(z, f"{fn} compares the keys by their values; the {'largest' if fn == 'max' else 'smallest'} value is {tgt}, under key {res!r}.",
                 f"{fn} 按值比较各个键；{'最大' if fn == 'max' else '最小'}值是 {tgt}，对应键 {res!r}。")]
        return S(lines, [res], st, 1)
    pv = N.get(["pairs", "records", "rows", "entries"])
    pr = [(q, r.randint(1, 40)) for q in r.sample(NAMES_CODE, r.randint(3, 5))]
    fn = r.choice(["max", "min"])
    vs = [p[1] for p in pr]
    tgt = max(vs) if fn == "max" else min(vs)
    if vs.count(tgt) > 1:
        return None
    best = pr[vs.index(tgt)]
    lines = [f"{pv} = {pr!r}", f"best = {fn}({pv}, key=lambda p: p[1])", "print(best[0], best[1])"]
    if "best" in N.used:
        return None
    N.used.add("best")
    st = [tl(z, f"Comparing second elements, the {'largest' if fn == 'max' else 'smallest'} is {tgt} in {best!r}.",
             f"比较第二个元素，{'最大' if fn == 'max' else '最小'}的是 {tgt}，即 {best!r}。")]
    return S(lines, [f"{best[0]} {best[1]}"], st, 1)


# ---------------------------------------------------------------- counting with dicts
def sn_count(r, z, N):
    d = N.get(DICTN)
    if r.random() < 0.35:
        src = N.get(STRN)
        word = r.choice(["banana", "mississippi", "letter", "balloon", "committee", "assessment", "coffee", "bookkeeper",
                         "parallel", "success", "address", "pepper", "kangaroo", "tomorrow", "referee", "possess", "cocoa",
                         "abracadabra", "engineer", "llama", "gaggle", "noodle", "teepee", "tattoo", "bubble", "giggle"])
        items = list(word)
        lines = [f"{src} = {word!r}", f"{d} = {{}}", f"for ch in {src}:", f"    {d}[ch] = {d}.get(ch, 0) + 1"]
    else:
        src = N.get(["items", "votes", "colors", "picks", "orders", "tags", "words"])
        pool = r.sample(CW, r.randint(2, 4))
        items = [r.choice(pool) for _ in range(r.randint(5, 9))]
        if len(set(items)) < 2:
            return None
        v = N.get(["w", "x", "it", "c", "key"])
        lines = [f"{src} = {items!r}", f"{d} = {{}}", f"for {v} in {src}:", f"    {d}[{v}] = {d}.get({v}, 0) + 1"]
    cnt = {}
    for q in items:
        cnt[q] = cnt.get(q, 0) + 1
    st = [tl(z, "Counts in first-seen order: " + ", ".join(f"{q!r} {c}" for q, c in cnt.items()) + ".",
             "按首次出现顺序计数：" + "，".join(f"{q!r} {c}" for q, c in cnt.items()) + "。")]
    form = r.choice(["dict", "best", "lenkey", "dict"])
    if form == "dict" and len(cnt) <= 6:
        lines.append(f"print({d})")
        out = [repr(cnt)]
        lvl = 0
    elif form == "best":
        mx = max(cnt.values())
        if list(cnt.values()).count(mx) > 1:
            return None
        best = max(cnt, key=cnt.get)
        lines.append(f"print(max({d}, key={d}.get))")
        out = [best]
        st.append(tl(z, f"The highest count is {mx}, for {best!r}.", f"出现次数最多的是 {best!r}，共 {mx} 次。"))
        lvl = 1
    else:
        q = r.choice(list(cnt))
        lines.append(f"print(len({d}), {d}[{q!r}])")
        out = [f"{len(cnt)} {cnt[q]}"]
        st.append(tl(z, f"{len(cnt)} distinct keys; {d}[{q!r}] = {cnt[q]}.", f"共有 {len(cnt)} 个不同的键；{d}[{q!r}] = {cnt[q]}。"))
        lvl = 1
    return S(lines, out, st, lvl)


# ---------------------------------------------------------------- closures / nested functions
def sn_closure(r, z, N):
    k = r.choice(["mult", "counter", "inner"])
    if k == "mult":
        mk_, inner = N.get(["make_mult", "make_adder", "factory", "maker", "build_fn", "make_op"]), N.get(["inner", "op", "apply", "fn_in"])
        a = r.randint(2, 6)
        c = r.randint(0, 9)
        fv = N.get(["f", "g", "h", "op1", "times"])
        args = r.sample(range(1, 15), 2)
        body = f"x * k + {c}" if c else "x * k"
        res = [q * a + c for q in args]
        lines = [f"def {mk_}(k):", f"    def {inner}(x):", f"        return {body}", f"    return {inner}", f"{fv} = {mk_}({a})",
                 f"print({fv}({args[0]}), {fv}({args[1]}))"]
        st = [tl(z, f"{mk_}({a}) returns {inner} with k = {a} captured.", f"{mk_}({a}) 返回捕获了 k = {a} 的 {inner}。"),
              tl(z, f"{fv}({args[0]}) = {args[0]} * {a}{f' + {c}' if c else ''} = {res[0]}; {fv}({args[1]}) = {res[1]}.",
                 f"{fv}({args[0]}) = {args[0]} * {a}{f' + {c}' if c else ''} = {res[0]}；{fv}({args[1]}) = {res[1]}。")]
        return S(lines, [f"{res[0]} {res[1]}"], st, 1)
    if k == "counter":
        mk_, tk, tv = N.get(["make_counter", "counter", "make_tally", "start_clock"]), N.get(["tick", "bump", "add", "step_up"]), N.get(["t", "c", "ctr", "clk"])
        s0 = r.randint(0, 10)
        calls = [r.randint(1, 6) for _ in range(r.randint(3, 4))]
        vals = [s0]
        for q in calls:
            vals.append(vals[-1] + q)
        lines = [f"def {mk_}(start):", "    count = start", f"    def {tk}(step):", "        nonlocal count", "        count += step",
                 "        return count", f"    return {tk}", f"{tv} = {mk_}({s0})"]
        for q in calls[:-2]:
            lines.append(f"{tv}({q})")
        lines.append(f"print({tv}({calls[-2]}), {tv}({calls[-1]}))")
        st = [tl(z, f"count starts at {s0} and is shared between calls: {arrow(vals)}.", f"count 从 {s0} 开始，在多次调用间共享：{arrow(vals)}。"),
              tl(z, f"The last two calls return {vals[-2]} and {vals[-1]}.", f"最后两次调用分别返回 {vals[-2]} 和 {vals[-1]}。")]
        return S(lines, [f"{vals[-2]} {vals[-1]}"], st, 2)
    outer = N.get(FUNCN)
    xs = _ints(r, 1, 12, 3, 6)
    kind = r.choice(["sq", "tw", "inc"])
    hp = N.get({"sq": ["sq", "square", "sqr"], "tw": ["tw", "double", "twice"], "inc": ["inc", "bump", "plus_one"]}[kind])
    hb = {"sq": "v * v", "tw": "2 * v", "inc": "v + 1"}[kind]
    hf = {"sq": lambda a: a * a, "tw": lambda a: 2 * a, "inc": lambda a: a + 1}[kind]
    cond, p = _cond(r, "v")
    sel = [a for a in xs if p(a)]
    if not sel:
        return None
    vals = [hf(a) for a in sel]
    lines = [f"def {outer}(vs):", f"    def {hp}(v):", f"        return {hb}", f"    return sum({hp}(v) for v in vs if {cond})", f"print({outer}({xs!r}))"]
    st = [tl(z, f"Elements with {cond}: {jn(z, sel)}.", f"满足 {cond} 的元素：{jn(z, sel)}。"),
          tl(z, f"{hp} maps them to {jn(z, vals)}; sum = {sum(vals)}.", f"{hp} 把它们变成 {jn(z, vals)}，求和得 {sum(vals)}。")]
    return S(lines, [sum(vals)], st, 1)


# ---------------------------------------------------------------- function templates (also used for return-value questions)
def F(lines, call, ret, steps, lvl=1):
    return dict(lines=lines, call=call, ret=ret, steps=steps, lvl=lvl)


_RENAME = {"n": ["n", "k", "m", "num", "x", "v"], "s": ["s", "word", "text", "w", "src"], "lst": ["lst", "xs", "items", "nums", "values", "seq", "arr", "data"],
           "xs": ["xs", "lst", "items", "nums", "values", "seq", "arr", "data"], "b": ["b", "base", "x", "a"], "e": ["e", "exp", "k", "p"],
           "t": ["t", "limit", "bound", "cut"], "x": ["x", "item", "val"], "bucket": ["bucket", "acc", "store", "bag", "seen"]}


def _rename(r, t):
    """randomly rename the function parameters of a template (word-boundary replace, avoiding any existing identifier)"""
    code = "\n".join(t["lines"])
    first = t["lines"][0]
    m = re.match(r"def \w+\((.*)\):", first)
    if not m:
        return t
    params = [p.split("=")[0].strip() for p in m.group(1).split(",")]
    words = set(re.findall(r"[A-Za-z_]\w*", code))
    new_lines = list(t["lines"])
    for p in params:
        cands = [c for c in _RENAME.get(p, [p]) if c == p or c not in words]
        c = r.choice(cands)
        if c != p:
            new_lines = [re.sub(r"\b%s\b" % p, c, ln) for ln in new_lines]
            words.add(c)
    t = dict(t)
    t["lines"] = new_lines
    return t


def fn_fact(r, z, f):
    n = r.randint(3, 9)
    base = r.choice(["if n <= 1:", "if n == 0:", "if n < 2:"])
    ret = math.factorial(n)
    lines = [f"def {f}(n):", f"    {base}", "        return 1", f"    return n * {f}(n - 1)"]
    st = [tl(z, f"{f}({n}) = {' × '.join(map(str, range(n, 0, -1)))} = {ret}.", f"{f}({n}) = {' × '.join(map(str, range(n, 0, -1)))} = {ret}。")]
    return F(lines, f"{f}({n})", ret, st, 0)


def fn_fib(r, z, f):
    n = r.randint(4, 13)
    a0, b0 = r.choice([(0, 1), (1, 1), (2, 1), (1, 2), (0, 2), (1, 3), (3, 1), (2, 2)])
    seq = [a0, b0]
    while len(seq) <= n:
        seq.append(seq[-1] + seq[-2])
    lines = [f"def {f}(n):", "    if n == 0:", f"        return {a0}", "    if n == 1:", f"        return {b0}", f"    return {f}(n - 1) + {f}(n - 2)"]
    st = [tl(z, f"Values {f}(0), {f}(1), ...: {jn(z, seq[:n + 1])}.", f"{f}(0)、{f}(1)、… 依次为 {jn(z, seq[:n + 1])}。"),
          tl(z, f"So {f}({n}) = {seq[n - 1]} + {seq[n - 2]} = {seq[n]}.", f"所以 {f}({n}) = {seq[n - 1]} + {seq[n - 2]} = {seq[n]}。")]
    return F(lines, f"{f}({n})", seq[n], st, 1)


def fn_power(r, z, f):
    b, e = r.randint(2, 9), r.randint(2, 5)
    c = r.choice([0, 0, 1, 2, 3, 5])
    if c:
        lines = [f"def {f}(b, e):", "    if e == 0:", f"        return {c}", f"    return b * {f}(b, e - 1)"]
        ret = c * b ** e
        st = [tl(z, f"Each level multiplies by {b}; the base case returns {c}.", f"每层乘以 {b}，递归出口返回 {c}。"),
              tl(z, f"{f}({b}, {e}) = {c} × {b}^{e} = {c} × {b ** e} = {ret}.", f"{f}({b}, {e}) = {c} × {b}^{e} = {c} × {b ** e} = {ret}。")]
    else:
        lines = [f"def {f}(b, e):", "    if e == 0:", "        return 1", f"    return b * {f}(b, e - 1)"]
        ret = b ** e
        st = [tl(z, f"{f}({b}, {e}) multiplies {b} by itself {e} times: {ret}.", f"{f}({b}, {e}) 把 {b} 连乘 {e} 次：{ret}。")]
    return F(lines, f"{f}({b}, {e})", ret, st, 0)


def fn_sumdig(r, z, f):
    n = r.randint(100, 999999)
    digs = list(map(int, str(n)))
    lines = [f"def {f}(n):", "    if n < 10:", "        return n", f"    return n % 10 + {f}(n // 10)"]
    st = [tl(z, f"It adds the digits of {n}: {' + '.join(map(str, digs[::-1]))} = {sum(digs)}.", f"它把 {n} 的各位数字相加：{' + '.join(map(str, digs[::-1]))} = {sum(digs)}。")]
    return F(lines, f"{f}({n})", sum(digs), st, 0)


def fn_rsum(r, z, f):
    xs = _ints(r, 1, 15, 3, 6)
    k = r.choice(["sum", "alt", "max"])
    if k == "sum":
        lines = [f"def {f}(lst):", "    if not lst:", "        return 0", f"    return lst[0] + {f}(lst[1:])"]
        ret = sum(xs)
        st = [tl(z, f"It adds the elements one by one: {' + '.join(map(str, xs))} = {ret}.", f"逐个相加：{' + '.join(map(str, xs))} = {ret}。")]
    elif k == "alt":
        lines = [f"def {f}(lst):", "    if not lst:", "        return 0", f"    return lst[0] - {f}(lst[1:])"]
        ret = sum(a if i % 2 == 0 else -a for i, a in enumerate(xs))
        e = " ".join([str(xs[0])] + [("- " if i % 2 else "+ ") + str(a) for i, a in enumerate(xs) if i > 0])
        st = [tl(z, "Unrolling gives alternating signs: " + e + f" = {ret}.", "展开后符号交替：" + e + f" = {ret}。")]
    else:
        lines = [f"def {f}(lst):", "    if len(lst) == 1:", "        return lst[0]", f"    rest = {f}(lst[1:])", "    return lst[0] if lst[0] > rest else rest"]
        ret = max(xs)
        st = [tl(z, f"It returns the largest element of {xs!r}, which is {ret}.", f"它返回 {xs!r} 中最大的元素，即 {ret}。")]
    return F(lines, f"{f}({xs!r})", ret, st, 1)


def fn_rev(r, z, f):
    s = r.choice(CW) + (r.choice(CW) if r.random() < 0.5 else "")
    lines = [f"def {f}(s):", '    if s == "":', '        return ""', f"    return {f}(s[1:]) + s[0]"]
    st = [tl(z, "Each call moves the first character to the end of the reversed rest, which reverses the string.", "每次把首字符接到其余部分反转结果的末尾，整体效果是反转字符串。"),
          tl(z, f"{s!r} reversed is {s[::-1]!r}.", f"{s!r} 反转后是 {s[::-1]!r}。")]
    return F(lines, f"{f}({s!r})", s[::-1], st, 1)


def fn_tobin(r, z, f):
    n = r.randint(5, 250)
    b = bin(n)[2:]
    lines = [f"def {f}(n):", "    if n < 2:", "        return str(n)", f"    return {f}(n // 2) + str(n % 2)"]
    rems = []
    m = n
    while m >= 2:
        rems.append(m % 2)
        m //= 2
    st = [tl(z, f"Remainders mod 2 from the bottom up: {jn(z, rems)}, then leading {m}.", f"自下而上的模 2 余数：{jn(z, rems)}，最高位为 {m}。"),
          tl(z, f"Reading from the top: {b} (binary of {n}).", f"从高位读起：{b}（{n} 的二进制）。")]
    return F(lines, f"{f}({n})", b, st, 1)


def fn_rle(r, z, f):
    letters = r.sample("abcdxyz", 3)
    s = "".join(r.choice(letters) * r.randint(1, 4) for _ in range(r.randint(3, 5)))
    runs = []
    for ch in s:
        if runs and runs[-1][0] == ch:
            runs[-1][1] += 1
        else:
            runs.append([ch, 1])
    ret = "".join(f"{c}{n}" for c, n in runs)
    lines = [f"def {f}(s):", '    out = ""', "    i = 0", "    while i < len(s):", "        j = i", "        while j < len(s) and s[j] == s[i]:",
             "            j += 1", "        out += s[i] + str(j - i)", "        i = j", "    return out"]
    st = [tl(z, "Runs of equal letters: " + ", ".join(f"{c}×{n}" for c, n in runs) + ".", "相同字母的连续段：" + "，".join(f"{c}×{n}" for c, n in runs) + "。"),
          tl(z, f"Each run becomes letter + length: {ret}.", f"每段写成“字母+长度”：{ret}。")]
    return F(lines, f"{f}({s!r})", ret, st, 2)


def fn_vowels(r, z, f):
    ws = r.sample(CW, r.randint(1, 3))
    s = " ".join(ws)
    vs = [c for c in s if c in "aeiou"]
    lines = [f"def {f}(s):", "    n = 0", "    for ch in s:", '        if ch in "aeiou":', "            n += 1", "    return n"]
    st = [tl(z, f"Vowels in {s!r}: {' '.join(vs) if vs else 'none'}.", f"{s!r} 中的元音：{' '.join(vs) if vs else '无'}。"),
          tl(z, f"That is {len(vs)} vowels.", f"共 {len(vs)} 个元音。")]
    return F(lines, f"{f}({s!r})", len(vs), st, 0)


def fn_second(r, z, f):
    xs = r.sample(range(1, 50), r.randint(4, 6))
    lines = [f"def {f}(xs):", "    best = second = None", "    for x in xs:", "        if best is None or x > best:", "            best, second = x, best",
             "        elif second is None or x > second:", "            second = x", "    return second"]
    srt = sorted(xs, reverse=True)
    st = [tl(z, f"It tracks the two largest values seen; for {xs!r} they end as best = {srt[0]}, second = {srt[1]}.",
             f"它记录目前最大的两个值；对 {xs!r}，最终 best = {srt[0]}，second = {srt[1]}。")]
    return F(lines, f"{f}({xs!r})", srt[1], st, 2)


def fn_runmax(r, z, f):
    xs = _ints(r, 1, 20, 4, 6)
    out = []
    m = None
    for a in xs:
        m = a if m is None or a > m else m
        out.append(m)
    lines = [f"def {f}(xs):", "    out = []", "    for x in xs:", "        out.append(x if not out or x > out[-1] else out[-1])", "    return out"]
    st = [tl(z, f"Running maximum over {xs!r}: {out!r}.", f"对 {xs!r} 求前缀最大值：{out!r}。")]
    return F(lines, f"{f}({xs!r})", out, st, 1)


def fn_sorted(r, z, f):
    xs = sorted(r.sample(range(1, 40), r.randint(3, 6)))
    if r.random() < 0.55:
        i = r.randint(0, len(xs) - 2)
        xs[i], xs[i + 1] = xs[i + 1], xs[i]
    lines = [f"def {f}(xs):", "    for i in range(len(xs) - 1):", "        if xs[i] > xs[i + 1]:", "            return False", "    return True"]
    bad = [i for i in range(len(xs) - 1) if xs[i] > xs[i + 1]]
    ret = not bad
    st = [tl(z, f"First decreasing step: {xs[bad[0]]} > {xs[bad[0] + 1]} at index {bad[0]}, so it returns False." if bad else "Every element is <= the next one, so the loop finishes and it returns True.",
             f"在下标 {bad[0]} 处 {xs[bad[0]]} > {xs[bad[0] + 1]}，返回 False。" if bad else "每个元素都不大于后一个，循环走完，返回 True。")]
    return F(lines, f"{f}({xs!r})", ret, st, 0)


def fn_first(r, z, f):
    xs = _ints(r, 1, 30, 4, 7)
    t = r.randint(10, 25)
    m = r.randint(2, 4)
    hit = [a for a in xs if a > t and a % m == 0]
    lines = [f"def {f}(xs, t):", "    for x in xs:", f"        if x > t and x % {m} == 0:", "            return x", "    return None"]
    ret = hit[0] if hit else None
    st = [tl(z, f"Looking for the first value > {t} divisible by {m}: " + (f"{ret}." if hit else "none qualifies, so the loop ends and None is returned."),
             f"寻找第一个大于 {t} 且能被 {m} 整除的数：" + (f"{ret}。" if hit else "没有符合的，循环结束后返回 None。"))]
    return F(lines, f"{f}({xs!r}, {t})", ret, st, 1)


def fn_series(r, z, f):
    c0, a = r.randint(0, 9), r.randint(1, 4)
    n = r.randint(3, 8)
    seq = [c0]
    for i in range(1, n + 1):
        seq.append(seq[-1] + a * i)
    lines = [f"def {f}(n):", "    if n == 0:", f"        return {c0}", f"    return {f}(n - 1) + {a} * n" if a > 1 else f"    return {f}(n - 1) + n"]
    st = [tl(z, f"{f}(0) = {c0}, and each step adds {a} × n: {arrow(seq)}.", f"{f}(0) = {c0}，每一步加上 {a} × n：{arrow(seq)}。")]
    return F(lines, f"{f}({n})", seq[-1], st, 1)


def fn_default(r, z, f):
    a, b = r.sample(range(1, 100), 2)
    lines = [f"def {f}(x, bucket=[]):", "    bucket.append(x)", "    return bucket", f"{f}({a})"]
    st = [tl(z, "The default list is created once, when the function is defined, and shared by every call.", "默认参数列表只在定义函数时创建一次，所有调用共用它。"),
          tl(z, f"After {f}({a}) it holds [{a}]; {f}({b}) appends {b}, giving [{a}, {b}].", f"{f}({a}) 之后它是 [{a}]；{f}({b}) 再追加 {b}，得到 [{a}, {b}]。")]
    return F(lines, f"{f}({b})", [a, b], st, 2)


FN_TEMPLATES = [(fn_fact, 1), (fn_fib, 1), (fn_power, 1), (fn_sumdig, 1), (fn_rsum, 1.5), (fn_rev, 0.7), (fn_tobin, 1), (fn_rle, 1),
                (fn_vowels, 1), (fn_second, 1), (fn_runmax, 1), (fn_sorted, 0.8), (fn_first, 1), (fn_series, 1), (fn_default, 0.6)]


def _wpick(r, pairs):
    tot = sum(w for _, w in pairs)
    x = r.random() * tot
    for v, w in pairs:
        x -= w
        if x <= 0:
            return v
    return pairs[-1][0]


def sn_func(r, z, N):
    fname = N.get(FUNCN)
    t = _rename(r, _wpick(r, FN_TEMPLATES)(r, z, fname))
    if t["call"] is None:
        return None
    lines = t["lines"] + [f"print({t['call']})"]
    return S(lines, [str(t["ret"])], t["steps"], t["lvl"])


# ---------------------------------------------------------------- integer division / modulo
def sn_divmod(r, z, N):
    a, b = N.pair()
    p = r.randint(7, 60) * r.choice([1, -1, 1])
    q = r.randint(2, 9) * r.choice([1, 1, -1]) if r.random() < 0.3 else r.randint(2, 9)
    if p % q == 0:
        return None
    k = r.choice(["dm", "dm", "trunc", "tuple"])
    fq, md = p // q, p % q
    lines = [f"{a} = {p}", f"{b} = {q}"]
    st = [tl(z, f"{p} / {q} = {p / q:.4g}; // floors it to {fq}.", f"{p} / {q} = {p / q:.4g}，// 向下取整得 {fq}。"),
          tl(z, f"{p} % {q} = {p} - ({q}) × ({fq}) = {md}.", f"{p} % {q} = {p} - ({q}) × ({fq}) = {md}。")]
    if k == "dm":
        lines.append(f"print({a} // {b}, {a} % {b})")
        out = [f"{fq} {md}"]
    elif k == "tuple":
        lines.append(f"print(divmod({a}, {b}))")
        out = [f"({fq}, {md})"]
        st.append(tl(z, "divmod returns both as a tuple.", "divmod 以元组形式同时返回两者。"))
    else:
        tr = int(p / q)
        lines.append(f"print({a} // {b}, int({a} / {b}))")
        out = [f"{fq} {tr}"]
        st = [st[0], tl(z, f"int() truncates toward zero instead: int({p / q:.4g}) = {tr}.", f"int() 则向零截断：int({p / q:.4g}) = {tr}。")]
    neg = p < 0 or q < 0
    return S(lines, out, st, 2 if neg else 0)


# ---------------------------------------------------------------- enumerate / zip
def sn_enumzip(r, z, N):
    k = r.choice(["print", "collect", "ziplen"])
    a, b = N.get(["names", "keys", "players", "labels"]), N.get(["pts", "scores", "vals", "marks"])
    nms = r.sample(NAMES_CODE, r.randint(3, 5))
    if k == "ziplen":
        vs = _ints(r, 1, 30, len(nms) + 1, len(nms) + 3)
        lines = [f"{a} = {nms!r}", f"{b} = {vs!r}", f"pairs = list(zip({a}, {b}))", "print(len(pairs), pairs[-1])"]
        if "pairs" in N.used:
            return None
        N.used.add("pairs")
        st = [tl(z, f"zip stops at the shorter input: {len(nms)} names vs {len(vs)} values → {len(nms)} pairs.", f"zip 以较短的序列为准：{len(nms)} 个名字、{len(vs)} 个值 → {len(nms)} 对。"),
              tl(z, f"The last pair is {(nms[-1], vs[len(nms) - 1])!r}.", f"最后一对是 {(nms[-1], vs[len(nms) - 1])!r}。")]
        return S(lines, [f"{len(nms)} {(nms[-1], vs[len(nms) - 1])!r}"], st, 1)
    vs = [r.randint(1, 30) for _ in nms]
    t = r.randint(8, 22)
    st0 = r.choice([0, 1, 1])
    hits = [(i, n, v) for i, (n, v) in enumerate(zip(nms, vs), st0) if v > t]
    if not hits or len(hits) == len(nms):
        return None
    en = f"enumerate(zip({a}, {b}), {st0})" if st0 else f"enumerate(zip({a}, {b}))"
    if k == "print":
        lines = [f"{a} = {nms!r}", f"{b} = {vs!r}", f"for i, (nm, v) in {en}:", f"    if v > {t}:", "        print(i, nm)"]
        out = [f"{i} {n}" for i, n, _ in hits]
        st = [tl(z, f"Counting starts at {st0}; values above {t}: " + ", ".join(f"{n} {v} (i = {i})" for i, n, v in hits) + ".",
                 f"编号从 {st0} 开始；大于 {t} 的有：" + "，".join(f"{n} {v}（i = {i}）" for i, n, v in hits) + "。")]
        return S(lines, out, st, 1, loop_print=True)
    lines = [f"{a} = {nms!r}", f"{b} = {vs!r}", "hits = []", f"for i, (nm, v) in {en}:", f"    if v > {t}:", "        hits.append(i)", "print(hits)"]
    if "hits" in N.used:
        return None
    N.used.add("hits")
    res = [i for i, _, _ in hits]
    st = [tl(z, f"Indices (starting at {st0}) whose value exceeds {t}: " + ", ".join(f"{i} ({v})" for i, _, v in hits) + ".",
             f"值大于 {t} 的编号（从 {st0} 开始）：" + "，".join(f"{i}（{v}）" for i, _, v in hits) + "。")]
    return S(lines, [repr(res)], st, 1)


# ---------------------------------------------------------------- classes
CLS_ACC = ["Account", "Wallet", "Purse", "Bank", "Vault", "PiggyBank", "Budget"]
CLS_CNT = ["Tally", "Clicker", "Counter", "Meter", "Gauge", "Scorer"]
CLS_STK = ["Stack", "Pile", "Tower", "Heap2", "Deck"]
CLS_RECT = ["Rect", "Box", "Panel", "Tile", "Frame"]


def sn_class(r, z, N):
    k = r.choice(["acc", "cnt", "stk", "rect"])
    if k == "acc":
        C, o = r.choice(CLS_ACC), N.get(["acct", "w", "acc1", "mine", "purse"])
        b0 = r.randint(20, 100)
        ops = [r.randint(5, 80) for _ in range(r.randint(2, 4))]
        bal = b0
        res = []
        for q in ops:
            if q > bal:
                res.append(False)
            else:
                bal -= q
                res.append(True)
        if all(res) or not any(res):
            return None
        lines = [f"class {C}:", "    def __init__(self, balance):", "        self.balance = balance", "    def withdraw(self, amt):",
                 "        if amt > self.balance:", "            return False", "        self.balance -= amt", "        return True",
                 f"{o} = {C}({b0})", f"oks = [{o}.withdraw(a) for a in {ops!r}]", f"print(oks, {o}.balance)"]
        trace = []
        bb = b0
        for q, ok in zip(ops, res):
            if ok:
                trace.append(tl(z, f"{q} ok → {bb - q}", f"取 {q} 成功 → {bb - q}"))
                bb -= q
            else:
                trace.append(tl(z, f"{q} > {bb} refused", f"取 {q} > {bb}，被拒绝"))
        st = [tl(z, f"Balance starts at {b0}: " + "; ".join(trace) + ".", f"余额从 {b0} 开始：" + "；".join(trace) + "。")]
        return S(lines, [f"{res!r} {bal}"], st, 2)
    if k == "cnt":
        C = r.choice(CLS_CNT)
        a, b = N.pair()
        s1, s2 = r.randint(1, 6), r.randint(1, 6)
        ha, hb = r.randint(1, 3), r.randint(1, 3)
        lines = [f"class {C}:", "    total = 0", "    def __init__(self, step):", "        self.step = step", "        self.value = 0",
                 "    def hit(self):", "        self.value += self.step", f"        {C}.total += 1", f"{a} = {C}({s1})", f"{b} = {C}({s2})"]
        lines += [f"{a}.hit()"] * ha + [f"{b}.hit()"] * hb
        lines.append(f"print({a}.value, {b}.value, {C}.total)")
        if len(lines) > 16:
            return None
        st = [tl(z, f"{a}.value = {ha} × {s1} = {ha * s1}; {b}.value = {hb} × {s2} = {hb * s2}.", f"{a}.value = {ha} × {s1} = {ha * s1}；{b}.value = {hb} × {s2} = {hb * s2}。"),
              tl(z, f"total is a class attribute shared by both objects: {ha} + {hb} = {ha + hb} hits.", f"total 是类属性，两个对象共用：{ha} + {hb} = {ha + hb} 次。")]
        return S(lines, [f"{ha * s1} {hb * s2} {ha + hb}"], st, 2)
    if k == "stk":
        C, o = r.choice(CLS_STK), N.get(["st", "s1", "pile", "stack1", "tw"])
        xs = r.sample(range(1, 30), r.randint(3, 5))
        npop = r.randint(1, 2)
        rem = xs[:-npop]
        pops = xs[::-1][:npop]
        lines = [f"class {C}:", "    def __init__(self):", "        self.items = []", "    def push(self, x):", "        self.items.append(x)",
                 "    def pop(self):", "        return self.items.pop()", f"{o} = {C}()", f"for v in {xs!r}:", f"    {o}.push(v)"]
        if npop == 1:
            lines.append(f"print({o}.pop(), {o}.items)")
        else:
            lines.append(f"print({o}.pop(), {o}.pop(), {o}.items)")
        st = [tl(z, f"After the pushes items = {xs!r}.", f"压入后 items = {xs!r}。"),
              tl(z, f"pop() removes from the end: {jn(z, pops)}; left {rem!r}.", f"pop() 从末尾弹出：{jn(z, pops)}；剩下 {rem!r}。")]
        return S(lines, [" ".join(map(str, pops)) + f" {rem!r}"], st, 1)
    C, o = r.choice(CLS_RECT), N.get(["r1", "rc", "box", "shape", "tile"])
    w, h, f = r.randint(2, 9), r.randint(2, 9), r.randint(2, 3)
    lines = [f"class {C}:", "    def __init__(self, w, h):", "        self.w, self.h = w, h", "    def area(self):", "        return self.w * self.h",
             "    def scale(self, k):", "        self.w *= k", "        self.h *= k", f"{o} = {C}({w}, {h})", f"before = {o}.area()", f"{o}.scale({f})",
             f"print(before, {o}.area())"]
    if "before" in N.used:
        return None
    N.used.add("before")
    st = [tl(z, f"Area before: {w} × {h} = {w * h}.", f"缩放前面积：{w} × {h} = {w * h}。"),
          tl(z, f"After scale({f}): {w * f} × {h * f} = {w * h * f * f}.", f"scale({f}) 之后：{w * f} × {h * f} = {w * h * f * f}。")]
    return S(lines, [f"{w * h} {w * h * f * f}"], st, 1)


# ---------------------------------------------------------------- try / except
def sn_try(r, z, N):
    k = r.choice(["parse", "div", "key", "raise", "index"])
    if k == "parse":
        v, tot = N.get(["raw", "vals", "tokens", "inputs", "strs"]), N.get(SCAL)
        vals = [str(r.randint(1, 30)) if r.random() < 0.6 else r.choice(["x", "n/a", "3.5", "abc", "", "7a", "ten", "-"]) for _ in range(r.randint(4, 6))]
        pen = r.choice([0, 1, 2])
        good = [int(q) for q in vals if q.isdigit()]
        bad = [q for q in vals if not q.isdigit()]
        if not good or not bad:
            return None
        res = sum(good) - pen * len(bad)
        lines = [f"{v} = {vals!r}", f"{tot} = 0", "for s in " + v + ":", "    try:", f"        {tot} += int(s)", "    except ValueError:",
                 f"        {tot} -= {pen}" if pen else "        pass", f"print({tot})"]
        if "s" in N.used:
            return None
        st = [tl(z, f"int() works for {jn(z, map(repr, [q for q in vals if q.isdigit()]))}; it raises ValueError for {jn(z, map(repr, bad))}.",
                 f"int() 能转换 {jn(z, map(repr, [q for q in vals if q.isdigit()]))}，对 {jn(z, map(repr, bad))} 抛出 ValueError。"),
              tl(z, f"{tot} = {' + '.join(map(str, good))}" + (f" - {pen} × {len(bad)}" if pen else "") + f" = {res}.",
                 f"{tot} = {' + '.join(map(str, good))}" + (f" - {pen} × {len(bad)}" if pen else "") + f" = {res}。")]
        return S(lines, [res], st, 1)
    if k == "div":
        ds = N.get(["divs", "ds", "bases", "parts"])
        top = r.choice([12, 24, 36, 60, 48, 30, 20])
        divs = r.sample([q for q in range(1, 13) if top % q == 0], r.randint(2, 4))
        divs.insert(r.randint(0, len(divs)), 0)
        lines = [f"{ds} = {divs!r}", f"for q in {ds}:", "    try:", f"        print({top} // q)", "    except ZeroDivisionError:",
                 f"        print({r.choice(['skip', 'zero', 'oops', 'n/a'])!r})"]
        msg = eval(lines[-1].strip()[6:-1])
        out = [str(top // q) if q else msg for q in divs]
        if "q" in N.used:
            return None
        st = [tl(z, f"{top} // each divisor: " + ", ".join(f"{q} → {top // q}" if q else f"0 → ZeroDivisionError → {msg!r}" for q in divs) + ".",
                 f"{top} 依次整除各除数：" + "，".join(f"{q} → {top // q}" if q else f"0 → ZeroDivisionError → {msg!r}" for q in divs) + "。")]
        return S(lines, out, st, 1, loop_print=True)
    if k == "key":
        d = N.get(DICTN)
        ks = r.sample(CW[:60], r.randint(2, 4))
        dd = {q: r.randint(1, 20) for q in ks}
        look = [r.choice(ks), r.choice(CW[60:])] if r.random() < 0.5 else [r.choice(CW[60:]), r.choice(ks)]
        dflt = r.choice([0, -1, 99])
        lines = [f"{d} = {dd!r}", "got = []", f"for key in {look!r}:", "    try:", f"        got.append({d}[key])", "    except KeyError:",
                 f"        got.append({dflt})", "print(got)"]
        if "got" in N.used or "key" in N.used:
            return None
        N.used.update(("got", "key"))
        res = [dd.get(q, dflt) for q in look]
        st = [tl(z, "Lookups: " + ", ".join(f"{q!r} → {dd[q]}" if q in dd else f"{q!r} missing → KeyError → {dflt}" for q in look) + ".",
                 "依次查找：" + "，".join(f"{q!r} → {dd[q]}" if q in dd else f"{q!r} 不存在 → KeyError → {dflt}" for q in look) + "。")]
        return S(lines, [repr(res)], st, 1)
    if k == "raise":
        f = N.get(FUNCN)
        lim = r.randint(10, 50)
        msg = r.choice(["too big", "over limit", "bad value", "out of range", "rejected"])
        xs = r.sample(range(1, 70), 3)
        if all(q <= lim for q in xs) or all(q > lim for q in xs):
            return None
        fin = r.random() < 0.4
        lines = [f"def {f}(x):", f"    if x > {lim}:", f"        raise ValueError({msg!r})", "    return x * 2", f"for x in {xs!r}:", "    try:",
                 f"        print({f}(x))", "    except ValueError as err:", '        print("error:", err)']
        if fin:
            lines += ["    finally:", '        print("done")']
        out = []
        for q in xs:
            out.append(str(q * 2) if q <= lim else f"error: {msg}")
            if fin:
                out.append("done")
        if "x" in N.used or "err" in N.used:
            return None
        st = [tl(z, f"Values > {lim} raise ValueError({msg!r}); the others are doubled: " + ", ".join(f"{q} → {q * 2}" if q <= lim else f"{q} → error" for q in xs) + ".",
                 f"大于 {lim} 的值抛出 ValueError({msg!r})，其余加倍：" + "，".join(f"{q} → {q * 2}" if q <= lim else f"{q} → 报错" for q in xs) + "。")]
        if fin:
            st.append(tl(z, "finally prints done after every iteration.", "finally 在每次循环后都打印 done。"))
        return S(lines, out, st, 2, loop_print=True)
    xs = N.get(LISTN)
    data = _ints(r, 1, 30, 3, 5)
    ix = r.choice([len(data), len(data) + 1, -len(data) - 1, r.randint(0, len(data) - 1), -1])
    ok = -len(data) <= ix < len(data)
    dflt = r.choice(["None", "-1", "0"])
    lines = [f"{xs} = {data!r}", "try:", f"    v = {xs}[{ix}]", "except IndexError:", f"    v = {dflt}", "print(v)"]
    if "v" in N.used:
        return None
    N.used.add("v")
    res = data[ix] if ok else dflt
    st = [tl(z, f"{xs} has {len(data)} elements (valid indices {-len(data)}..{len(data) - 1}); " + (f"{xs}[{ix}] = {res}." if ok else f"index {ix} raises IndexError, so v = {dflt}."),
             f"{xs} 有 {len(data)} 个元素（合法下标 {-len(data)}..{len(data) - 1}）；" + (f"{xs}[{ix}] = {res}。" if ok else f"下标 {ix} 越界抛出 IndexError，v = {dflt}。"))]
    return S(lines, [res], st, 1)


# ---------------------------------------------------------------- boolean short-circuit
def sn_short(r, z, N):
    k = r.choice(["calls", "calls", "values"])
    if k == "values":
        pool = [0, 3, 7, "''", "'ok'", "[]", "[1]", "None", 12]
        lit = {"''": "", "'ok'": "ok", "[]": [], "[1]": [1], "None": None}
        exprs = []
        for _ in range(r.randint(2, 3)):
            a, b = r.sample(pool, 2)
            op = r.choice(["or", "and"])
            exprs.append((a, op, b))
        lines = [f"print({a} {op} {b})" for a, op, b in exprs]
        out, st = [], []
        for a, op, b in exprs:
            va = lit.get(a, a) if isinstance(a, str) else a
            vb = lit.get(b, b) if isinstance(b, str) else b
            res = (va or vb) if op == "or" else (va and vb)
            pick = a if (op == "or") == bool(va) else b
            out.append(str(res))
            truth = tl(z, "truthy" if va else "falsy", "为真" if va else "为假")
            st.append(tl(z, f"{a} is {truth}, so `{a} {op} {b}` evaluates to {pick}.", f"{a} {truth}，所以 `{a} {op} {b}` 的值是 {pick}。"))
        return S(lines, out, st, 2)
    f = N.get(["check", "test", "probe", "ok", "is_big"])
    t = r.randint(3, 9)
    vals = r.sample(range(0, 14), r.randint(2, 3))
    op = r.choice(["and", "or"])
    lines = [f"def {f}(x):", f'    print("{f}", x)', f"    return x > {t}", "if " + f" {op} ".join(f"{f}({v})" for v in vals) + ":",
             f"    print({r.choice(['yes', 'pass', 'go'])!r})", "else:", f"    print({r.choice(['no', 'fail', 'stop'])!r})"]
    yes, no = eval(lines[4].strip()[6:-1]), eval(lines[6].strip()[6:-1])
    out, st = [], []
    res = None
    for v in vals:
        out.append(f"{f} {v}")
        b = v > t
        st.append(tl(z, f"{f}({v}) prints a line and returns {b}.", f"{f}({v}) 打印一行并返回 {b}。"))
        if (op == "and" and not b) or (op == "or" and b):
            res = b
            st.append(tl(z, f"`{op}` short-circuits here; the remaining calls are skipped.", f"`{op}` 在此短路，后面的调用不再执行。") if v != vals[-1] else
                      tl(z, f"The whole condition is {b}.", f"整个条件为 {b}。"))
            break
    else:
        res = b
        st.append(tl(z, f"All operands evaluated; the condition is {b}.", f"所有操作数都被求值，条件为 {b}。"))
    out.append(yes if res else no)
    return S(lines, out, st, 2, loop_print=True)


# ---------------------------------------------------------------- aliasing / mutation
def sn_alias(r, z, N):
    k = r.choice(["alias", "alias", "rows", "func"])
    if k == "alias":
        a, b, c = N.get(LISTN), N.get(LISTN2), N.get(["c", "copy1", "dup", "clone", "snap"])
        data = _ints(r, 1, 9, 2, 4)
        cp = r.choice([f"{a}[:]", f"list({a})", f"{a}.copy()"])
        x1, x2 = r.randint(10, 20), r.randint(21, 40)
        lines = [f"{a} = {data!r}", f"{b} = {a}", f"{c} = {cp}", f"{b}.append({x1})", f"{c}.append({x2})", f"print({a})", f"print(len({c}), {b} is {a})"]
        A = data + [x1]
        st = [tl(z, f"{b} is another name for the same list as {a}; {c} = {cp} is a separate copy.", f"{b} 与 {a} 指向同一个列表；{c} = {cp} 是独立的副本。"),
              tl(z, f"{b}.append({x1}) changes {a} too: {A!r}; {c} gets only {x2}, so it has {len(data) + 1} elements.",
                 f"{b}.append({x1}) 也改变了 {a}：{A!r}；{c} 只追加了 {x2}，共 {len(data) + 1} 个元素。")]
        return S(lines, [repr(A), f"{len(data) + 1} True"], st, 2)
    if k == "rows":
        g = N.get(["grid", "board", "m", "rows", "cells"])
        nr, nc = r.randint(2, 3), r.randint(2, 3)
        i, j = r.randrange(nr), r.randrange(nc)
        v = r.randint(1, 9)
        lines = [f"{g} = [[0] * {nc}] * {nr}", f"{g}[{i}][{j}] = {v}", f"print({g})"]
        row = [0] * nc
        row[j] = v
        res = [row] * nr
        st = [tl(z, f"[[0] * {nc}] * {nr} repeats the SAME inner list {nr} times.", f"[[0] * {nc}] * {nr} 把同一个内层列表重复了 {nr} 次。"),
              tl(z, f"Setting {g}[{i}][{j}] = {v} therefore shows up in every row: {res!r}.", f"所以 {g}[{i}][{j}] = {v} 会出现在每一行：{res!r}。")]
        return S(lines, [repr(res)], st, 2)
    f = N.get(FUNCN)
    a = N.get(LISTN)
    data = _ints(r, 1, 9, 2, 4)
    x = r.randint(10, 30)
    mode = r.choice(["append", "rebind"])
    if mode == "append":
        lines = [f"def {f}(lst):", f"    lst.append({x})", "    return len(lst)", f"{a} = {data!r}", f"n = {f}({a})", f"print(n, {a})"]
        res = data + [x]
        st = [tl(z, f"The function receives the same list object, so append modifies {a} itself.", f"函数拿到的是同一个列表对象，append 直接修改了 {a}。"),
              tl(z, f"n = {len(res)} and {a} = {res!r}.", f"n = {len(res)}，{a} = {res!r}。")]
        out = [f"{len(res)} {res!r}"]
    else:
        lines = [f"def {f}(lst):", f"    lst = lst + [{x}]", "    return len(lst)", f"{a} = {data!r}", f"n = {f}({a})", f"print(n, {a})"]
        st = [tl(z, f"lst + [{x}] builds a NEW list and rebinds the local name; {a} is unchanged.", f"lst + [{x}] 创建了新列表并只改变局部变量；{a} 不变。"),
              tl(z, f"n = {len(data) + 1}, {a} = {data!r}.", f"n = {len(data) + 1}，{a} = {data!r}。")]
        out = [f"{len(data) + 1} {data!r}"]
    if "n" in N.used:
        return None
    N.used.add("n")
    return S(lines, out, st, 2)


def sn_listops(r, z, N):
    a = N.get(LISTN)
    cur = _ints(r, 1, 9, 2, 4)
    lines = [f"{a} = {cur!r}"]
    st = []
    nops = r.randint(3, 5)
    popped = None
    for _ in range(nops):
        op = r.choice(["append", "insert", "pop", "popi", "remove", "extend", "reverse"])
        cur = list(cur)
        if op == "append":
            x = r.randint(1, 20); cur.append(x); code = f"{a}.append({x})"
        elif op == "insert":
            i, x = r.randint(0, len(cur)), r.randint(1, 20); cur.insert(i, x); code = f"{a}.insert({i}, {x})"
        elif op == "pop":
            if len(cur) < 2: continue
            popped = cur.pop(); code = f"{a}.pop()"
        elif op == "popi":
            if len(cur) < 2: continue
            i = r.randint(0, len(cur) - 1); popped = cur.pop(i); code = f"{a}.pop({i})"
        elif op == "remove":
            x = r.choice(cur)
            if len(cur) < 2: continue
            cur.remove(x); code = f"{a}.remove({x})"
            if cur.count(x) >= 1:
                code_note = True  # noqa
        elif op == "extend":
            ext = _ints(r, 1, 9, 1, 2); cur.extend(ext); code = f"{a}.extend({ext!r})"
        else:
            cur.reverse(); code = f"{a}.reverse()"
        if len(cur) > 8:
            return None
        lines.append(code)
        st.append(tl(z, f"{code} → {cur!r}", f"{code} → {cur!r}"))
    if len(st) < 2:
        return None
    lines.append(f"print({a})")
    st = [s + ("." if z == "en" else "。") for s in st]
    return S(lines, [repr(cur)], st, 1)


def sn_fib(r, z, N):
    a, b = N.pair()
    x0, y0 = r.randint(0, 3), r.randint(1, 4)
    n = r.randint(3, 7)
    rule = r.choice(["add", "add", "add2", "sub"])
    seq = [(x0, y0)]
    for _ in range(n):
        u, w = seq[-1]
        seq.append((w, u + w) if rule == "add" else (w, u + 2 * w) if rule == "add2" else (w, w - u))
    upd = {"add": f"{b}, {a} + {b}", "add2": f"{b}, {a} + 2 * {b}", "sub": f"{b}, {b} - {a}"}[rule]
    lines = [f"{a}, {b} = {x0}, {y0}", f"for _ in range({n}):", f"    {a}, {b} = {upd}", f"print({a}, {b})"]
    st = [tl(z, "The right side is evaluated first, then both names are updated together.", "先计算右边，再同时更新两个变量。"),
          tl(z, f"({a}, {b}): " + arrow(f"({u}, {w})" for u, w in seq) + ".", f"({a}, {b})：" + arrow(f"({u}, {w})" for u, w in seq) + "。")]
    return S(lines, [f"{seq[-1][0]} {seq[-1][1]}"], st, 1)


def sn_mapfilter(r, z, N):
    xs, ys = N.get(LISTN), N.get(LISTN2)
    data = _ints(r, 1, 20, 5, 8)
    m = r.randint(2, 4)
    keep_cond = r.choice([f"x % {m} != 0", f"x % {m} == 0", f"x > {r.randint(5, 14)}"])
    kf = eval(f"lambda x: {keep_cond}")
    c = r.randint(1, 5)
    mt = r.choice([f"x * 2 - {c}", f"x + {c}", "x * x", f"x // {m}", f"{c} - x"])
    mf = eval(f"lambda x: {mt}")
    kept = [a for a in data if kf(a)]
    if not kept or len(kept) == len(data):
        return None
    res = [mf(a) for a in kept]
    lines = [f"{xs} = {data!r}", f"{ys} = list(map(lambda x: {mt}, filter(lambda x: {keep_cond}, {xs})))", f"print({ys})"]
    st = [tl(z, f"filter keeps {jn(z, kept)}.", f"filter 保留 {jn(z, kept)}。"), tl(z, f"map applies {mt}: {res!r}.", f"map 计算 {mt}：{res!r}。")]
    return S(lines, [repr(res)], st, 1)


def sn_setops(r, z, N):
    a, b = N.pair()
    A = set(r.sample(range(1, 15), r.randint(3, 6)))
    B = set(r.sample(range(1, 15), r.randint(3, 6)))
    if not (A & B) or A == B:
        return None
    lines = [f"{a} = {sorted(A)!r}".replace("[", "{").replace("]", "}"), f"{b} = {sorted(B)!r}".replace("[", "{").replace("]", "}")]
    ops = r.sample([("&", "intersection", "交集"), ("|", "union", "并集"), ("-", "difference", "差集"), ("^", "symmetric difference", "对称差")], 2)
    out, st = [], []
    for op, en, zh in ops:
        res = eval(f"A {op} B")
        if r.random() < 0.5:
            lines.append(f"print(sorted({a} {op} {b}))")
            out.append(repr(sorted(res)))
        else:
            lines.append(f"print(len({a} {op} {b}))")
            out.append(str(len(res)))
        tail = "" if out[-1].startswith("[") else tl(z, f", which has {len(res)} elements", f"，共 {len(res)} 个元素")
        st.append(tl(z, f"{a} {op} {b} ({en}) = {sorted(res)!r}{tail}.", f"{a} {op} {b}（{zh}）= {sorted(res)!r}{tail}。"))
    return S(lines, out, st, 1)


def sn_strbuild(r, z, N):
    w, o = N.get(STRN), N.get(STRN2)
    word = r.choice(CW) + (r.choice(CW) if r.random() < 0.4 else "")
    k = r.choice(["vup", "skip", "shift", "dup"])
    if k == "vup":
        res = "".join(c.upper() if c in "aeiou" else c for c in word)
        body = ['    if ch in "aeiou":', f"        {o} += ch.upper()", "    else:", f"        {o} += ch"]
        st = [tl(z, f"Vowels are upper-cased, other letters copied: {res}.", f"元音变大写，其余字母原样拼接：{res}。")]
    elif k == "skip":
        res = "".join(c for i, c in enumerate(word) if i % 2 == 0)
        body = None
        st = [tl(z, f"Characters at even indices of {word!r}: {res}.", f"{word!r} 中偶数下标的字符：{res}。")]
    elif k == "shift":
        res = "".join(chr(ord(c) + 1) if c != "z" else "a" for c in word)
        body = ['    if ch == "z":', f'        {o} += "a"', "    else:", f"        {o} += chr(ord(ch) + 1)"]
        st = [tl(z, f"Each letter moves to the next one in the alphabet: {word} → {res}.", f"每个字母换成字母表中的下一个：{word} → {res}。")]
    else:
        res = "".join(c * 2 if c not in "aeiou" else c for c in word)
        body = ['    if ch not in "aeiou":', f"        {o} += ch * 2", "    else:", f"        {o} += ch"]
        st = [tl(z, f"Consonants are doubled, vowels kept once: {res}.", f"辅音字母重复两次，元音保持一次：{res}。")]
    if body is None:
        lines = [f"{w} = {word!r}", f'{o} = ""', f"for i, ch in enumerate({w}):", "    if i % 2 == 0:", f"        {o} += ch", f"print({o})"]
    else:
        lines = [f"{w} = {word!r}", f'{o} = ""', f"for ch in {w}:"] + body + [f"print({o})"]
    if "ch" in N.used:
        return None
    N.used.add("ch")
    return S(lines, [res], st, 1)


def sn_range(r, z, N):
    a = r.randint(0, 10)
    s = r.randint(2, 5)
    b = a + s * r.randint(2, 6) + r.randint(0, s - 1)
    terms = list(range(a, b, s))
    k = r.choice(["sum", "list", "rev"])
    if k == "sum":
        lines = [f"print(sum(range({a}, {b}, {s})))"]
        st = [tl(z, f"range({a}, {b}, {s}) yields {jn(z, terms)} (stops before {b}).", f"range({a}, {b}, {s}) 生成 {jn(z, terms)}（不含 {b}）。"),
              tl(z, f"Sum = {sum(terms)}.", f"和为 {sum(terms)}。")]
        return S(lines, [sum(terms)], st, 0)
    if k == "list":
        lines = [f"print(list(range({a}, {b}, {s})))"]
        st = [tl(z, f"Start at {a}, step {s}, stop before {b}.", f"从 {a} 开始，步长 {s}，在 {b} 之前停止。")]
        return S(lines, [repr(terms)], st, 0)
    terms = list(range(b, a, -s))
    lines = [f"print(list(range({b}, {a}, -{s})))"]
    st = [tl(z, f"Counting down from {b} by {s}, stopping before {a}: {terms!r}.", f"从 {b} 开始每次减 {s}，在 {a} 之前停止：{terms!r}。")]
    return S(lines, [repr(terms)], st, 1)


def sn_grade(r, z, N):
    f = N.get(["grade", "label_of", "band", "rate", "classify", "tier"])
    hi, mid = r.choice([(90, 75), (85, 70), (80, 60), (90, 80), (70, 50)])
    l1, l2, l3 = r.choice([("A", "B", "C"), ("high", "mid", "low"), ("gold", "silver", "bronze"), ("H", "M", "L")])
    xs = [r.randint(40, 100) for _ in range(r.randint(3, 6))]
    xsn = N.get(LISTN)
    lines = [f"def {f}(s):", f"    if s >= {hi}:", f"        return {l1!r}", f"    elif s >= {mid}:", f"        return {l2!r}", f"    return {l3!r}",
             f"{xsn} = {xs!r}", f'print(" ".join({f}(s) for s in {xsn}))']
    labs = [l1 if q >= hi else l2 if q >= mid else l3 for q in xs]
    st = [tl(z, f">= {hi} → {l1}, >= {mid} → {l2}, else {l3}: " + ", ".join(f"{q} → {lb}" for q, lb in zip(xs, labs)) + ".",
             f">= {hi} 为 {l1}，>= {mid} 为 {l2}，否则 {l3}：" + "，".join(f"{q} → {lb}" for q, lb in zip(xs, labs)) + "。")]
    return S(lines, [" ".join(labs)], st, 1)


def sn_items(r, z, N):
    d = N.get(DICTN)
    ks = r.sample(CW, r.randint(3, 6))
    dd = {q: r.randint(0, 40) for q in ks}
    t = r.randint(8, 30)
    sel = [q for q, v in dd.items() if v >= t]
    if not sel or len(sel) == len(dd):
        return None
    srt = r.random() < 0.5
    out_n = N.get(["picked", "found", "matches", "chosen", "big_keys", "selected", "hits_keys"])
    lines = [f"{d} = {dd!r}", f"{out_n} = []", f"for k, v in {d}.items():", f"    if v >= {t}:", f"        {out_n}.append(k)",
             f"print(sorted({out_n}))" if srt else f"print({out_n})"]
    if "k" in N.used or "v" in N.used:
        return None
    res = sorted(sel) if srt else sel
    st = [tl(z, f"Keys with value >= {t}, in insertion order: {jn(z, sel)}.", f"值 >= {t} 的键（按插入顺序）：{jn(z, sel)}。")]
    if srt:
        st.append(tl(z, f"Sorted alphabetically: {res!r}.", f"按字母序排序：{res!r}。"))
    return S(lines, [repr(res)], st, 1)


def sn_depth(r, z, N):
    s = ""
    d = 0
    while len(s) < r.randint(6, 14):
        if d == 0 or (r.random() < 0.55 and d < 4):
            s += "("; d += 1
        else:
            s += ")"; d -= 1
    s += ")" * d
    sv = N.get(STRN)
    depths = []
    d = 0
    for c in s:
        d += 1 if c == "(" else -1
        depths.append(d)
    lines = [f"{sv} = {s!r}", "depth = best = 0", f"for c in {sv}:", '    depth += 1 if c == "(" else -1', "    best = max(best, depth)", "print(best, depth)"]
    if {"depth", "best", "c"} & N.used:
        return None
    N.used.update(("depth", "best", "c"))
    st = [tl(z, f"depth after each character: {jn(z, depths)}.", f"每个字符之后的 depth：{jn(z, depths)}。"),
          tl(z, f"Maximum {max(depths)}; final depth {depths[-1]}.", f"最大值 {max(depths)}，最终 depth 为 {depths[-1]}。")]
    return S(lines, [f"{max(depths)} {depths[-1]}"], st, 1)


def sn_math(r, z, N):
    if "math" in N.used:
        return None
    N.used.add("math")
    k = r.sample(["ceil", "gcd", "isqrt", "floorneg", "fact"], 2)
    lines = ["import math"]
    out, st = [], []
    for q in k:
        if q == "ceil":
            a, b = r.randint(10, 99), r.randint(3, 9)
            if a % b == 0:
                a += 1
            lines.append(f"print(math.ceil({a} / {b}))"); res = -(-a // b)
            st.append(tl(z, f"{a} / {b} ≈ {a / b:.3f}, rounded up to {res}.", f"{a} / {b} ≈ {a / b:.3f}，向上取整为 {res}。"))
        elif q == "gcd":
            g = r.randint(2, 12); a, b = g * r.randint(2, 9), g * r.randint(2, 9); res = math.gcd(a, b)
            lines.append(f"print(math.gcd({a}, {b}))")
            st.append(tl(z, f"The greatest common divisor of {a} and {b} is {res}.", f"{a} 和 {b} 的最大公约数是 {res}。"))
        elif q == "isqrt":
            a = r.randint(10, 200); res = math.isqrt(a)
            lines.append(f"print(math.isqrt({a}))")
            st.append(tl(z, f"{res}² = {res * res} <= {a} < {(res + 1) ** 2} = {res + 1}², so isqrt gives {res}.", f"{res}² = {res * res} <= {a} < {(res + 1) ** 2}，所以 isqrt 结果为 {res}。"))
        elif q == "floorneg":
            a, b = r.randint(10, 60), r.randint(3, 9)
            if a % b == 0:
                a += 1
            lines.append(f"print(math.floor(-{a} / {b}))"); res = math.floor(-a / b)
            st.append(tl(z, f"-{a} / {b} ≈ {-a / b:.3f}; floor goes down to {res}.", f"-{a} / {b} ≈ {-a / b:.3f}，向下取整为 {res}。"))
        else:
            a = r.randint(3, 7); res = math.factorial(a)
            lines.append(f"print(math.factorial({a}))")
            st.append(tl(z, f"{a}! = {res}.", f"{a}! = {res}。"))
        out.append(str(res))
    return S(lines, out, st, 1)


def sn_loopprint(r, z, N):
    i = N.get(["i", "n", "k", "x", "num", "j"])
    a = r.randint(0, 12)
    stp = r.choice([1, 1, 1, 2, 3])
    b = a + stp * r.randint(4, 10)
    p, q = r.sample([2, 3, 4, 5, 6, 7], 2)
    rem = 0 if r.random() < 0.7 else r.randint(1, p - 1)
    cond_s = f"{i} % {p} == {rem}"
    c = r.randint(1, 9)
    pe = r.choice(["{i}", "{i}", "{i} * {c}", "{i} + {c}", "{i} - {c}", "{i} * {i}"])
    pe2 = r.choice(["-{i}", "{i} // 2", "{i} * 10", "{i} % 4"])
    pf = eval("lambda v: " + pe.format(i="v", c=c))
    pf2 = eval("lambda v: " + pe2.format(i="v"))
    mode = r.choice(["if", "ifelif"])
    out, hit, hit2 = [], [], []
    for v in range(a, b, stp):
        if v % p == rem:
            out.append(str(pf(v))); hit.append(v)
        elif mode == "ifelif" and v % q == 0:
            out.append(str(pf2(v))); hit2.append(v)
    if not out or len(out) > 6:
        return None
    rng = f"range({a}, {b})" if stp == 1 else f"range({a}, {b}, {stp})"
    lines = [f"for {i} in {rng}:", f"    if {cond_s}:", f"        print({pe.format(i=i, c=c)})"]
    if mode == "ifelif":
        lines += [f"    elif {i} % {q} == 0:", f"        print({pe2.format(i=i)})"]
    vals = list(range(a, b, stp))
    st = [tl(z, f"{i} takes {jn(z, vals)}." if len(vals) <= 12 else f"{i} goes from {a} to {vals[-1]} in steps of {stp}.",
             f"{i} 依次取 {jn(z, vals)}。" if len(vals) <= 12 else f"{i} 从 {a} 到 {vals[-1]}，步长 {stp}。"),
          tl(z, f"{cond_s} holds for {jn(z, hit)}" + (f"; the elif catches {jn(z, hit2)}" if hit2 else "") + ".",
             f"{cond_s} 对 {jn(z, hit)} 成立" + (f"；elif 分支命中 {jn(z, hit2)}" if hit2 else "") + "。"),
          tl(z, f"Printed in order: {jn(z, out)}.", f"依次打印：{jn(z, out)}。")]
    return S(lines, out, st, 1, loop_print=True)


SNIPPETS = [(sn_acc, 3), (sn_while, 3), (sn_listcomp, 2.5), (sn_pairs, 1), (sn_dictcomp, 1.5), (sn_slice, 2.5), (sn_str, 2.5),
            (sn_fstr, 1.5), (sn_sort, 2), (sn_minmax, 1.5), (sn_count, 2), (sn_closure, 1.5), (sn_func, 4), (sn_divmod, 1.5),
            (sn_enumzip, 1.5), (sn_class, 2), (sn_try, 2), (sn_short, 1.5), (sn_alias, 1.5), (sn_listops, 1.5), (sn_fib, 1.2),
            (sn_mapfilter, 1.2), (sn_setops, 1), (sn_strbuild, 1.2), (sn_range, 0.8), (sn_grade, 1), (sn_items, 1), (sn_depth, 0.8),
            (sn_math, 0.8), (sn_loopprint, 1)]
LOOP_SNIPS = [(sn_enumzip, 1), (sn_try, 1), (sn_short, 1), (sn_loopprint, 2), (sn_fstr, 0.3)]


# ---------------------------------------------------------------- program assembly + execution check
MISMATCH = []  # (code, expected, got) for self-test diagnostics


def build_prog(r, z, first_pool=None, min_lines=4, max_lines=18, extra_p=0.35, max_out=6):
    N = Names(r)
    snips = []
    pools = [first_pool or SNIPPETS]
    for i in range(3):
        pool = pools[0] if i == 0 else SNIPPETS
        s = None
        for _ in range(3):
            s = _wpick(r, pool)(r, z, N)
            if s:
                break
        if not s:
            return None
        snips.append(s)
        nl = sum(len(q["lines"]) for q in snips)
        if nl >= min_lines and (len(snips) >= 2 or r.random() > extra_p):
            break
    lines = []
    for i, s in enumerate(snips):
        if i and (r.random() < 0.5 or s["lines"][0].startswith(("def ", "class ")) or lines[-1].startswith(" ")):
            lines.append("")
        lines += s["lines"]
    nl = sum(1 for q in lines if q.strip())
    out = [o for s in snips for o in s["out"]]
    steps = [q for s in snips for q in s["steps"]]
    if not (min_lines <= nl <= max_lines) or len(out) > max_out or len(steps) > 8 or any(not o.strip() for o in out):
        STATS["prog_shape"] += 1
        return None
    exp = clean_out("\n".join(out))
    if len(exp) > 200:
        STATS["prog_long_out"] += 1
        return None
    code = "\n".join(lines)
    res = run_prog(code)
    if res is None:
        STATS["exec_fail"] += 1
        MISMATCH.append(("EXEC_FAIL", code, exp, None))
        return None
    got = clean_out(res[0])
    if got != exp:
        STATS["mismatch"] += 1
        MISMATCH.append(("MISMATCH", code, exp, got))
        return None
    lv = max(s["lvl"] for s in snips)
    diff = "easy" if (len(snips) == 1 and lv == 0 and nl <= 7) else ("hard" if (lv == 2 or nl >= 13 or len(steps) >= 6) else "medium")
    return dict(code=code, out=got, steps=steps, diff=diff, n_snip=len(snips), loop_print=any(s["loop_print"] for s in snips),
                snips=[s["lvl"] for s in snips])


def _code_q(r, z, frames, code, **kw):
    fr = r.choice(frames).format(**kw)
    block = "```python\n" + code + "\n```"
    if r.random() < 0.7:
        return fr + "\n\n" + block
    return block + "\n\n" + fr


CO_EN = ["What does the following Python code print?", "Predict the output of this program.", "What is printed when this Python snippet runs?",
         "Trace the code below and give its exact output.", "Run the following Python 3 code in your head. What appears on standard output?",
         "What output does this script produce?", "Determine what the program below prints.", "Consider the following Python program. What does it print?",
         "Here is a short Python program. What is its output?", "Without running it, work out what this code writes to the console."]
CO_EN_AFTER = ["What does the code above print?", "What is the output of the program above?", "What gets printed when the snippet above is executed?",
               "Give the exact output of the code above.", "Predict what the program above prints.", "What does this script output?"]
CO_ZH = ["下面这段 Python 代码会输出什么？", "阅读下面的 Python 程序，写出它的运行输出。", "运行以下 Python 代码，屏幕上会打印出什么？",
         "请预测这段 Python 程序的输出结果。", "下列 Python 代码执行后输出什么？", "给出下面程序运行后的打印内容。", "这段代码运行后，控制台上显示的内容是什么？",
         "假设用 Python 3 运行下面的代码，输出是什么？", "仔细阅读代码，写出 print 语句打印的全部内容。"]
CO_ZH_AFTER = ["上面的代码会输出什么？", "上述程序的运行结果是什么？", "执行上面这段代码，会打印出什么？", "写出上面程序的输出。", "上面这段 Python 代码的输出是什么？",
               "运行上述代码后，终端上会显示什么？"]


def gen_code_output(r, z):
    p = build_prog(r, z)
    if not p:
        return None
    block = "```python\n" + p["code"] + "\n```"
    if r.random() < 0.7:
        q = r.choice(CO_EN if z == "en" else CO_ZH) + "\n\n" + block
    else:
        q = block + "\n\n" + r.choice(CO_EN_AFTER if z == "en" else CO_ZH_AFTER)
    return mk("code_io.output", "code_io", z, q, "code_out", p["out"], p["steps"], p["diff"], meta=dict(n_snip=p["n_snip"]))


RV_EN = ["Given the definition below, what does `{call}` return?", "What value is returned by `{call}`?", "Consider this Python function. What is the result of `{call}`?",
         "What does the call `{call}` evaluate to?", "Read the function below and determine the return value of `{call}`.", "If you call `{call}`, what comes back?",
         "Work out the value of `{call}` for the code below."]
RV_ZH = ["根据下面的函数定义，`{call}` 的返回值是什么？", "调用 `{call}` 会返回什么值？", "阅读下面的 Python 函数，`{call}` 的结果是多少？", "`{call}` 的计算结果是什么？",
         "请写出 `{call}` 的返回值。", "对于下面的代码，表达式 `{call}` 的值是什么？", "下面定义了一个函数。执行 `{call}` 会得到什么？"]
RV_RES_EN = ["After this code runs, what is the value of `{var}`?", "What value does `{var}` hold at the end of this program?", "Once the code below has executed, what is `{var}`?",
             "What is stored in `{var}` after running the following code?", "Determine the final value of `{var}`.", "Trace the code. What does `{var}` equal at the end?"]
RV_RES_ZH = ["这段代码运行结束后，`{var}` 的值是什么？", "执行下面的程序后，变量 `{var}` 等于多少？", "运行以下代码后，`{var}` 中保存的是什么？", "请给出程序结束时 `{var}` 的值。",
             "阅读代码，写出 `{var}` 的最终取值。", "下面的代码执行完后，`{var}` 是多少？"]


def gen_code_return(r, z):
    N = Names(r)
    fname = N.get(FUNCN)
    t = _rename(r, _wpick(r, FN_TEMPLATES)(r, z, fname))
    use_var = r.random() < 0.35
    var = r.choice(["result", "answer_val", "out", "val", "res", "r"]) if use_var else None
    lines = list(t["lines"])
    if use_var:
        lines.append(f"{var} = {t['call']}")
    code = "\n".join(lines)
    res = run_prog(code, ret_expr=var if use_var else t["call"])
    if res is None:
        STATS["exec_fail"] += 1
        MISMATCH.append(("EXEC_FAIL_RV", code, repr(t["ret"]), None))
        return None
    got = res[1]
    if got != t["ret"] or type(got) is not type(t["ret"]):
        STATS["mismatch"] += 1
        MISMATCH.append(("MISMATCH_RV", code, repr(t["ret"]), repr(got)))
        return None
    block = "```python\n" + code + "\n```"
    if use_var:
        fr = r.choice(RV_RES_EN if z == "en" else RV_RES_ZH).format(var=var)
    else:
        fr = r.choice(RV_EN if z == "en" else RV_ZH).format(call=t["call"])
    q = fr + "\n\n" + block if r.random() < 0.75 else block + "\n\n" + fr
    diff = "easy" if t["lvl"] == 0 else ("hard" if t["lvl"] == 2 else "medium")
    if isinstance(got, int) and not isinstance(got, bool):
        return mk("code_io.return_value", "code_io", z, q, "num", str(got), t["steps"], diff)
    if isinstance(got, str):
        if not got or len(got) > 60:
            return None
        return mk("code_io.return_value", "code_io", z, q, "text", got, t["steps"], diff, aliases=[repr(got), '"' + got + '"'])
    g = repr(got)
    if len(g) > 60:
        return None
    return mk("code_io.return_value", "code_io", z, q, "text", g, t["steps"], diff)


FL_EN = {"first": ["Which line does this program print first?", "What is the first line of output produced by the code below?",
                   "When the following code runs, which of these lines appears first?", "Identify the first line this snippet prints.",
                   "Of the options, which one is the first line of output?", "The program prints several lines. Which one comes first?"],
         "last": ["Which line does this program print last?", "What is the final line of output produced by the code below?",
                  "When the following code runs, which of these lines is printed last?", "Identify the last line this snippet prints.",
                  "Of the options, which one is the last line of output?", "The program prints several lines. Which one comes last?"]}
FL_ZH = {"first": ["这段程序打印的第一行是什么？", "下面的代码运行后，输出的第一行是哪一个？", "运行以下代码，最先打印出来的是哪一行？", "下列选项中，哪一个是该程序输出的第一行？",
                   "程序会打印多行内容，其中第一行是什么？", "阅读代码，选出它输出的第一行。"],
         "last": ["这段程序打印的最后一行是什么？", "下面的代码运行后，输出的最后一行是哪一个？", "运行以下代码，最后打印出来的是哪一行？", "下列选项中，哪一个是该程序输出的最后一行？",
                  "程序会打印多行内容，其中最后一行是什么？", "阅读代码，选出它输出的最后一行。"]}


def _perturb(r, s):
    nums = list(re.finditer(r"-?\d+", s))
    if nums and r.random() < 0.85:
        m = r.choice(nums)
        v = int(m.group())
        nv = v + r.choice([-2, -1, 1, 2, 3]) if r.random() < 0.8 else -v if v else 1
        return s[:m.start()] + str(nv) + s[m.end():]
    if len(s) > 2:
        k = r.choice(["drop", "swapcase", "rev"])
        if k == "drop":
            i = r.randrange(len(s))
            return s[:i] + s[i + 1:]
        if k == "swapcase":
            return s.swapcase()
        return s[::-1]
    return None


def gen_code_firstline(r, z):
    p = build_prog(r, z, extra_p=0.6)
    if not p:
        return None
    lines = p["out"].split("\n")
    if len(lines) < 2 or len(set(lines)) < len(lines):
        return None
    which = r.choice(["first", "first", "last"])
    tgt = lines[0] if which == "first" else lines[-1]
    ch = [tgt] + [q for q in lines if q != tgt][:2]
    tries = 0
    while len(ch) < 4 and tries < 12:
        tries += 1
        pp = _perturb(r, r.choice(ch))
        if pp and pp.strip() and pp not in ch and pp not in lines and "\n" not in pp:
            ch.append(pp)
    if len(ch) < 3:
        return None
    r.shuffle(ch)
    block = "```python\n" + p["code"] + "\n```"
    fr = r.choice((FL_EN if z == "en" else FL_ZH)[which])
    q = fr + "\n\n" + block if r.random() < 0.7 else block + "\n\n" + fr
    steps = p["steps"] + [tl(z, f"The output lines in order: {' | '.join(lines)}.", f"按顺序输出：{' | '.join(lines)}。")] if len(p["steps"]) < 8 else p["steps"]
    return mk("code_io.first_line", "code_io", z, q, "mc", ch.index(tgt), steps, p["diff"], choices=ch, meta=dict(which=which))


LC_EN = ["How many lines does this program print?", "Count the lines of output produced by the code below.", "When the following code runs, how many lines appear on the console?",
         "How many separate lines of output does this snippet produce?", "Run the program below mentally. How many lines does it output in total?",
         "How many times does a new line of output get printed by this code?"]
LC_ZH = ["这段程序一共打印多少行？", "运行下面的代码，会输出几行内容？", "下列代码执行后，控制台上一共显示几行？", "数一数这段代码输出了多少行。",
         "请判断下面的程序总共输出几行。", "运行以下 Python 代码，输出共有多少行？"]


def gen_code_linecount(r, z):
    p = build_prog(r, z, first_pool=LOOP_SNIPS, extra_p=0.5)
    if not p or not p["loop_print"]:
        return None
    n = len(p["out"].split("\n"))
    if n < 2:
        return None
    block = "```python\n" + p["code"] + "\n```"
    fr = r.choice(LC_EN if z == "en" else LC_ZH)
    q = fr + "\n\n" + block if r.random() < 0.7 else block + "\n\n" + fr
    steps = list(p["steps"])
    if len(steps) < 8:
        steps.append(r.choice([tl(z, f"Altogether {n} lines are printed.", f"总共打印 {n} 行。"), tl(z, f"That makes {n} lines of output.", f"合计输出 {n} 行。")]))
    return mk("code_io.line_count", "code_io", z, q, "num", str(n), steps, p["diff"], unit=tl(z, "lines", "行"))


# ======================================================================================================================
# table family
# ======================================================================================================================
EN_NAMES = ["Anna", "Ben", "Carla", "David", "Elena", "Frank", "Grace", "Hassan", "Irene", "Jack", "Kira", "Liam", "Maya", "Noah",
            "Olivia", "Pedro", "Quinn", "Rosa", "Sam", "Tara", "Umar", "Vera", "Will", "Ximena", "Yusuf", "Zara", "Alan", "Beth",
            "Chen", "Diana", "Ethan", "Fiona", "George", "Hana", "Ivan", "Julia", "Kevin", "Lucia", "Marco", "Nina", "Oscar", "Priya",
            "Ravi", "Sofia", "Tom", "Uma", "Victor", "Wendy", "Yara", "Zoe", "Aiden", "Bianca", "Caleb", "Daria", "Emil", "Freya",
            "Gabriel", "Helen", "Isaac", "Jade", "Karim", "Leah", "Mateo", "Nadia", "Owen", "Paula", "Rachel", "Simon", "Tess",
            "Ulla", "Vince", "Wes", "Yuki", "Amir", "Bruno", "Clara", "Dev", "Eva", "Felix", "Gemma"]
EN_CITIES = ["Paris", "Berlin", "Madrid", "Rome", "Lisbon", "Vienna", "Prague", "Dublin", "Oslo", "Helsinki", "Athens", "Cairo",
             "Nairobi", "Lagos", "Tokyo", "Seoul", "Bangkok", "Hanoi", "Manila", "Jakarta", "Delhi", "Mumbai", "Dubai", "Istanbul",
             "Moscow", "Warsaw", "Budapest", "Zurich", "Brussels", "Amsterdam", "London", "Edinburgh", "Toronto", "Chicago",
             "Denver", "Miami", "Boston", "Seattle", "Mexico City", "Lima", "Bogota", "Santiago", "Sydney", "Perth", "Auckland",
             "Cape Town", "Casablanca", "Reykjavik", "Vancouver", "Montreal", "Havana", "Quito", "Doha", "Riyadh", "Singapore"]
EN_PRODUCTS = ["Desk lamp", "Notebook", "Water bottle", "Backpack", "Stapler", "Coffee mug", "Headphones", "USB cable", "Mouse pad",
               "Umbrella", "Yoga mat", "Phone case", "Pencil set", "Kettle", "Toaster", "Blender", "Frying pan", "Cutting board",
               "Garden hose", "Plant pot", "Seed pack", "Rake", "Puzzle", "Kite", "Board game", "Toy car", "Picnic blanket",
               "Lunch box", "Wall clock", "Doormat", "Candle", "Photo frame", "Towel set", "Soap dispenser", "Bike light", "Helmet",
               "Tent", "Sleeping bag", "Flashlight", "Thermos", "Scarf", "Gloves", "Rain boots", "Sun hat", "Sketchbook", "Glue stick"]
EN_TEAMS = ["Riverside Rovers", "Hilltop United", "Harbor City", "Northgate FC", "Valley Wolves", "Eastfield Eagles", "Lakeside Lions",
            "Stone Bridge", "Redwood Rangers", "Coastal Sharks", "Pine Hill", "Westbrook Wanderers", "Ironworks", "Meadow Town",
            "Silver Falls", "Old Mill", "Oakridge", "Kingsport", "Bayview Bears", "Granite City", "Fox Hollow", "Sunset Strikers",
            "Maple Leafs FC", "Thunder Bay", "Crystal Lake", "Highland Hawks", "Seaside Rovers", "Copper Town"]
EN_DEPTS = ["Marketing", "Sales", "IT", "HR", "Finance", "Legal", "Support", "Research", "Design", "Logistics", "Facilities",
            "Training", "Operations", "Purchasing", "Quality", "Security"]
EN_ADJ = ["Silent", "Hidden", "Golden", "Last", "Broken", "Northern", "Quiet", "Lost", "Distant", "Burning", "Paper", "Glass",
          "Winter", "Summer", "Secret", "Little", "Iron", "Blue", "Crooked", "Endless"]
EN_NOUN = ["Harbor", "Garden", "River", "Clock", "Lantern", "Forest", "Island", "Bridge", "Letter", "Mountain", "Road", "Kingdom",
           "Orchard", "Station", "Window", "Map", "Tide", "Voyage", "Archive", "Compass"]
EN_DISHES = ["Tomato soup", "Caesar salad", "Garlic bread", "Spring rolls", "Grilled salmon", "Beef stew", "Mushroom risotto",
             "Chicken curry", "Veggie burger", "Fish tacos", "Lasagna", "Pad thai", "Lamb chops", "Falafel wrap", "Apple pie",
             "Cheesecake", "Ice cream", "Brownie", "Fruit salad", "Pancakes", "Onion rings", "Pumpkin soup", "Shrimp pasta",
             "Steak frites", "Noodle bowl", "Lemon tart", "Carrot cake", "Bruschetta"]
EN_FRUITS = ["Apples", "Bananas", "Cherries", "Grapes", "Kiwis", "Lemons", "Limes", "Mangoes", "Oranges", "Peaches", "Pears", "Plums",
             "Pineapples", "Strawberries", "Blueberries", "Watermelons", "Apricots", "Figs", "Papayas", "Avocados", "Melons", "Pomegranates"]
EN_ORIGINS = ["Spain", "Chile", "Italy", "Peru", "Kenya", "Morocco", "Brazil", "Mexico", "Greece", "Turkey", "India", "Egypt"]
EN_CLUBS = ["Chess club", "Drama club", "Robotics club", "Choir", "Art club", "Debate club", "Photography club", "Hiking club",
            "Coding club", "Book club", "Science club", "Dance club", "Garden club", "Film club", "Math club", "Music band",
            "Cooking club", "Astronomy club", "Football team", "Swim team"]
EN_PAGES = ["Home", "Pricing", "Blog", "About", "Careers", "Docs", "Contact", "Login", "Shop", "Support", "FAQ", "News", "Events",
            "Gallery", "Downloads", "Partners", "Checkout", "Search"]
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

ZH_NAMES = ["张伟", "王芳", "李娜", "刘洋", "陈静", "杨磊", "赵敏", "黄强", "周婷", "吴昊", "徐丽", "孙浩", "马超", "朱琳", "胡军", "郭敏",
            "何静", "林峰", "罗娟", "高翔", "梁雪", "宋佳", "郑凯", "谢婷", "韩冰", "唐杰", "冯雨", "于洋", "董明", "萧然", "程刚", "曹颖",
            "袁博", "邓超", "许晴", "傅磊", "沈悦", "曾宇", "彭涛", "吕欣", "苏航", "卢静", "蒋华", "蔡琳", "贾鹏", "丁宁", "魏然", "薛凯",
            "叶青", "阎涛", "余晨", "潘婷", "杜宇", "戴军", "夏雪", "钟毅", "汪洋", "田甜", "任杰", "姜楠", "范冰", "方舟", "石磊", "姚远",
            "谭雅", "廖凡", "邹静", "熊伟", "金鑫", "陆遥", "郝帅", "孔丽", "白雪", "崔浩", "康宁", "毛毅", "邱实", "秦朗", "江涛", "史强"]
ZH_CITIES = ["北京", "上海", "广州", "深圳", "成都", "重庆", "杭州", "南京", "武汉", "西安", "天津", "苏州", "长沙", "郑州", "青岛",
             "沈阳", "大连", "厦门", "昆明", "贵阳", "南宁", "海口", "三亚", "拉萨", "西宁", "兰州", "银川", "乌鲁木齐", "呼和浩特",
             "哈尔滨", "长春", "石家庄", "太原", "济南", "合肥", "南昌", "福州", "宁波", "无锡", "珠海", "桂林", "丽江", "洛阳", "开封"]
ZH_PRODUCTS = ["台灯", "笔记本", "保温杯", "双肩包", "订书机", "马克杯", "耳机", "数据线", "鼠标垫", "雨伞", "瑜伽垫", "手机壳", "铅笔盒",
               "电水壶", "烤面包机", "榨汁机", "平底锅", "砧板", "水管", "花盆", "种子包", "拼图", "风筝", "棋盘游戏", "玩具车", "野餐垫",
               "饭盒", "挂钟", "地垫", "香薰蜡烛", "相框", "毛巾套装", "皂液器", "车灯", "头盔", "帐篷", "睡袋", "手电筒", "围巾", "手套"]
ZH_TEAMS = ["江城队", "海港队", "山城队", "星辰队", "雄鹰队", "猛虎队", "飞龙队", "蓝鲸队", "烈火队", "疾风队", "金沙队", "银河队",
            "天府队", "东湖队", "西湖队", "北岭队", "南山队", "长风队", "青松队", "红枫队", "白鹭队", "黑马队"]
ZH_DEPTS = ["市场部", "销售部", "技术部", "人事部", "财务部", "法务部", "客服部", "研发部", "设计部", "物流部", "行政部", "采购部", "质检部", "培训部"]
ZH_BOOK_A = ["遥远的", "沉默的", "金色的", "最后的", "破碎的", "北方的", "安静的", "失落的", "燃烧的", "纸做的", "冬天的", "夏日的", "秘密的", "小小的"]
ZH_BOOK_B = ["港湾", "花园", "河流", "时钟", "灯塔", "森林", "岛屿", "桥", "来信", "山谷", "道路", "王国", "果园", "车站", "窗", "地图", "潮汐", "旅程"]
ZH_DISHES = ["宫保鸡丁", "鱼香肉丝", "麻婆豆腐", "红烧肉", "糖醋排骨", "西红柿炒蛋", "清蒸鲈鱼", "回锅肉", "酸辣土豆丝", "干煸豆角",
             "水煮鱼", "京酱肉丝", "蒜蓉西兰花", "凉拌黄瓜", "皮蛋豆腐", "口水鸡", "扬州炒饭", "牛肉面", "葱油饼", "小笼包", "酸辣汤",
             "紫菜蛋花汤", "玉米排骨汤", "蛋炒饭", "炸酱面", "锅包肉"]
ZH_FRUITS = ["苹果", "香蕉", "樱桃", "葡萄", "猕猴桃", "柠檬", "芒果", "橙子", "桃子", "梨", "李子", "菠萝", "草莓", "蓝莓", "西瓜",
             "杏", "荔枝", "龙眼", "火龙果", "柚子", "哈密瓜", "石榴"]
ZH_ORIGINS = ["山东", "海南", "新疆", "广西", "云南", "陕西", "四川", "福建", "广东", "河北", "辽宁", "浙江"]
ZH_CLUBS = ["书法社", "篮球社", "围棋社", "合唱团", "美术社", "辩论社", "摄影社", "登山社", "编程社", "读书会", "科技社", "舞蹈社",
            "园艺社", "电影社", "数学社", "乐队", "烹饪社", "天文社", "足球队", "游泳队"]
MONTHS_ZH = [f"{i}月" for i in range(1, 13)]


def C(h, ph=None, kind="num", pool=None, lo=0, hi=100, step=1, dec=0, unit=None, sup=None, fn=None, agg="sum"):
    return dict(h=h, ph=ph or h, kind=kind, pool=pool, lo=lo, hi=hi, step=step, dec=dec, unit=unit, sup=sup, fn=fn, agg=agg)


def Dm(ent, cols, caps, derived=(), mw="个", nrow=(4, 12)):
    return dict(ent=ent, cols=cols, caps=caps, derived=list(derived), mw=mw, nrow=nrow)


def _book_en(r):
    return f"The {r.choice(EN_ADJ)} {r.choice(EN_NOUN)}"


def _book_zh(r):
    return f"《{r.choice(ZH_BOOK_A)}{r.choice(ZH_BOOK_B)}》"


MOST = ("most", "fewest")
HI = ("highest", "lowest")
LG = ("largest", "smallest")
ZMOST = ("最多", "最少")
ZHI = ("最高", "最低")
ZLG = ("最大", "最小")

DOM_EN = [
    Dm(("salesperson", "salespeople"), [C("Salesperson", kind="key", pool=EN_NAMES), C("Region", "region", kind="cat", pool=["North", "South", "East", "West", "Central"]),
       C("Units sold", "units sold", lo=10, hi=120, unit="units", sup=MOST), C("Revenue ($)", "revenue", lo=800, hi=9500, step=10, unit="dollars", sup=HI),
       C("Returns", "returns", lo=0, hi=9, unit="units", sup=MOST)],
       ["Quarterly sales figures for a small sales team:", "The table below shows last month's sales by salesperson.", "Sales report:"],
       [("Net units", "net units", lambda w: w["Units sold"] - w["Returns"], "Units sold − Returns", lambda w: f"{w['Units sold']} − {w['Returns']}")]),
    Dm(("student", "students"), [C("Student", kind="key", pool=EN_NAMES), C("Class", "class", kind="cat", pool=["7A", "7B", "7C"]),
       C("Math", "math score", lo=45, hi=100, unit="points", sup=HI), C("English", "English score", lo=45, hi=100, unit="points", sup=HI),
       C("Science", "science score", lo=45, hi=100, unit="points", sup=HI)],
       ["End-of-term test scores:", "The table lists each student's marks in three subjects.", "Exam results for a group of students:"],
       [("Total", "total score", lambda w: w["Math"] + w["English"] + w["Science"], "Math + English + Science", lambda w: f"{w['Math']} + {w['English']} + {w['Science']}")]),
    Dm(("city", "cities"), [C("City", kind="key", pool=EN_CITIES), C("Sky", "sky condition", kind="cat", pool=["Sunny", "Cloudy", "Rainy"]),
       C("High (°C)", "high temperature", lo=8, hi=38, unit="°C", sup=HI, agg="avg"),
       C("Low (°C)", "low temperature", unit="°C", sup=HI, agg="avg", fn=lambda r, w: w["High (°C)"] - r.randint(3, 14)),
       C("Rain (mm)", "rainfall", lo=0, hi=40, step=Fraction(1, 10), dec=1, unit="mm", sup=HI)],
       ["Weather observations for one day:", "Daily weather summary for several cities:", "The table records a day's weather in different cities."],
       [("Range", "temperature range", lambda w: w["High (°C)"] - w["Low (°C)"], "High − Low", lambda w: f"{w['High (°C)']} − ({w['Low (°C)']})" if w['Low (°C)'] < 0 else f"{w['High (°C)']} − {w['Low (°C)']}")]),
    Dm(("product", "products"), [C("Product", kind="key", pool=EN_PRODUCTS), C("Category", "category", kind="cat", pool=["Office", "Kitchen", "Garden", "Toys", "Outdoor"]),
       C("Stock", "stock", lo=0, hi=250, unit="units", sup=LG), C("Price ($)", "price", lo=2, hi=60, step=Fraction(1, 2), dec=2, unit="dollars", sup=HI, agg="avg")],
       ["Current inventory of a small shop:", "Warehouse stock list:", "The table shows stock levels and prices."],
       [("Stock value", "stock value", lambda w: w["Stock"] * w["Price ($)"], "Stock × Price", lambda w: f"{w['Stock']} × {_fmt(w['Price ($)'], 2)}")]),
    Dm(("team", "teams"), [C("Team", kind="key", pool=EN_TEAMS), C("Group", "group", kind="cat", pool=["A", "B"]), C("Wins", "number of wins", lo=0, hi=12, sup=HI),
       C("Draws", "number of draws", lo=0, hi=8, sup=HI), C("Losses", "number of losses", lo=0, hi=12, sup=HI),
       C("Points", "points", unit="points", sup=MOST, fn=lambda r, w: 3 * w["Wins"] + w["Draws"])],
       ["League standings (3 points for a win, 1 for a draw):", "Results table of a local football league:", "Season summary for the league:"],
       [("Played", "games played", lambda w: w["Wins"] + w["Draws"] + w["Losses"], "Wins + Draws + Losses", lambda w: f"{w['Wins']} + {w['Draws']} + {w['Losses']}")], nrow=(4, 10)),
    Dm(("department", "departments"), [C("Department", kind="key", pool=EN_DEPTS), C("Quarter", "quarter", kind="cat", pool=["Q1", "Q2", "Q3"]),
       C("Planned ($)", "planned budget", lo=1000, hi=20000, step=100, unit="dollars", sup=HI),
       C("Actual ($)", "actual spending", unit="dollars", sup=HI, fn=lambda r, w: w["Planned ($)"] + r.randint(-30, 30) * 50)],
       ["Budget versus actual spending by department:", "Departmental budget report:", "Planned and actual costs for each department:"],
       [("Variance", "variance", lambda w: w["Actual ($)"] - w["Planned ($)"], "Actual − Planned", lambda w: f"{w['Actual ($)']} − {w['Planned ($)']}")]),
    Dm(("book", "books"), [C("Title", kind="key", pool=_book_en), C("Genre", "genre", kind="cat", pool=["Mystery", "Science", "History", "Fantasy"]),
       C("Pages", "page count", lo=120, hi=640, unit="pages", sup=LG), C("Year", "publication year", lo=1950, hi=2023, sup=("latest", "earliest"), agg="none"),
       C("Copies", "number of copies", lo=1, hi=12, unit="copies", sup=HI)],
       ["Books on one shelf of a small library:", "Library catalogue extract:", "The table describes several books."],
       [("Total pages", "total pages", lambda w: w["Pages"] * w["Copies"], "Pages × Copies", lambda w: f"{w['Pages']} × {w['Copies']}")]),
    Dm(("employee", "employees"), [C("Employee", kind="key", pool=EN_NAMES), C("Team", "team", kind="cat", pool=["Alpha", "Beta", "Gamma"]),
       C("Age", "age", lo=22, hi=64, unit="years", sup=HI, agg="avg"),
       C("Years", "years of service", unit="years", sup=MOST, fn=lambda r, w: r.randint(0, min(30, w["Age"] - 21))),
       C("Salary ($)", "monthly salary", lo=2500, hi=9000, step=50, unit="dollars", sup=HI)],
       ["Staff list:", "Employee records:", "The table gives basic information about staff members."],
       [("Annual salary", "annual salary", lambda w: 12 * w["Salary ($)"], "12 × Salary", lambda w: f"12 × {w['Salary ($)']}")]),
    Dm(("fruit", "fruits"), [C("Fruit", kind="key", pool=EN_FRUITS), C("Origin", "origin", kind="cat", pool=EN_ORIGINS[:4]),
       C("Price per kg ($)", "price per kg", lo=1, hi=9, step=Fraction(1, 2), dec=2, unit="dollars", sup=HI, agg="avg"), C("Sold (kg)", "amount sold", lo=10, hi=200, unit="kg", sup=LG)],
       ["Market stall sales for one week:", "Fruit sales at a market:", "The table lists prices and weekly sales."],
       [("Revenue", "revenue", lambda w: w["Price per kg ($)"] * w["Sold (kg)"], "Price per kg × Sold", lambda w: f"{_fmt(w['Price per kg ($)'], 2)} × {w['Sold (kg)']}")]),
    Dm(("dish", "dishes"), [C("Dish", kind="key", pool=EN_DISHES), C("Course", "course", kind="cat", pool=["Starter", "Main", "Dessert"]),
       C("Orders", "number of orders", lo=5, hi=90, sup=HI), C("Price ($)", "price", lo=4, hi=30, unit="dollars", sup=HI, agg="avg"),
       C("Rating", "rating", lo=3, hi=5, step=Fraction(1, 10), dec=1, sup=HI, agg="avg")],
       ["Restaurant orders on Saturday:", "Menu statistics for one evening:", "The table summarises dish orders."],
       [("Takings", "takings", lambda w: w["Orders"] * w["Price ($)"], "Orders × Price", lambda w: f"{w['Orders']} × {w['Price ($)']}")]),
    Dm(("page", "pages"), [C("Page", kind="key", pool=EN_PAGES), C("Visits", "number of visits", lo=200, hi=9000, step=10, sup=HI),
       C("Sign-ups", "number of sign-ups", lo=0, hi=150, sup=HI), C("Avg time (s)", "average time on page", lo=10, hi=300, unit="seconds", sup=HI, agg="avg")],
       ["Website analytics for one week:", "Traffic statistics by page:", "The table shows visits and sign-ups for each page."],
       [("Other visits", "visits without a sign-up", lambda w: w["Visits"] - w["Sign-ups"], "Visits − Sign-ups", lambda w: f"{w['Visits']} − {w['Sign-ups']}")]),
    Dm(("month", "months"), [C("Month", kind="key", pool=MONTHS_EN), C("Electricity (kWh)", "electricity use", lo=120, hi=600, unit="kWh", sup=HI),
       C("Water (m³)", "water use", lo=5, hi=30, unit="m³", sup=HI), C("Gas (m³)", "gas use", lo=0, hi=150, unit="m³", sup=HI)],
       ["A household's utility usage:", "Monthly meter readings for one home:", "Utility consumption by month:"], nrow=(4, 12)),
    Dm(("club", "clubs"), [C("Club", kind="key", pool=EN_CLUBS), C("Day", "meeting day", kind="cat", pool=["Monday", "Wednesday", "Friday"]),
       C("Boys", "number of boys", lo=0, hi=25, sup=HI), C("Girls", "number of girls", lo=0, hi=25, sup=HI),
       C("Members", "number of members", sup=HI, fn=lambda r, w: w["Boys"] + w["Girls"])],
       ["School club membership:", "After-school clubs and their members:", "Membership numbers for school clubs:"],
       [("Gap", "difference between girls and boys", lambda w: w["Girls"] - w["Boys"], "Girls − Boys", lambda w: f"{w['Girls']} − {w['Boys']}")]),
    Dm(("runner", "runners"), [C("Runner", kind="key", pool=EN_NAMES), C("Club", "club", kind="cat", pool=["Harriers", "Striders", "Pacers"]),
       C("Distance (km)", "distance", lo=3, hi=25, step=Fraction(1, 2), dec=1, unit="km", sup=("longest", "shortest")),
       C("Runs", "number of runs", lo=1, hi=8, sup=HI), C("Time (min)", "total time", lo=20, hi=180, unit="minutes", sup=("longest", "shortest"))],
       ["Training log for one week:", "Weekly running summary:", "The table records a week of training runs."]),
]

DOM_ZH = [
    Dm(("销售员", "销售员"), [C("销售员", kind="key", pool=ZH_NAMES), C("地区", "地区", kind="cat", pool=["华东", "华南", "华北", "西南", "东北"]),
       C("销量（件）", "销量", lo=10, hi=120, unit="件", sup=ZMOST), C("销售额（元）", "销售额", lo=800, hi=9500, step=10, unit="元", sup=ZHI),
       C("退货（件）", "退货数", lo=0, hi=9, unit="件", sup=ZMOST)],
       ["某销售小组的季度销售数据如下：", "下表是上个月各销售员的业绩：", "销售报表："],
       [("净销量", "净销量", lambda w: w["销量（件）"] - w["退货（件）"], "销量 − 退货", lambda w: f"{w['销量（件）']} − {w['退货（件）']}")], mw="名"),
    Dm(("学生", "学生"), [C("学生", kind="key", pool=ZH_NAMES), C("班级", "班级", kind="cat", pool=["一班", "二班", "三班"]),
       C("语文", "语文成绩", lo=45, hi=100, unit="分", sup=ZHI), C("数学", "数学成绩", lo=45, hi=100, unit="分", sup=ZHI), C("英语", "英语成绩", lo=45, hi=100, unit="分", sup=ZHI)],
       ["期末考试成绩如下：", "下表列出了几名学生三门课的成绩：", "某小组学生的考试成绩："],
       [("总分", "总分", lambda w: w["语文"] + w["数学"] + w["英语"], "语文 + 数学 + 英语", lambda w: f"{w['语文']} + {w['数学']} + {w['英语']}")], mw="名"),
    Dm(("城市", "城市"), [C("城市", kind="key", pool=ZH_CITIES), C("天气", "天气", kind="cat", pool=["晴", "多云", "小雨"]),
       C("最高气温（℃）", "最高气温", lo=8, hi=38, unit="℃", sup=ZHI, agg="avg"), C("最低气温（℃）", "最低气温", unit="℃", sup=ZHI, agg="avg", fn=lambda r, w: w["最高气温（℃）"] - r.randint(3, 14)),
       C("降水量（毫米）", "降水量", lo=0, hi=40, step=Fraction(1, 10), dec=1, unit="毫米", sup=ZHI)],
       ["某日各城市的天气情况：", "下表记录了几个城市同一天的天气：", "城市天气日报："],
       [("温差", "温差", lambda w: w["最高气温（℃）"] - w["最低气温（℃）"], "最高气温 − 最低气温", lambda w: f"{w['最高气温（℃）']} − ({w['最低气温（℃）']})" if w['最低气温（℃）'] < 0 else f"{w['最高气温（℃）']} − {w['最低气温（℃）']}")]),
    Dm(("商品", "商品"), [C("商品", kind="key", pool=ZH_PRODUCTS), C("类别", "类别", kind="cat", pool=["文具", "厨具", "园艺", "玩具", "户外"]),
       C("库存（件）", "库存", lo=0, hi=250, unit="件", sup=ZMOST), C("单价（元）", "单价", lo=2, hi=60, step=Fraction(1, 2), dec=2, unit="元", sup=ZHI, agg="avg")],
       ["某小店的库存清单：", "仓库商品库存表：", "下表列出了各商品的库存和单价。"],
       [("库存金额", "库存金额", lambda w: w["库存（件）"] * w["单价（元）"], "库存 × 单价", lambda w: f"{w['库存（件）']} × {_fmt(w['单价（元）'], 2)}")], mw="种"),
    Dm(("球队", "球队"), [C("球队", kind="key", pool=ZH_TEAMS), C("小组", "小组", kind="cat", pool=["A组", "B组"]), C("胜", "胜场数", lo=0, hi=12, sup=ZMOST),
       C("平", "平局数", lo=0, hi=8, sup=ZMOST), C("负", "负场数", lo=0, hi=12, sup=ZMOST), C("积分", "积分", unit="分", sup=ZHI, fn=lambda r, w: 3 * w["胜"] + w["平"])],
       ["联赛积分榜（胜一场得 3 分，平一场得 1 分）：", "某业余足球联赛的成绩表：", "本赛季各队战绩如下："],
       [("场次", "比赛场次", lambda w: w["胜"] + w["平"] + w["负"], "胜 + 平 + 负", lambda w: f"{w['胜']} + {w['平']} + {w['负']}")], mw="支", nrow=(4, 10)),
    Dm(("部门", "部门"), [C("部门", kind="key", pool=ZH_DEPTS), C("季度", "季度", kind="cat", pool=["一季度", "二季度", "三季度"]),
       C("预算（万元）", "预算", lo=10, hi=200, unit="万元", sup=ZHI), C("实际支出（万元）", "实际支出", unit="万元", sup=ZHI, fn=lambda r, w: w["预算（万元）"] + r.randint(-15, 15))],
       ["各部门预算与实际支出对比：", "部门预算执行情况表：", "下表给出了各部门的预算和实际支出。"],
       [("差额", "差额", lambda w: w["实际支出（万元）"] - w["预算（万元）"], "实际支出 − 预算", lambda w: f"{w['实际支出（万元）']} − {w['预算（万元）']}")]),
    Dm(("图书", "图书"), [C("书名", kind="key", pool=_book_zh), C("类别", "类别", kind="cat", pool=["小说", "历史", "科普", "儿童"]),
       C("页数", "页数", lo=120, hi=640, unit="页", sup=ZMOST), C("出版年份", "出版年份", lo=1950, hi=2023, sup=("最晚", "最早"), agg="none"),
       C("馆藏（本）", "馆藏数量", lo=1, hi=12, unit="本", sup=ZMOST)],
       ["某图书馆一个书架上的图书：", "馆藏图书目录（节选）：", "下表介绍了几本书的基本信息。"],
       [("总页数", "总页数", lambda w: w["页数"] * w["馆藏（本）"], "页数 × 馆藏", lambda w: f"{w['页数']} × {w['馆藏（本）']}")], mw="本"),
    Dm(("员工", "员工"), [C("姓名", kind="key", pool=ZH_NAMES), C("小组", "所在小组", kind="cat", pool=["甲组", "乙组", "丙组"]),
       C("年龄", "年龄", lo=22, hi=60, unit="岁", sup=("最大", "最小"), agg="avg"), C("工龄（年）", "工龄", unit="年", sup=("最长", "最短"), fn=lambda r, w: r.randint(0, min(30, w["年龄"] - 21))),
       C("月薪（元）", "月薪", lo=4000, hi=20000, step=100, unit="元", sup=ZHI)],
       ["员工信息表：", "某公司部分员工的情况：", "下表列出了员工的基本信息。"],
       [("年薪", "年薪", lambda w: 12 * w["月薪（元）"], "12 × 月薪", lambda w: f"12 × {w['月薪（元）']}")], mw="名"),
    Dm(("水果", "水果"), [C("水果", kind="key", pool=ZH_FRUITS), C("产地", "产地", kind="cat", pool=ZH_ORIGINS[:4]),
       C("单价（元/千克）", "单价", lo=2, hi=30, step=Fraction(1, 2), dec=1, unit="元", sup=ZHI, agg="avg"), C("销量（千克）", "销量", lo=10, hi=200, unit="千克", sup=ZMOST)],
       ["某水果摊一周的销售情况：", "市场水果销售记录：", "下表列出了各种水果的价格和周销量。"],
       [("销售额", "销售额", lambda w: w["单价（元/千克）"] * w["销量（千克）"], "单价 × 销量", lambda w: f"{_fmt(w['单价（元/千克）'], 1)} × {w['销量（千克）']}")], mw="种"),
    Dm(("菜品", "菜品"), [C("菜名", kind="key", pool=ZH_DISHES), C("类别", "类别", kind="cat", pool=["凉菜", "热菜", "主食", "汤"]),
       C("点单数", "点单数", lo=5, hi=90, sup=ZMOST), C("单价（元）", "单价", lo=8, hi=88, unit="元", sup=ZHI, agg="avg"), C("评分", "评分", lo=3, hi=5, step=Fraction(1, 10), dec=1, sup=ZHI, agg="avg")],
       ["某餐厅周六的点单统计：", "一晚的菜品销售情况：", "下表汇总了各道菜的点单数据。"],
       [("营业额", "营业额", lambda w: w["点单数"] * w["单价（元）"], "点单数 × 单价", lambda w: f"{w['点单数']} × {w['单价（元）']}")], mw="道"),
    Dm(("月份", "月份"), [C("月份", kind="key", pool=MONTHS_ZH), C("用电量（千瓦时）", "用电量", lo=120, hi=600, unit="千瓦时", sup=ZHI),
       C("用水量（吨）", "用水量", lo=5, hi=30, unit="吨", sup=ZHI), C("燃气（立方米）", "燃气用量", lo=0, hi=150, unit="立方米", sup=ZHI)],
       ["某家庭的水电燃气用量：", "一户人家各月的表读数：", "按月统计的能源消耗如下："]),
    Dm(("社团", "社团"), [C("社团", kind="key", pool=ZH_CLUBS), C("活动日", "活动日", kind="cat", pool=["周一", "周三", "周五"]),
       C("男生", "男生人数", lo=0, hi=25, unit="人", sup=ZMOST), C("女生", "女生人数", lo=0, hi=25, unit="人", sup=ZMOST),
       C("总人数", "总人数", unit="人", sup=ZMOST, fn=lambda r, w: w["男生"] + w["女生"])],
       ["学校社团成员统计：", "课外社团及其成员人数：", "下表是各社团的人数情况。"],
       [("差值", "女生比男生多的人数", lambda w: w["女生"] - w["男生"], "女生 − 男生", lambda w: f"{w['女生']} − {w['男生']}")]),
]


def _fmt(v, dec):
    if dec == 0:
        return str(int(v))
    return f"{float(v):.{dec}f}"


def _jv(v):
    """JSON-ready number for gold cells"""
    v = Fraction(v)
    if v.denominator == 1:
        return int(v)
    return float(fnum(v))


def make_table(r, dom):
    n = r.randint(*dom["nrow"])
    cols = dom["cols"]
    kc = cols[0]
    pool = kc["pool"]
    if callable(pool):
        keys = []
        for _ in range(n * 4):
            k = pool(r)
            if k not in keys:
                keys.append(k)
            if len(keys) == n:
                break
        if len(keys) < n:
            return None
    else:
        if len(pool) < n:
            n = len(pool)
        keys = r.sample(pool, n)
        if pool in (MONTHS_EN, MONTHS_ZH):
            st = r.randint(0, 12 - n)
            keys = pool[st:st + n]
    rows = []
    for k in keys:
        w = {kc["h"]: k}
        for c in cols[1:]:
            if c["fn"]:
                w[c["h"]] = c["fn"](r, w)
            elif c["kind"] == "cat":
                w[c["h"]] = r.choice(c["pool"])
            else:
                st = Fraction(c["step"])
                lo, hi = int(c["lo"] / st), int(c["hi"] / st)
                v = r.randint(lo, hi) * st
                w[c["h"]] = int(v) if v.denominator == 1 else v
        rows.append(w)
    return rows


def _cell(c, v):
    if c["kind"] in ("key", "cat"):
        return str(v)
    return _fmt(v, c["dec"]) if c["dec"] else str(int(v))


def _dw(s):
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)


def render_table(r, z, cols, rows):
    hs = [c["h"] for c in cols]
    cells = [[_cell(c, w[c["h"]]) for c in cols] for w in rows]
    fmt = _wpick(r, [("md", 4), ("csv", 2), ("plain", 2), ("json", 2), ("tsv", 0.6)])
    if fmt == "md":
        al = []
        for c in cols:
            a = r.choice(["---", "---", ":---"]) if c["kind"] in ("key", "cat") else r.choice(["---", "---:", ":---:"])
            al.append(a)
        sp = r.random() < 0.8
        jn_ = " | " if sp else "|"
        out = ["| " + " | ".join(hs) + " |" if sp else "|" + "|".join(hs) + "|", ("| " + " | ".join(al) + " |") if sp else "|" + "|".join(al) + "|"]
        out += [("| " + " | ".join(x) + " |") if sp else "|" + "|".join(x) + "|" for x in cells]
        return "\n".join(out), fmt
    if fmt in ("csv", "tsv"):
        sep = "," if fmt == "csv" else "\t"
        body = "\n".join([sep.join(hs)] + [sep.join(x) for x in cells])
        if fmt == "csv" and r.random() < 0.6:
            return "```csv\n" + body + "\n```", fmt
        return body, fmt
    if fmt == "plain":
        wd = [max(_dw(x[i]) for x in cells + [hs]) for i in range(len(hs))]
        gap = r.choice([2, 3, 4])
        out = []
        for i, x in enumerate([hs] + cells):
            out.append((" " * gap).join(v + " " * (wd[j] - _dw(v)) for j, v in enumerate(x)).rstrip())
            if i == 0 and r.random() < 0.5:
                out.append((" " * gap).join("-" * wd[j] for j in range(len(hs))))
        return "\n".join(out), fmt
    recs = []
    for w in rows:
        d = {}
        for c in cols:
            v = w[c["h"]]
            d[c["h"]] = v if c["kind"] in ("key", "cat") else _jv(v)
        recs.append(d)
    ind = r.choice([None, None, 2, 1])
    if ind is None:
        body = "[\n" + ",\n".join("  " + json.dumps(d, ensure_ascii=False) for d in recs) + "\n]"
    else:
        body = json.dumps(recs, ensure_ascii=False, indent=ind)
    return ("```json\n" + body + "\n```") if r.random() < 0.6 else body, fmt


def tbl_context(r, z, lang_doms):
    dom = r.choice(lang_doms)
    rows = make_table(r, dom)
    if not rows:
        return None
    cols = dom["cols"]
    ncols = [c for c in cols if c["kind"] == "num"]
    ccols = [c for c in cols if c["kind"] == "cat"]
    # sometimes drop optional columns (not key, keep >=3 columns, keep fn-sources)
    shown = list(cols)
    if len(shown) > 3 and r.random() < 0.35:
        drop = r.choice(shown[1:])
        shown = [c for c in shown if c is not drop]
    text, fmt = render_table(r, z, shown, rows)
    cap = r.choice(dom["caps"]) if r.random() < 0.75 else tl(z, r.choice(["Use the table below.", "Data:", "Here is a table:", "Consider the following data."]),
                                                              r.choice(["请看下表。", "数据如下：", "下面是一张表格：", "参考以下数据。"]))
    return dict(dom=dom, rows=rows, cols=shown, ncols=[c for c in shown if c["kind"] == "num"], ccols=[c for c in shown if c["kind"] == "cat"],
                key=cols[0], text=text, fmt=fmt, cap=cap, all_ncols=ncols, all_ccols=ccols)


def tbl_q(r, z, ctx, ask):
    if r.random() < 0.8:
        return ctx["cap"] + "\n\n" + ctx["text"] + "\n\n" + ask
    return ask + "\n\n" + ctx["text"]


def _kv(z, ctx, c, rows=None):
    rows = ctx["rows"] if rows is None else rows
    k = ctx["key"]["h"]
    return (", " if z == "en" else "、").join(f"{w[k]} {_cell(c, w[c['h']])}" for w in rows)


def _ent(z, ctx, pl=False):
    e = ctx["dom"]["ent"]
    return e[1] if pl else e[0]


def _doms(z):
    return DOM_EN if z == "en" else DOM_ZH


def _num(v):
    return fnum(Fraction(v))


def _mw(ctx):
    return ctx["dom"]["mw"]


def _tm(r, z, ctx, task, ask, atype, gold, steps, diff, **kw):
    q = tbl_q(r, z, ctx, ask)
    meta = dict(fmt=ctx["fmt"], n_rows=len(ctx["rows"]))
    return mk(task, "table", z, q, atype, gold, steps, diff, meta=meta, **kw)


LK_EN = ["According to the table, what is the {ph} for {key}?", "Look up {key} in the table. What value is in the \"{h}\" column?",
         "Find the row for {key}. What does it show under \"{h}\"?", "What is the {ph} recorded for {key}?", "From the data, give the {ph} for {key}.",
         "In the table, which value appears in the \"{h}\" column for {key}?", "What does the table list as the {ph} of {key}?"]
LK_ZH = ["根据表格，{key}的{ph}{ask}？", "表中{key}对应的“{h}”{ask}？", "查一下表格：{key}的{ph}{ask}？", "{key}这一行中，“{h}”一列的值{ask}？",
         "请从表中找出{key}的{ph}。", "表格里记录的{key}的{ph}{ask}？", "在这张表里，{key}的“{h}”{ask}？"]


def t_lookup(r, z):
    ctx = tbl_context(r, z, _doms(z))
    if not ctx:
        return None
    w = r.choice(ctx["rows"])
    c = r.choice(ctx["ncols"] + ctx["ccols"])
    key = w[ctx["key"]["h"]]
    isnum = c["kind"] == "num"
    ask = r.choice(LK_EN if z == "en" else LK_ZH).format(ph=c["ph"], h=c["h"], key=key, ask="是多少" if isnum else "是什么")
    cell = _cell(c, w[c["h"]])
    st = [r.choice([tl(z, f"The row for {key} has {c['h']} = {cell}.", f"{key}所在行的“{c['h']}”为 {cell}。"),
                    tl(z, f"Row {key}, column \"{c['h']}\": {cell}.", f"在{key}这一行，“{c['h']}”列是 {cell}。")])]
    if isnum:
        return _tm(r, z, ctx, "table.lookup", ask, "num", _num(w[c["h"]]), st, "easy", unit=c["unit"])
    return _tm(r, z, ctx, "table.lookup", ask, "text", str(w[c["h"]]), st, "easy")


EX_EN = ["Which {ent} has the {sup} {ph}?", "Among all the {ents}, which one has the {sup} {ph}?", "Find the {ent} with the {sup} value in the \"{h}\" column.",
         "Looking at the table, which {ent} records the {sup} {ph}?", "Identify the {ent} whose {ph} is the {sup}.", "Which row has the {sup} {ph}? Name the {ent}."]
EX_ZH = ["哪{mw}{ent}的{ph}{sup}？", "在所有{ent}中，{ph}{sup}的是哪{mw}？", "找出“{h}”一列数值{sup2}的{ent}。", "根据表格，{ph}{sup}的{ent}是哪{mw}？",
         "请指出{ph}{sup}的那{mw}{ent}。", "表中哪一行的{ph}{sup}？请说出对应的{ent}。"]
EX2_EN = ["What is the {ph2} of the {ent} with the {sup} {ph}?", "The {ent} with the {sup} {ph}: what is its {ph2}?", "Find the {ent} that has the {sup} {ph}, then report its {ph2}.",
          "For the {ent} whose {ph} is the {sup}, what is the value in the \"{h2}\" column?", "Give the {ph2} of whichever {ent} has the {sup} {ph}.",
          "Which {ph2} belongs to the {ent} with the {sup} {ph}?"]
EX2_ZH = ["{ph}{sup}的{ent}，其{ph2}{ask}？", "找出{ph}{sup}的{ent}，它的“{h2}”{ask}？", "{ph}{sup}的那{mw}{ent}，对应的{ph2}{ask}？",
          "先找到{ph}{sup}的{ent}，再给出它的{ph2}。", "在{ph}{sup}的{ent}那一行，“{h2}”一列的值{ask}？", "表中{ph}{sup}的{ent}的{ph2}{ask}？"]


def t_extreme(r, z):
    ctx = tbl_context(r, z, _doms(z))
    if not ctx or not ctx["ncols"]:
        return None
    c = r.choice(ctx["ncols"])
    rows, kh = ctx["rows"], ctx["key"]["h"]
    vals = [w[c["h"]] for w in rows]
    mx = r.random() < 0.6
    tgt = max(vals) if mx else min(vals)
    if vals.count(tgt) > 1:
        return None
    best = rows[vals.index(tgt)]
    sup = c["sup"][0 if mx else 1]
    sup2 = tl(z, "", "最大" if mx else "最小")
    st = [r.choice([tl(z, f"{c['h']}: {_kv(z, ctx, c)}.", f"“{c['h']}”一列：{_kv(z, ctx, c)}。"),
                    tl(z, f"Values of {c['ph']}: {_kv(z, ctx, c)}.", f"各{_ent(z, ctx)}的{c['ph']}：{_kv(z, ctx, c)}。")]),
          tl(z, f"The {'largest' if mx else 'smallest'} is {_cell(c, tgt)}, for {best[kh]}.", f"{'最大' if mx else '最小'}值是 {_cell(c, tgt)}，对应{best[kh]}。")]
    others = [c2 for c2 in ctx["ncols"] + ctx["ccols"] if c2 is not c]
    if others and r.random() < 0.35:
        c2 = r.choice(others)
        ask = r.choice(EX2_EN if z == "en" else EX2_ZH).format(ent=_ent(z, ctx), ph=c["ph"], sup=sup, ph2=c2["ph"], h2=c2["h"], mw=_mw(ctx),
                                                              ask="是多少" if c2["kind"] == "num" else "是什么")
        st.append(tl(z, f"The {c2['h']} of {best[kh]} is {_cell(c2, best[c2['h']])}.", f"{best[kh]}的“{c2['h']}”是 {_cell(c2, best[c2['h']])}。"))
        if c2["kind"] == "num":
            return _tm(r, z, ctx, "table.extreme", ask, "num", _num(best[c2["h"]]), st, "hard", unit=c2["unit"])
        return _tm(r, z, ctx, "table.extreme", ask, "text", str(best[c2["h"]]), st, "hard")
    ask = r.choice(EX_EN if z == "en" else EX_ZH).format(ent=_ent(z, ctx), ents=_ent(z, ctx, True), ph=c["ph"], h=c["h"], sup=sup, sup2=sup2, mw=_mw(ctx))
    return _tm(r, z, ctx, "table.extreme", ask, "text", str(best[kh]), st, "medium")


AG_EN = {"sum": ["What is the total {ph} across all {ents} in the table?", "Add up the \"{h}\" column. What is the total?", "What is the combined {ph} of all the {ents} listed?",
                 "Sum the {ph} over every row of the table.", "How much is the {ph} in total for the {ents} shown?", "Compute the sum of the values in the \"{h}\" column."],
         "avg": ["What is the average {ph} of the {ents} in the table?", "Compute the mean of the \"{h}\" column.", "On average, what is the {ph} per {ent}?",
                 "What is the mean {ph} across all rows?", "Find the average value in the \"{h}\" column.", "Calculate the arithmetic mean of the {ph} values."],
         "diff": ["How much higher is the {ph} of {a} than that of {b}?", "What is the difference between the {ph} of {a} and the {ph} of {b}?", "By how much does {a} exceed {b} in {ph}?",
                  "Compare {a} and {b}: what is the gap in {ph}?", "Subtract the {ph} of {b} from the {ph} of {a}. What is the result?", "How far apart are {a} and {b} in terms of {ph}?"],
         "catsum": ["What is the total {ph} of the {ents} whose {cph} is {cv}?", "Add up the {ph} for all rows with {ch} = {cv}.", "For the {ents} in {ch} {cv}, what is the combined {ph}?",
                    "Considering only rows where \"{ch}\" is {cv}, what is the sum of \"{h}\"?", "How much {ph} do the {ents} with {cph} {cv} have altogether?",
                    "Restrict the table to {ch} {cv}. What is the total {ph}?"]}
AG_ZH = {"sum": ["表中所有{ent}的{ph}合计是多少？", "把“{h}”这一列加起来，总和是多少？", "所列{ent}的{ph}总共是多少？", "请计算全表{ph}的总和。",
                 "表中{ent}的{ph}一共有多少？", "“{h}”一列所有数值之和是多少？"],
         "avg": ["表中{ent}的平均{ph}是多少？", "求“{h}”这一列的平均值。", "平均每{mw}{ent}的{ph}是多少？", "所有行的{ph}平均是多少？", "“{h}”一列的平均数是多少？",
                 "请计算{ph}的算术平均值。"],
         "diff": ["{a}的{ph}比{b}高多少？", "{a}与{b}的{ph}相差多少？", "在{ph}上，{a}比{b}多出多少？", "比较{a}和{b}：两者的{ph}差是多少？",
                  "用{a}的{ph}减去{b}的{ph}，结果是多少？", "{a}和{b}的{ph}之差是多少？"],
         "catsum": ["{cph}为{cv}的{ent}，{ph}合计是多少？", "把“{ch}”为{cv}的各行的{ph}加起来是多少？", "{ch}为{cv}的{ent}的{ph}总和是多少？",
                    "只看“{ch}”是{cv}的行，“{h}”一列的和是多少？", "{cph}是{cv}的{ent}一共有多少{ph}？", "请计算{ch}为{cv}的所有{ent}的{ph}之和。"]}


def _sumexpr(c, rows):
    return " + ".join(_cell(c, w[c["h"]]) if w[c["h"]] >= 0 else f"({_cell(c, w[c['h']])})" for w in rows)


def t_aggregate(r, z):
    ctx = tbl_context(r, z, _doms(z))
    if not ctx:
        return None
    k = _wpick(r, [("sum", 1), ("avg", 1.2), ("diff", 1), ("catsum", 0.8)])
    ok = [c for c in ctx["ncols"] if c["agg"] == "sum"] if k in ("sum", "catsum") else [c for c in ctx["ncols"] if c["agg"] != "none"]
    if not ok:
        return None
    c = r.choice(ok)
    rows, kh = ctx["rows"], ctx["key"]["h"]
    F_ = AG_EN if z == "en" else AG_ZH
    fm = dict(ph=c["ph"], h=c["h"], ent=_ent(z, ctx), ents=_ent(z, ctx, True), mw=_mw(ctx))
    if k in ("sum", "avg"):
        tot = sum(Fraction(w[c["h"]]) for w in rows)
        st = [tl(z, f"{c['h']} values: {_sumexpr(c, rows)} = {_num(tot)}.", f"“{c['h']}”各值：{_sumexpr(c, rows)} = {_num(tot)}。")]
        if k == "sum":
            return _tm(r, z, ctx, "table.aggregate", r.choice(F_["sum"]).format(**fm), "num", _num(tot), st, "medium", unit=c["unit"])
        avg = fnum(tot / len(rows))
        if avg is None:
            return None
        st.append(tl(z, f"Average = {_num(tot)} / {len(rows)} = {avg}.", f"平均值 = {_num(tot)} / {len(rows)} = {avg}。"))
        return _tm(r, z, ctx, "table.aggregate", r.choice(F_["avg"]).format(**fm), "num", avg, st, "medium", unit=c["unit"])
    if k == "diff":
        a, b = r.sample(rows, 2)
        if a[c["h"]] == b[c["h"]]:
            return None
        if a[c["h"]] < b[c["h"]]:
            a, b = b, a
        d = Fraction(a[c["h"]]) - Fraction(b[c["h"]])
        fm.update(a=a[kh], b=b[kh])
        st = [tl(z, f"{a[kh]}: {_cell(c, a[c['h']])}; {b[kh]}: {_cell(c, b[c['h']])}.", f"{a[kh]}：{_cell(c, a[c['h']])}；{b[kh]}：{_cell(c, b[c['h']])}。"),
              tl(z, f"Difference: {_cell(c, a[c['h']])} − {_cell(c, b[c['h']]) if b[c['h']] >= 0 else '(' + _cell(c, b[c['h']]) + ')'} = {_num(d)}.",
                 f"差值：{_cell(c, a[c['h']])} − {_cell(c, b[c['h']]) if b[c['h']] >= 0 else '(' + _cell(c, b[c['h']]) + ')'} = {_num(d)}。")]
        return _tm(r, z, ctx, "table.aggregate", r.choice(F_["diff"]).format(**fm), "num", _num(d), st, "easy" if len(rows) <= 6 else "medium", unit=c["unit"])
    if not ctx["ccols"]:
        return None
    cc = r.choice(ctx["ccols"])
    cv = r.choice(rows)[cc["h"]]
    sel = [w for w in rows if w[cc["h"]] == cv]
    if len(sel) < 2 or len(sel) == len(rows):
        return None
    tot = sum(Fraction(w[c["h"]]) for w in sel)
    fm.update(ch=cc["h"], cph=cc["ph"], cv=cv)
    st = [tl(z, f"Rows with {cc['h']} = {cv}: {_kv(z, ctx, c, sel)}.", f"“{cc['h']}”为{cv}的行：{_kv(z, ctx, c, sel)}。"),
          tl(z, f"Sum: {_sumexpr(c, sel)} = {_num(tot)}.", f"求和：{_sumexpr(c, sel)} = {_num(tot)}。")]
    return _tm(r, z, ctx, "table.aggregate", r.choice(F_["catsum"]).format(**fm), "num", _num(tot), st, "hard", unit=c["unit"])


def _cond_tbl(r, z, ctx, allow_combo=True):
    """returns (text_en_or_zh, predicate, short description for steps, columns used)"""
    rows = ctx["rows"]
    parts = []
    use_cat = ctx["ccols"] and r.random() < 0.35
    use_num = (not use_cat) or (allow_combo and r.random() < 0.4)
    if use_num and ctx["ncols"]:
        c = r.choice(ctx["ncols"])
        vals = sorted(set(w[c["h"]] for w in rows))
        t = r.choice(vals)
        if r.random() < 0.5 and len(vals) > 1:
            i = r.randrange(len(vals) - 1)
            a, b = vals[i], vals[i + 1]
            st = Fraction(c["step"])
            for u in (st * 100, st * 50, st * 10, st * 5, st * 2, st):
                lo_ = (Fraction(a) // u + 1) * u
                if lo_ < b:
                    t = lo_
                    break
            t = int(t) if Fraction(t).denominator == 1 else t
        op = r.choice([">", "<", ">=", "<="])
        en = {">": f"{c['ph']} above {_fmt(t, c['dec'])}", "<": f"{c['ph']} below {_fmt(t, c['dec'])}",
              ">=": f"{c['ph']} of at least {_fmt(t, c['dec'])}", "<=": f"{c['ph']} of at most {_fmt(t, c['dec'])}"}[op]
        zh = {">": f"{c['ph']}高于{_fmt(t, c['dec'])}", "<": f"{c['ph']}低于{_fmt(t, c['dec'])}", ">=": f"{c['ph']}不低于{_fmt(t, c['dec'])}",
              "<=": f"{c['ph']}不高于{_fmt(t, c['dec'])}"}[op]
        f = {">": lambda w, h=c["h"], t=t: w[h] > t, "<": lambda w, h=c["h"], t=t: w[h] < t, ">=": lambda w, h=c["h"], t=t: w[h] >= t,
             "<=": lambda w, h=c["h"], t=t: w[h] <= t}[op]
        parts.append((tl(z, en, zh), f, c, f"{c['h']} {op} {_fmt(t, c['dec'])}"))
    if use_cat and ctx["ccols"]:
        c = r.choice(ctx["ccols"])
        v = r.choice(rows)[c["h"]]
        parts.append((tl(z, f"\"{v}\" as their {c['ph']}", f"{c['ph']}为{v}"), (lambda w, h=c["h"], v=v: w[h] == v), c, f"{c['h']} = {v}"))
    if not parts:
        return None
    txt = tl(z, " and ", "且").join(p[0] for p in parts)
    return txt, (lambda w: all(p[1](w) for p in parts)), " and ".join(p[3] for p in parts) if z == "en" else "且".join(p[3] for p in parts), [p[2] for p in parts]


CT_EN = ["How many {ents} have {cond}?", "Count the {ents} in the table with {cond}.", "How many rows describe {ents} with {cond}?",
         "In the table, how many {ents} have {cond}?", "What is the number of {ents} with {cond}?", "Count how many {ents} meet this condition: {cond}."]
CT_ZH = ["{cond}的{ent}有几{mw}？", "表中有多少{mw}{ent}{cond}？", "统计{cond}的{ent}的个数。", "满足“{cond}”的行共有几行？", "共有几{mw}{ent}{cond}？",
         "请数一数{cond}的{ent}有多少{mw}。"]


def t_count(r, z):
    ctx = tbl_context(r, z, _doms(z))
    if not ctx:
        return None
    cd = _cond_tbl(r, z, ctx)
    if not cd:
        return None
    txt, pred, short, used = cd
    rows, kh = ctx["rows"], ctx["key"]["h"]
    sel = [w for w in rows if pred(w)]
    if len(sel) == len(rows) or (not sel and r.random() < 0.85):
        return None
    ask = r.choice(CT_EN if z == "en" else CT_ZH).format(ents=_ent(z, ctx, True), ent=_ent(z, ctx), cond=txt, mw=_mw(ctx))
    if sel:
        desc = (", " if z == "en" else "、").join(f"{w[kh]} (" + ", ".join(_cell(c, w[c["h"]]) for c in used) + ")" if z == "en" else
                                                  f"{w[kh]}（" + "，".join(_cell(c, w[c["h"]]) for c in used) + "）" for w in sel)
        st = [tl(z, f"Rows with {short}: {desc}.", f"满足 {short} 的行：{desc}。"), tl(z, f"That is {len(sel)} {_ent(z, ctx, len(sel) != 1)}.", f"共 {len(sel)} {_mw(ctx)}。")]
    else:
        st = [tl(z, f"No row satisfies {short}.", f"没有任何一行满足 {short}。")]
    diff = "easy" if len(used) == 1 and len(rows) <= 6 else ("hard" if len(used) > 1 else "medium")
    return _tm(r, z, ctx, "table.count", ask, "num", str(len(sel)), st, diff)


PC_EN = ["What percentage of the total {ph} comes from {key}?", "{key} accounts for what percent of all the {ph} in the table?",
         "What share of the combined {ph} belongs to {key}, as a percentage?", "Express the {ph} of {key} as a percentage of the column total.",
         "Out of the total {ph}, what percent is contributed by {key}?", "What fraction of the overall {ph}, in percent, belongs to {key}?"]
PC_EN_R = [" Round to one decimal place.", " (Round to 1 decimal place.)", " Round the percentage to one decimal.", " Use one decimal place."]
PC_ZH = ["{key}的{ph}占全部{ph}的百分之几？", "{key}的{ph}在总{ph}中所占的百分比是多少？", "全表{ph}合计中，{key}占百分之多少？",
         "把{key}的{ph}表示为该列总和的百分比。", "{key}贡献了总{ph}的百分之几？", "按{ph}计算，{key}的占比是百分之多少？"]
PC_ZH_R = ["（保留一位小数）", "结果保留一位小数。", "（四舍五入到一位小数）", "请保留一位小数。"]


def t_percent(r, z):
    ctx = tbl_context(r, z, _doms(z))
    if not ctx:
        return None
    ok = [c for c in ctx["ncols"] if c["agg"] == "sum" and all(w[c["h"]] >= 0 for w in ctx["rows"])]
    if not ok:
        return None
    c = r.choice(ok)
    rows, kh = ctx["rows"], ctx["key"]["h"]
    w = r.choice(rows)
    tot = sum(Fraction(x[c["h"]]) for x in rows)
    if tot == 0 or w[c["h"]] == 0:
        return None
    pc = Fraction(w[c["h"]]) * 100 / tot
    g = round_half_up(pc, 1)
    if g is None:
        return None
    exact = fnum(pc) is not None and (pc * 10).denominator == 1
    ask = r.choice(PC_EN if z == "en" else PC_ZH).format(ph=c["ph"], key=w[kh]) + r.choice(PC_EN_R if z == "en" else PC_ZH_R)
    st = [tl(z, f"Total {c['ph']} = {_sumexpr(c, rows)} = {_num(tot)}.", f"{c['ph']}总和 = {_sumexpr(c, rows)} = {_num(tot)}。"),
          tl(z, f"{_cell(c, w[c['h']])} / {_num(tot)} × 100 {'=' if exact else '≈'} {g if exact else f'{float(pc):.3f}'}%" + ("" if exact else f", which rounds to {g}%") + ".",
             f"{_cell(c, w[c['h']])} / {_num(tot)} × 100 {'=' if exact else '≈'} {g if exact else f'{float(pc):.3f}'}%" + ("" if exact else f"，四舍五入为 {g}%") + "。")]
    return _tm(r, z, ctx, "table.percent", ask, "num", g, st, "hard", unit="%")


TK_EN = {"desc": ["List the top {k} {ents} by {ph}, from highest to lowest.", "Which {k} {ents} have the highest {ph}? Order them from highest down.",
                  "Rank the {ents} by {ph} in descending order and give the first {k}.", "Name the {k} {ents} with the greatest {ph}, largest first.",
                  "Sort the table by \"{h}\" from largest to smallest. Which {ents} occupy the first {k} places?", "Give the {k} leading {ents} in terms of {ph}, in descending order."],
         "asc": ["List the {k} {ents} with the lowest {ph}, from lowest upward.", "Which {k} {ents} have the smallest {ph}? Order them from smallest up.",
                 "Rank the {ents} by {ph} in ascending order and give the first {k}.", "Name the bottom {k} {ents} by {ph}, smallest first.",
                 "Sort the table by \"{h}\" from smallest to largest. Which {ents} occupy the first {k} places?", "Give the {k} {ents} with the least {ph}, in ascending order."]}
TK_ZH = {"desc": ["按{ph}从高到低，列出排名前{k}的{ent}。", "{ph}最高的{k}{mw}{ent}是哪些？按从高到低排列。", "把{ent}按{ph}降序排列，前{k}名依次是谁？",
                  "请按“{h}”从大到小排序，给出前{k}{mw}{ent}。", "{ph}排在前{k}位的{ent}依次是哪些（从高到低）？", "列出{ph}最高的{k}{mw}{ent}，按降序排列。"],
         "asc": ["按{ph}从低到高，列出排名前{k}的{ent}。", "{ph}最低的{k}{mw}{ent}是哪些？按从低到高排列。", "把{ent}按{ph}升序排列，前{k}名依次是谁？",
                 "请按“{h}”从小到大排序，给出前{k}{mw}{ent}。", "{ph}最低的{k}{mw}{ent}依次是哪些（从低到高）？", "列出{ph}最低的{k}{mw}{ent}，按升序排列。"]}


def t_topk(r, z):
    ctx = tbl_context(r, z, _doms(z))
    if not ctx or not ctx["ncols"]:
        return None
    c = r.choice(ctx["ncols"])
    rows, kh = ctx["rows"], ctx["key"]["h"]
    k = r.randint(2, min(4, len(rows) - 2))
    desc = r.random() < 0.6
    srt = sorted(rows, key=lambda w: w[c["h"]], reverse=desc)
    top = [w[c["h"]] for w in srt[:k + 1]]
    if len(set(top)) < len(top):
        return None
    gold = [str(w[kh]) for w in srt[:k]]
    ask = r.choice((TK_EN if z == "en" else TK_ZH)["desc" if desc else "asc"]).format(k=k, ents=_ent(z, ctx, True), ent=_ent(z, ctx), ph=c["ph"], h=c["h"], mw=_mw(ctx))
    st = [tl(z, f"Sorted by {c['h']} ({'descending' if desc else 'ascending'}): {_kv(z, ctx, c, srt[:min(len(srt), k + 3)])}{', and so on' if len(srt) > k + 3 else ''}.",
             f"按“{c['h']}”{'降序' if desc else '升序'}：{_kv(z, ctx, c, srt[:min(len(srt), k + 3)])}{' 等' if len(srt) > k + 3 else ''}。"),
          tl(z, f"The first {k}: {', '.join(gold)}.", f"前 {k} 名：{'、'.join(gold)}。")]
    return _tm(r, z, ctx, "table.topk", ask, "list", gold, st, "medium", list_ordered=True)


FT_EN = ["Which rows have {cond}? Show only the columns {cols}, keeping the original row order.", "Filter the table to the {ents} with {cond}, keeping just the columns {cols}.",
         "Extract every row where the {ent} has {cond}. Include the columns {cols}, in the original order.", "Select the {ents} with {cond} and list their {cols}.",
         "Keep only the rows with {cond}; drop all columns except {cols}.", "Produce a smaller table of the {ents} that have {cond}, with columns {cols} and rows in table order."]
FT_ZH = ["筛选出{cond}的行，只保留{cols}这几列，并保持原有顺序。", "把{cond}的{ent}找出来，列出对应的{cols}。", "从表中提取所有{cond}的行，只要{cols}列，按原表顺序排列。",
         "只保留{cond}的{ent}，并删去{cols}以外的列。", "请列出{cond}的{ent}，包含{cols}这几列（顺序与原表一致）。", "给出由{cond}的{ent}组成的子表，列为{cols}。"]


def t_filter(r, z):
    ctx = tbl_context(r, z, _doms(z))
    if not ctx:
        return None
    cd = _cond_tbl(r, z, ctx)
    if not cd:
        return None
    txt, pred, short, used = cd
    rows, kh = ctx["rows"], ctx["key"]
    sel = [w for w in rows if pred(w)]
    if not sel or len(sel) == len(rows) or len(sel) > 6:
        return None
    cols = [kh] + [c for c in ctx["cols"][1:] if c in used]
    extra = [c for c in ctx["cols"][1:] if c not in cols]
    if extra and (len(cols) < 2 or r.random() < 0.4):
        cols.append(r.choice(extra))
    cols = [c for c in ctx["cols"] if c in cols]
    names = (", " if z == "en" else "、").join((f"\"{c['h']}\"" if z == "en" else f"“{c['h']}”") for c in cols)
    ask = r.choice(FT_EN if z == "en" else FT_ZH).format(cond=txt, cols=names, ents=_ent(z, ctx, True), ent=_ent(z, ctx))
    gold = {"columns": [c["h"] for c in cols], "rows": [[(str(w[c["h"]]) if c["kind"] != "num" else _jv(w[c["h"]])) for c in cols] for w in sel]}
    st = [tl(z, f"Rows with {short}: " + ", ".join(str(w[kh["h"]]) for w in sel) + ".", f"满足 {short} 的行：" + "、".join(str(w[kh["h"]]) for w in sel) + "。"),
          tl(z, f"Keep {len(sel)} row{'s' if len(sel) > 1 else ''} with the columns {names}.", f"保留这 {len(sel)} 行及{names}列。")]
    return _tm(r, z, ctx, "table.filter", ask, "table", gold, st, "hard" if len(used) > 1 else "medium")


DV_EN = ["Compute the {dph} for each {ent}, where {dh} = {formula}.", "Add a column \"{dh}\" defined as {formula}. What is its value for every {ent}?",
         "For every {ent}, calculate {formula} (call it {dh}).", "Using {dh} = {formula}, work out the {dph} of each {ent} in the table.",
         "Derive a new column, {dh} = {formula}, for all rows.", "What is the {dph} ({formula}) of each {ent}?"]
DV_ZH = ["按“{dh} = {formula}”计算每{mw}{ent}的{dph}。", "新增一列“{dh}”，定义为 {formula}。每{mw}{ent}的值分别是多少？", "对每{mw}{ent}计算 {formula}（记为{dh}）。",
         "用公式 {dh} = {formula}，求出表中各{ent}的{dph}。", "为所有行增加一列：{dh} = {formula}。", "每{mw}{ent}的{dph}（{formula}）分别是多少？"]


def t_derived(r, z):
    doms = [d for d in _doms(z) if d["derived"]]
    ctx = tbl_context(r, z, doms)
    if not ctx or len(ctx["cols"]) != len(ctx["dom"]["cols"]) or len(ctx["rows"]) > 8:
        return None
    dh, dph, f, formula, show = r.choice(ctx["dom"]["derived"])
    rows, kh = ctx["rows"], ctx["key"]["h"]
    vals = [Fraction(f(w)) for w in rows]
    if any(fnum(v) is None for v in vals):
        return None
    ask = r.choice(DV_EN if z == "en" else DV_ZH).format(dph=dph, dh=dh, formula=formula, ent=_ent(z, ctx), mw=_mw(ctx))
    items = [f"{w[kh]}: {show(w)} = {fnum(v)}" if z == "en" else f"{w[kh]}：{show(w)} = {fnum(v)}" for w, v in zip(rows, vals)]
    per = 3 if len(items) > 4 else 2
    st = [("; " if z == "en" else "；").join(items[i:i + per]) + ("." if z == "en" else "。") for i in range(0, len(items), per)]
    if r.random() < 0.6:
        gold = {"columns": [kh, dh], "rows": [[str(w[kh]), _jv(v)] for w, v in zip(rows, vals)]}
        return _tm(r, z, ctx, "table.derived", ask, "table", gold, st, "hard")
    gold = {str(w[kh]): _jv(v) for w, v in zip(rows, vals)}
    return _tm(r, z, ctx, "table.derived", ask, "json", gold, st, "hard")


GB_EN = ["What is the total {ph} for each {cph}?", "Group the rows by {ch} and sum the {ph} in each group.", "Break down the total {ph} by {cph}.",
         "For each value of \"{ch}\", add up the \"{h}\" column.", "Give the sum of {ph} per {cph}.", "Within each {cph}, what is the total {ph}?"]
GB_ZH = ["按{ch}分组，分别计算{ph}的总和。", "每个{cph}的{ph}合计是多少？", "把各行按“{ch}”归类，求每一类的“{h}”之和。", "请按{cph}汇总{ph}。",
         "不同{cph}的{ph}总数分别是多少？", "以“{ch}”为分组依据，统计各组{ph}的合计。"]


def t_groupby(r, z):
    ctx = tbl_context(r, z, _doms(z))
    if not ctx or not ctx["ccols"]:
        return None
    ok = [c for c in ctx["ncols"] if c["agg"] == "sum"]
    if not ok:
        return None
    c, cc = r.choice(ok), r.choice(ctx["ccols"])
    rows = ctx["rows"]
    groups = {}
    for w in rows:
        groups.setdefault(w[cc["h"]], []).append(w)
    if len(groups) < 2 or len(groups) > 5:
        return None
    gold = {str(g): _jv(sum(Fraction(w[c["h"]]) for w in ws)) for g, ws in groups.items()}
    ask = r.choice(GB_EN if z == "en" else GB_ZH).format(ph=c["ph"], h=c["h"], ch=cc["h"], cph=cc["ph"])
    st = [(tl(z, f"{g}: {_sumexpr(c, ws)} = {_num(sum(Fraction(w[c['h']]) for w in ws))}.", f"{g}：{_sumexpr(c, ws)} = {_num(sum(Fraction(w[c['h']]) for w in ws))}。")
           if len(ws) > 1 else tl(z, f"{g}: only {ws[0][ctx['key']['h']]}, {_cell(c, ws[0][c['h']])}.", f"{g}：只有{ws[0][ctx['key']['h']]}，{_cell(c, ws[0][c['h']])}。"))
          for g, ws in groups.items()]
    return _tm(r, z, ctx, "table.groupby", ask, "json", gold, st, "hard")


# ---------------------------------------------------------------- timetable
EN_STATIONS = ["Northport", "Easton", "Westfield", "Southbay", "Kingsbridge", "Millford", "Ashby", "Brookside", "Fairview", "Glenwood",
               "Harlow", "Lakeview", "Riverton", "Stonehill", "Oakdale", "Pinecrest", "Redcliff", "Elmstead"]
ZH_STATIONS = ["北京南", "上海虹桥", "南京南", "杭州东", "武汉", "长沙南", "广州南", "深圳北", "郑州东", "西安北", "成都东", "重庆北", "合肥南",
               "济南西", "天津南", "苏州北", "宁波", "厦门北", "福州南", "南昌西"]


def _hm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


TT_EN = {"dur": ["How many minutes does train {t} take from departure to arrival?", "What is the journey time of train {t}, in minutes?", "How long, in minutes, is the trip on train {t}?",
                 "Train {t} departs and arrives at the times shown. How many minutes is it on the way?", "Compute the travel time of train {t} in minutes.",
                 "For train {t}, how many minutes pass between departure and arrival?"],
         "longest": ["Which train has the longest journey time?", "Which train spends the most time travelling?", "Of all the trains listed, which one takes the longest?",
                     "Find the train with the longest trip from departure to arrival.", "Which service has the greatest travel time?", "Identify the slowest journey in the timetable: which train is it?"],
         "before": ["How many trains depart before {hm}?", "Count the trains that leave earlier than {hm}.", "How many departures are there before {hm}?",
                    "If you arrive at the station at {hm}, how many trains have already left?", "How many of the listed trains leave the station before {hm}?",
                    "Before {hm}, how many trains have departed?"],
         "first": ["Which train arrives first?", "Which train reaches its destination earliest?", "Of the trains listed, which has the earliest arrival time?",
                   "Find the train with the earliest arrival.", "Which service arrives before all the others?", "Looking at the arrival times, which train is the first to arrive?"]}
TT_ZH = {"dur": ["{t}次列车从发车到到达一共需要多少分钟？", "{t}次列车的运行时间是多少分钟？", "乘坐{t}次列车全程要多少分钟？", "{t}次列车在途中运行了多少分钟？",
                 "请计算{t}次列车的旅行时间（分钟）。", "{t}次列车发车到到站之间相隔多少分钟？"],
         "longest": ["哪趟列车的运行时间最长？", "表中哪一趟车在路上花的时间最多？", "所列车次中，哪一趟全程用时最长？", "找出从发车到到站耗时最长的列车。",
                     "运行时间最长的是哪个车次？", "哪趟车的旅途最久？"],
         "before": ["{hm}之前发车的列车有几趟？", "统计早于{hm}发车的车次数量。", "在{hm}以前出发的列车共有多少趟？", "如果{hm}到达车站，已经开走了几趟车？",
                    "表中有多少趟列车在{hm}之前发车？", "{hm}前一共发出了几趟列车？"],
         "first": ["哪趟列车最早到达？", "哪个车次最先到达终点？", "所列列车中，到达时间最早的是哪一趟？", "找出到站时间最早的列车。", "哪趟车比其他车都先到？", "按到达时间看，最先到站的是哪个车次？"]}


def t_timetable(r, z):
    n = r.randint(4, 9)
    if z == "en":
        codes = set()
        while len(codes) < n:
            codes.add(r.choice(["IC", "EX", "R", "S", "T"]) + " " + str(r.randint(100, 999)))
        sts = EN_STATIONS
        hs = r.choice([["Train", "From", "To", "Departs", "Arrives"], ["Train", "Origin", "Destination", "Dep.", "Arr."]])
    else:
        codes = set()
        while len(codes) < n:
            codes.add(r.choice(["G", "D", "C", "K", "Z", "T"]) + str(r.randint(1, 9999)))
        sts = ZH_STATIONS
        hs = r.choice([["车次", "始发站", "终点站", "发车时间", "到达时间"], ["车次", "出发站", "到达站", "开车", "到站"]])
    codes = list(codes)
    r.shuffle(codes)
    rows = []
    for c in codes:
        a, b = r.sample(sts, 2)
        dep = r.randint(5 * 12, 20 * 12) * 5
        dur = r.randint(4, 72) * 5
        if dep + dur >= 24 * 60:
            return None
        rows.append(dict(code=c, a=a, b=b, dep=dep, arr=dep + dur, dur=dur))
    if r.random() < 0.6:
        rows.sort(key=lambda w: w["dep"])
    cols = [C(hs[0], kind="key"), C(hs[1], kind="cat"), C(hs[2], kind="cat"), C(hs[3], kind="cat"), C(hs[4], kind="cat")]
    trows = [{hs[0]: w["code"], hs[1]: w["a"], hs[2]: w["b"], hs[3]: _hm(w["dep"]), hs[4]: _hm(w["arr"])} for w in rows]
    text, fmt = render_table(r, z, cols, trows)
    cap = r.choice(tl(z, ["Departures board for this morning:", "Train timetable (all times same day):", "Today's train services:", "Timetable:"],
                      ["今日列车时刻表：", "车站发车信息（均为当日时间）：", "以下是部分列车的时刻：", "列车时刻表："]))
    k = _wpick(r, [("dur", 1.4), ("longest", 1), ("before", 1), ("first", 0.8)])
    F_ = (TT_EN if z == "en" else TT_ZH)[k]
    if k == "dur":
        w = r.choice(rows)
        ask = r.choice(F_).format(t=w["code"])
        st = [tl(z, f"{w['code']} departs {_hm(w['dep'])} and arrives {_hm(w['arr'])}.", f"{w['code']} {_hm(w['dep'])} 发车，{_hm(w['arr'])} 到达。"),
              tl(z, f"{_hm(w['arr'])} − {_hm(w['dep'])} = " + (f"{w['dur'] // 60} h {w['dur'] % 60} min = " if w['dur'] >= 60 else "") + f"{w['dur']} minutes.",
                 f"{_hm(w['arr'])} − {_hm(w['dep'])} = " + (f"{w['dur'] // 60} 小时 {w['dur'] % 60} 分 = " if w['dur'] >= 60 else "") + f"{w['dur']} 分钟。")]
        atype, gold, unit, diff = "num", str(w["dur"]), tl(z, "minutes", "分钟"), "medium"
    elif k == "longest":
        ds = [w["dur"] for w in rows]
        if ds.count(max(ds)) > 1:
            return None
        w = rows[ds.index(max(ds))]
        ask = r.choice(F_)
        st = [tl(z, "Journey times: " + ", ".join(f"{x['code']} {x['dur']} min" for x in rows) + ".", "各车次运行时间：" + "、".join(f"{x['code']} {x['dur']} 分钟" for x in rows) + "。"),
              tl(z, f"The longest is {w['code']} ({w['dur']} minutes).", f"最长的是 {w['code']}（{w['dur']} 分钟）。")]
        atype, gold, unit, diff = "text", w["code"], None, "hard"
    elif k == "before":
        t = r.choice(rows)["dep"] + r.choice([0, 5, -5, 10])
        sel = [w for w in rows if w["dep"] < t]
        if not sel or len(sel) == len(rows):
            return None
        ask = r.choice(F_).format(hm=_hm(t))
        st = [tl(z, f"Departures before {_hm(t)}: " + ", ".join(f"{w['code']} ({_hm(w['dep'])})" for w in sel) + ".", f"{_hm(t)} 之前发车的：" + "、".join(f"{w['code']}（{_hm(w['dep'])}）" for w in sel) + "。"),
              tl(z, f"That is {len(sel)} train{'s' if len(sel) > 1 else ''}.", f"共 {len(sel)} 趟。")]
        atype, gold, unit, diff = "num", str(len(sel)), None, "medium"
    else:
        ar = [w["arr"] for w in rows]
        if ar.count(min(ar)) > 1:
            return None
        w = rows[ar.index(min(ar))]
        ask = r.choice(F_)
        st = [tl(z, "Arrival times: " + ", ".join(f"{x['code']} {_hm(x['arr'])}" for x in rows) + ".", "各车次到达时间：" + "、".join(f"{x['code']} {_hm(x['arr'])}" for x in rows) + "。"),
              tl(z, f"The earliest arrival is {w['code']} at {_hm(w['arr'])}.", f"最早到达的是 {w['code']}（{_hm(w['arr'])}）。")]
        atype, gold, unit, diff = "text", w["code"], None, "medium"
    q = cap + "\n\n" + text + "\n\n" + ask if r.random() < 0.8 else ask + "\n\n" + text
    return mk("table.timetable", "table", z, q, atype, gold, st, diff, unit=unit, meta=dict(fmt=fmt, n_rows=n))


# ======================================================================================================================
# string family: sentence pools (hand-written, neutral everyday content) + small grammars
# ======================================================================================================================
EN_SENT = """The bakery on the corner opens at six every morning.
Water boils at a lower temperature on high mountains.
We packed sandwiches and fruit for the long train ride.
My sister planted tomatoes and basil in the back garden.
The museum offers free entry on the first Sunday of each month.
Bees visit thousands of flowers to make a small jar of honey.
He forgot his umbrella and walked home in the rain.
Fresh bread tastes best when it is still warm.
The library added a quiet reading room upstairs.
Light from the sun reaches the earth in about eight minutes.
They rented bicycles and rode along the river path.
Add a pinch of salt before you stir the soup.
The old bridge was repaired last summer.
Most plants need sunlight, water and good soil to grow.
Our neighbor bakes a lemon cake every Friday.
The bus was late because of heavy snow.
Dolphins sleep with one half of the brain at a time.
She keeps a small notebook for new recipes.
The hotel room had a view of the harbor.
Rinse the rice twice before cooking it.
A full moon rose slowly over the quiet lake.
The children built a sand castle near the waves.
Copper is a good conductor of heat and electricity.
We watched the sunset from the top of the hill.
Please close the window before the storm arrives.
The market sells apples, pears and fresh eggs on Saturdays.
Octopuses have three hearts and blue blood.
My grandfather repairs old clocks as a hobby.
The ferry crosses the bay every forty minutes.
Slice the onions thinly and fry them until golden.
The village holds a music festival every autumn.
Sound travels faster in water than in air.
He painted the fence white over the weekend.
The cafe serves soup and bread until three.
Our flight landed early thanks to a strong tail wind.
Snow covered the fields and the roads by morning.
The teacher read a short story to the class.
Ice floats because it is less dense than liquid water.
They cooked dinner together and washed the dishes after.
The garden smells of roses after the rain.
A good map makes a long hike much easier.
Mix the flour, sugar and butter in a large bowl.
The train to the coast leaves from platform four.
Owls can turn their heads very far to each side.
She walks her dog in the park before breakfast.
The city added new bike lanes along the main road.
Tea leaves should steep for about three minutes.
The river floods the low meadow almost every spring.
We found a small cafe at the end of the street.
The moon has no air and no liquid water.
He keeps his tools in a wooden box in the shed.
The concert ended with a long and loud applause.
Bake the bread until the crust sounds hollow.
Many birds fly south when the weather turns cold.
The bookshop on the square sells maps and postcards.
Our team finished the project two days early.
Lightning is much hotter than the surface of the sun.
The farmer sold eggs and milk at the gate.
I left the keys on the kitchen table.
The path through the forest is quiet and shady.
Whales communicate with long low songs.
The cook added garlic and ginger to the pan.
The station was crowded on the first day of the holiday.
Plants release oxygen during the day.
She painted the kitchen a soft shade of green.
The hikers rested by a cold mountain stream.
Wash the vegetables and cut them into small cubes.
The museum guide spoke three languages.
A rainbow appears when sunlight passes through raindrops.
We stayed in a small guest house near the beach.
The cat sleeps on the warm windowsill all afternoon.
The road climbs slowly toward the old castle.
Honey can last for a very long time if kept dry.
He orders the same soup at the same cafe every day.
The night market opens after the sun goes down.
Sharks have lived in the oceans for millions of years.
Stir the sauce gently so that it does not burn.
The students planted trees along the school fence.
A light breeze moved the curtains in the open window.
The tour bus stopped at a small mountain village.
Fresh herbs make a simple salad taste much better.
Venus is the hottest planet in our solar system.
My brother repaired the roof before the rainy season.
The town square fills with people on market day.
Soak the beans overnight before you cook them.
The lighthouse guided ships safely into the harbor.
Ants can carry many times their own weight.
We bought warm coats for the trip to the north.
The pianist practiced the same piece every evening.
Coffee beans are the seeds of a fruit.
The kids played football in the park until dark.
The soup needs more pepper and a little lemon.
The airport shuttle runs every twenty minutes.
Glass is made mostly from sand.
They walked across the old stone bridge at dawn.
Put the cake in the oven for half an hour.
The trail ends at a small waterfall.
Bamboo can grow very quickly in warm weather.
He wrote a long letter to his old friend.
The hostel had a shared kitchen and a garden.
Some frogs can freeze in winter and thaw in spring.
She cut the bread into thick slices.
Our street becomes very quiet after ten at night.
The ship sailed past three small islands.
Clouds are made of tiny drops of water or ice.
Grandma makes dumplings for every family dinner.
The park has a pond with ducks and geese.
Pour the batter into a hot pan and cook it until bubbles appear.
Mount Everest grows a few millimeters every year.
We missed the last bus and took a taxi home.
The scientist measured the water every morning.
The orchard is full of ripe plums in August.
A camel can drink a lot of water in a short time.
The waiter brought two cups of hot chocolate.
Our cabin had no internet but a great view.
Mars has the tallest volcano in the solar system.
She learned to ride a bike at the age of six.
The noodles cook in less than five minutes.
The city wall is older than the cathedral.
Elephants use their trunks to drink and to greet.
They sat on the balcony and watched the boats.
The recipe calls for two eggs and a cup of milk.
Trains in this country are fast and usually on time.
The desert gets very cold at night.
My uncle grows peppers in a small greenhouse.
The festival lights were reflected in the canal.
Salt water freezes at a lower temperature than fresh water.
He fixed the bike chain with a simple tool.
The cottage stands at the edge of a pine forest.
Let the dough rest for an hour before baking.
Penguins cannot fly but they swim very well.
We visited the old harbor and ate grilled fish.
The class went on a trip to the science museum.
The sky turned orange just before sunset.
Keep the cheese in a cool and dry place.
The marathon runners passed our house at nine.
Spiders are not insects because they have eight legs.
She bought a map and a guide book at the station.
The kettle whistled loudly in the small kitchen.
The valley is green and full of wild flowers.
Our hotel served breakfast on a sunny terrace.
Earth takes one year to travel around the sun.
The boy fed the goats at his aunt's farm.
A warm bowl of soup is perfect on a cold day.
The bridge opens to let tall ships pass.
Birds build nests from grass, twigs and feathers.
The bus driver waved to the children.
Pumpkins grow well in rich and moist soil.""".strip().split("\n")

EN_FIRST = EN_NAMES
EN_VP = ["bought fresh bread", "baked a lemon cake", "planted tomatoes", "read a long novel", "fixed the kitchen tap", "painted the garden fence",
         "caught an early train", "washed the blue car", "visited an old friend", "found a lost key", "cooked rice and beans", "wrote a short letter",
         "walked the dog", "watched a funny movie", "cleaned the windows", "played chess", "learned a new song", "sold two old bikes",
         "repaired a wooden chair", "picked ripe apples", "made vegetable soup", "drew a map of the town", "carried the heavy boxes",
         "ordered a cup of tea", "met the new neighbors", "took many photos", "fed the ducks", "swept the porch", "ironed three shirts",
         "packed a small bag", "climbed the hill", "rode a red bicycle", "baked fresh cookies", "sorted the old letters", "grilled some fish",
         "borrowed two books", "mended a torn coat", "studied for the test", "tuned the old piano", "watered the plants", "booked a table",
         "counted the coins", "built a bird house", "lost a glove", "painted a small boat", "bought a warm scarf", "cleaned the oven",
         "made a fruit salad", "fixed a flat tire", "wrapped a gift", "practiced the violin", "baked banana bread"]
EN_PLACE = ["at the market", "in the park", "near the station", "by the lake", "in the garden", "at home", "at the library", "in the city center",
            "on the farm", "at the beach", "in the kitchen", "near the old bridge", "at the corner shop", "in the village", "on the balcony",
            "at the harbor", "in the backyard", "at school", "near the museum", "in the forest", "at the cafe", "on the island"]
EN_TIME = ["on Monday", "this morning", "last weekend", "after dinner", "before sunrise", "in the afternoon", "yesterday", "on Friday evening",
           "last summer", "after lunch", "early today", "on a rainy day", "last night", "at noon", "on Sunday", "during the holiday",
           "before work", "after school", "in the spring", "on Tuesday"]


_FOODS = ["fresh bread", "ripe pears", "green apples", "a bag of rice", "some cheese", "warm rolls", "sweet plums", "two lemons", "brown eggs",
          "fresh fish", "a melon", "dried figs", "a jar of honey", "carrots", "potatoes", "tomatoes", "a pumpkin", "olives", "cherries", "grapes"]
_THINGS = ["an old lamp", "a blue scarf", "two chairs", "a wooden box", "a map", "a red kite", "an umbrella", "a small radio", "new boots",
           "a backpack", "a teapot", "a basket", "some candles", "a notebook", "a pair of gloves", "a clock", "a toy train", "a green bucket"]
_DISHES = ["vegetable soup", "fried rice", "a pot of stew", "pancakes", "noodles", "a fruit salad", "grilled fish", "a big omelet", "lentil soup",
           "dumplings", "a pizza", "roast potatoes", "a mild curry"]
_BAKES = ["a lemon cake", "banana bread", "fresh cookies", "an apple pie", "a loaf of bread", "cinnamon rolls", "a cheese tart", "blueberry muffins"]
_PAINTS = ["the garden fence", "a small boat", "the front door", "an old chair", "the kitchen wall", "a bird house", "the gate", "a picture of the sea"]
_FIXES = ["the kitchen tap", "a flat tire", "the old radio", "a broken chair", "the garden gate", "a leaking roof", "the bike chain", "a torn coat",
          "the washing machine", "a wobbly table"]
_CLEANS = ["the windows", "the blue car", "the oven", "the porch", "all the dishes", "the garage", "the bathroom", "the old rug", "the fridge"]
_READS = ["a long novel", "the newspaper", "a travel guide", "two short stories", "a book of poems", "an old diary", "a cookbook", "a comic book"]
_WRITES = ["a short letter", "a poem", "a shopping list", "a postcard", "a long email", "a story", "a note of thanks", "a recipe card"]
_PEOPLE = ["an old friend", "the new neighbors", "a cousin", "an aunt", "a former teacher", "the doctor", "two classmates", "the baker", "a coworker"]
_WATCHES = ["a funny movie", "the sunset", "a football match", "the stars", "a cooking show", "the boats", "a school play", "the parade"]
_DRINKS = ["a cup of tea", "hot chocolate", "fresh juice", "a glass of milk", "black coffee", "cold lemonade", "mint tea"]
_PLANTS = ["tomatoes", "basil", "sunflowers", "two apple trees", "tulips", "beans", "roses", "fresh herbs", "pumpkins"]
_PICKS = ["ripe apples", "wild berries", "fresh peas", "strawberries", "flowers", "mushrooms", "plums", "lemons"]
_SIGHTS = ["the old bridge", "the harbor", "a tall lighthouse", "the city wall", "the market square", "a quiet lake", "the mountains", "the river"]
EN_VO = [("bought", _FOODS + _THINGS), ("sold", _THINGS), ("cooked", _DISHES), ("baked", _BAKES), ("ate", _DISHES), ("painted", _PAINTS),
         ("fixed", _FIXES), ("repaired", _FIXES), ("cleaned", _CLEANS), ("washed", _CLEANS), ("found", _THINGS), ("lost", _THINGS),
         ("read", _READS), ("wrote", _WRITES), ("visited", _PEOPLE), ("met", _PEOPLE), ("watched", _WATCHES), ("carried", _THINGS),
         ("borrowed", _THINGS + _READS), ("ordered", _DISHES + _DRINKS), ("drank", _DRINKS), ("planted", _PLANTS), ("picked", _PICKS),
         ("photographed", _SIGHTS), ("drew", _SIGHTS), ("packed", _THINGS), ("shared", _DISHES + _BAKES), ("delivered", _BAKES + _THINGS)]


def en_vp(r):
    if r.random() < 0.25:
        return r.choice(EN_VP)
    v, objs = r.choice(EN_VO)
    return v + " " + r.choice(objs)


ZH_SENT = """我 每天 早上 七点 起床
妈妈 在 厨房 里 做 早饭
今天 的 天气 很 晴朗
我们 周末 去 公园 放风筝
图书馆 里 非常 安静
弟弟 喜欢 画 小动物
水 在 零度 时 会 结冰
秋天 的 树叶 慢慢 变黄 了
爷爷 每天 傍晚 去 河边 散步
这家 面馆 的 牛肉面 很 好吃
地球 绕着 太阳 转 一圈 需要 一年
我们 坐 火车 去 海边 旅行
姐姐 在 阳台 上 种 了 几盆 花
小猫 趴 在 窗台 上 晒太阳
春天 来 了 ， 小草 发芽 了
请 把 门 关好 再 出去
蜜蜂 采 花蜜 酿成 蜂蜜
他 用 一个 下午 修好 了 自行车
晚饭 后 我们 一起 洗碗
山上 的 空气 很 新鲜
这条 小路 通向 一片 树林
月亮 绕着 地球 转
老师 给 我们 讲 了 一个 故事
冬天 的 早晨 外面 很 冷
我 在 超市 买 了 牛奶 和 面包
雨后 的 天空 出现 了 彩虹
小明 每天 骑车 上学
奶奶 包 的 饺子 特别 香
大海 的 水 是 咸 的
我们 在 山顶 看 日出
博物馆 周一 不 开放
哥哥 正在 学习 弹 钢琴
鱼 用 鳃 呼吸
这本书 我 已经 读 了 两遍
公交车 每 十分钟 来 一趟
树上 有 一个 鸟窝
做 蛋糕 需要 鸡蛋 和 面粉
夏天 的 夜晚 可以 看到 很多 星星
他们 在 湖边 搭 了 一个 帐篷
妹妹 把 房间 收拾 得 很 干净
声音 在 水 里 传播 得 比 在 空气 中 快
我们 一家人 周末 去 爬山
这座 桥 已经 有 一百 多年 的 历史
小狗 在 院子 里 追 蝴蝶
煮 米饭 之前 要 先 把 米 洗 干净
秋天 是 收获 的 季节
冰 比 水 轻 ， 所以 能 浮 在 水面 上
外婆 家 门前 有 一条 小河
他 每天 晚上 写 日记
植物 需要 阳光 和 水 才能 生长
我们 在 车站 等 了 半个 小时
这里 的 夜市 非常 热闹
妈妈 买 了 一束 鲜花
蚂蚁 能 搬动 比 自己 重 很多 的 东西
今天 下午 有 一场 足球 比赛
我 把 雨伞 忘 在 了 教室 里
厨师 往 锅 里 加 了 一点 盐
船 慢慢 驶 进 了 港口
孩子们 在 沙滩 上 堆 城堡
茶 要 用 热水 泡 几分钟
这座 城市 的 地铁 非常 方便
爸爸 周末 喜欢 钓鱼
天 黑 了 ， 路灯 亮 了
企鹅 不会 飞 ， 但 很 会 游泳
我们 在 小店 里 喝 了 热 巧克力
沙漠 的 夜晚 非常 冷
他 把 旧 椅子 修好 了
雪 下 了 一整夜
我们 在 海边 吃 了 烤鱼
花园 里 开满 了 玫瑰
同学们 在 操场 上 跑步
这家 书店 也 卖 地图 和 明信片
火车 穿过 了 一条 长长 的 隧道
叔叔 在 温室 里 种 辣椒
晚上 的 风 有点 凉
我 每天 喝 八杯 水
小鸟 在 树枝 上 唱歌
面条 煮 五分钟 就 熟 了
他们 骑 自行车 沿着 河边 走
这个 村子 每年 秋天 都 有 音乐节
鲸鱼 用 低沉 的 歌声 交流
太阳 落山 时 天空 变成 了 橙色
我们 买 了 两张 去 北方 的 车票
蜘蛛 有 八条 腿
奶奶 在 院子 里 晒 被子
窗外 的 雨 越 下 越 大
这道 菜 需要 大蒜 和 生姜
游客 们 在 古城 里 拍照
早上 的 公园 里 有 很多 人 打太极
熊猫 最 喜欢 吃 竹子
我们 把 帐篷 搭 在 了 河边
他 在 信 里 写 了 很多 心里话
商店 门口 排 起 了 长队
金属 铜 的 导热性 很 好
姐姐 正在 准备 明天 的 考试
小河 的 水 清澈 见底
飞机 准时 降落 在 机场
他们 在 山脚 下 的 小屋 里 过夜
番茄 和 鸡蛋 是 一道 家常菜
放学 后 我 去 图书馆 借书
月亮 本身 不会 发光
渡轮 每 四十分钟 一班
叶子 在 白天 释放 氧气
我们 在 民宿 住 了 三晚
骆驼 能 在 短 时间 内 喝 很多 水
这条 街 晚上 十点 以后 很 安静
农民 在 田里 收 稻子
弟弟 学会 了 骑 自行车
蛋糕 要 在 烤箱 里 烤 半个 小时
港口 的 灯塔 指引 着 船只
南瓜 喜欢 肥沃 湿润 的 土壤
他 每天 早上 跑步 三公里
厨房 里 飘出 了 面包 的 香味
我们 沿着 海岸线 开车 旅行""".strip().split("\n")

ZH_NAME_S = ZH_NAMES + ["小明", "小红", "小李", "小王", "老张", "老陈", "小刚", "小芳", "阿强", "阿梅"]
ZH_TIME = ["昨天", "今天 早上", "上周末", "晚饭 后", "下午", "星期一", "中午", "去年 夏天", "前天 晚上", "放学 后", "周日 上午", "假期 里"]
ZH_PLACE = ["公园", "超市", "图书馆", "火车站 附近", "湖边", "家里", "学校", "菜市场", "海边", "广场", "厨房", "书店", "咖啡馆", "山脚 下", "院子 里"]
ZH_VP = ["买 了 一些 苹果", "看 了 一本 小说", "修好 了 自行车", "做 了 一碗 面条", "画 了 一幅 画", "拍 了 很多 照片", "遇到 了 老同学",
         "喝 了 一杯 热茶", "学 了 一首 新歌", "种 了 几棵 小树", "捡到 了 一把 钥匙", "写 了 一封 信", "下 了 两盘 棋", "喂 了 小鸭子",
         "放 了 一只 风筝", "借 了 三本 书", "洗 了 很多 衣服", "包 了 一盘 饺子", "跑 了 五公里", "整理 了 旧 照片", "买 了 一条 围巾",
         "烤 了 一个 蛋糕", "钓 了 两条 鱼", "听 了 一场 音乐会", "打扫 了 房间", "等 了 半个 小时", "练习 了 书法", "吃 了 一碗 馄饨"]


_ZFOOD = ["一些 苹果", "两斤 香蕉", "一袋 大米", "几个 西红柿", "一盒 鸡蛋", "一条 鱼", "一把 青菜", "三个 橙子", "一串 葡萄", "一个 西瓜", "几根 玉米", "一包 面条"]
_ZDISH = ["一碗 面条", "一锅 米粥", "一盘 饺子", "一份 炒饭", "一碗 馄饨", "两个 包子", "一份 沙拉", "一锅 鸡汤", "一盘 炒青菜", "一个 煎饼"]
_ZWATCH = ["一部 电影", "一场 球赛", "一场 话剧", "日落", "一场 音乐会", "一个 展览", "烟花", "一场 比赛"]
_ZFIX = ["自行车", "水龙头", "旧 收音机", "一把 椅子", "台灯", "雨伞", "门锁", "书架"]
_ZCLEAN = ["房间", "厨房", "窗户", "阳台", "院子", "汽车", "书桌", "地板"]
_ZREAD = ["一本 小说", "两本 杂志", "一本 旅游 指南", "一本 诗集", "一本 菜谱", "一份 报纸", "一本 漫画"]
_ZWRITE = ["一封 信", "一首 诗", "一篇 日记", "一张 明信片", "一份 购物 清单", "一个 故事"]
_ZMEET = ["老同学", "邻居", "表哥", "以前 的 老师", "两位 朋友", "新 同事"]
_ZDRINK = ["一杯 热茶", "一杯 咖啡", "一杯 果汁", "一碗 豆浆", "一杯 牛奶", "一瓶 汽水"]
_ZPLANT = ["几棵 小树", "一些 花", "两盆 兰花", "一排 向日葵", "一些 青菜", "几株 番茄"]
_ZPHOTO = ["很多 照片", "几张 风景照", "一张 合影", "几张 夜景"]
ZH_VO = [("买 了", _ZFOOD), ("做 了", _ZDISH), ("吃 了", _ZDISH), ("看 了", _ZWATCH), ("修好 了", _ZFIX), ("打扫 了", _ZCLEAN), ("擦 了", _ZCLEAN),
         ("借 了", _ZREAD), ("读 了", _ZREAD), ("写 了", _ZWRITE), ("遇到 了", _ZMEET), ("见 了", _ZMEET), ("喝 了", _ZDRINK), ("种 了", _ZPLANT),
         ("拍 了", _ZPHOTO), ("挑 了", _ZFOOD)]


def zh_sentence_seg(r):
    """grammar-composed segmented Chinese sentence (words separated by single spaces, no final punctuation)"""
    parts = [r.choice(ZH_NAME_S)]
    if r.random() < 0.8:
        parts.append(r.choice(ZH_TIME))
    if r.random() < 0.8:
        parts += ["在", r.choice(ZH_PLACE)]
    if r.random() < 0.25:
        parts.append(r.choice(ZH_VP))
    else:
        v, objs = r.choice(ZH_VO)
        parts += [v, r.choice(objs)]
    return " ".join(parts)


def zh_join(seg, end="。"):
    """unsegmented display text"""
    s = seg.replace(" ， ", "，").replace(" ", "")
    return s + end if end else s


HANZI = re.compile(r"[一-鿿]")


def en_sent(r, maxlen=None, punct=True, hand_p=0.004, no_apos=False):
    for _ in range(30):
        if r.random() < hand_p:
            s = r.choice(EN_SENT)
        else:
            parts = [r.choice(EN_FIRST), en_vp(r)]
            if r.random() < 0.8:
                parts.append(r.choice(EN_PLACE))
            if r.random() < 0.6:
                parts.append(r.choice(EN_TIME))
            s = " ".join(parts) + "."
        if no_apos and "'" in s:
            continue
        if not punct:
            s = s.rstrip(".!?")
        if maxlen is None or len(s) <= maxlen:
            return s
    return None


def en_passage(r, k, hand_p=0.5):
    out = []
    while len(out) < k:
        s = en_sent(r, hand_p=hand_p)
        if s not in out:
            out.append(s)
    return out


def zh_seg(r, hand_p=0.15, comma_ok=True):
    for _ in range(30):
        s = r.choice(ZH_SENT) if r.random() < hand_p else zh_sentence_seg(r)
        if comma_ok or "，" not in s:
            return s
    return None


def en_words(s):
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", s)


def _q(r, z, frames_en, frames_zh, _body, **kw):
    raw = r.choice(frames_en if z == "en" else frames_zh)
    fr = raw.format(**kw)
    if "{body}" in raw:
        return fr
    return fr + "\n\n" + _body if r.random() < 0.75 else _body + "\n\n" + fr


VOCAB_EN = sorted(set(w.lower() for s in EN_SENT + EN_VP + EN_PLACE + sum((o for _, o in EN_VO), []) for w in en_words(s) if len(w) >= 2 and "'" not in w) | set(CW))
VOCAB_BY_LEN = collections.defaultdict(list)
for _w in VOCAB_EN:
    VOCAB_BY_LEN[len(_w)].append(_w)


def _st(r, task, z, q, atype, gold, steps, diff, **kw):
    return mk(task, "string", z, q, atype, gold, steps, diff, **kw)


# ---------------------------------------------------------------- count a letter / a character
CC_EN = ["How many times does the letter \"{c}\" appear in the text below? Count both upper and lower case.",
         "Count the occurrences of the letter '{c}' (case-insensitive) in this text:", "In the following passage, how many times does the letter {c} occur, ignoring case?",
         "Ignoring capitalization, how many '{c}' characters are in the text below?", "Text:\n{body}\n\nHow many times does the letter \"{c}\" appear, counting upper and lower case alike?",
         "How often does the letter \"{c}\" show up in the text below (case does not matter)?"]
CC_ZH = ["下面这段文字中，“{c}”字一共出现了几次？", "数一数下文里“{c}”这个字出现的次数。", "在下面的句子中，汉字“{c}”出现了多少次？", "请统计“{c}”字在以下文字中出现的次数。",
         "文字：\n{body}\n\n其中“{c}”字共出现几次？", "下面这段话里有几个“{c}”字？"]


def s_count_char(r, z):
    if z == "en":
        sents = en_passage(r, r.choice([1, 2, 2]), hand_p=0.15)
        text = " ".join(sents)
        low = text.lower()
        letters = [c for c in "abcdefghijklmnoprstuwy" if c in low]
        c = r.choice(letters)
        n = low.count(c)
        ws = [w for w in text.split() if c in w.lower()]
        q = _q(r, z, CC_EN, CC_ZH, text, c=c, body=text)
        st = [tl(z, f"Words containing \"{c}\": " + ", ".join(f"{w.strip('.,!?')} ({w.lower().count(c)})" for w in ws) + ".", ""),
              tl(z, f"Total: {' + '.join(str(w.lower().count(c)) for w in ws)} = {n}." if len(ws) > 1 else f"Total: {n}.", "")]
        return _st(r, "string.count_char", z, q, "num", str(n), st, "medium" if n > 3 else "easy")
    segs = [zh_seg(r, hand_p=0.1) for _ in range(r.choice([1, 2, 2, 3]))]
    text = "".join(zh_join(s) for s in segs)
    chars = [ch for ch in text if HANZI.match(ch)]
    cnt = collections.Counter(chars)
    pool = [ch for ch, k in cnt.items() if k >= 2] if r.random() < 0.7 else list(cnt)
    if not pool:
        pool = list(cnt)
    c = r.choice(pool)
    n = text.count(c)
    words = [w for s in segs for w in s.split() if c in w]
    q = _q(r, z, CC_EN, CC_ZH, text, c=c, body=text)
    st = [f"含“{c}”的词：" + "、".join(f"{w}（{w.count(c)}）" if w.count(c) > 1 else w for w in words) + "。", f"共 {n} 次。"]
    return _st(r, "string.count_char", z, q, "num", str(n), st, "easy" if n <= 2 else "medium")


# ---------------------------------------------------------------- count a word
CW_EN = ["How many times does the word \"{w}\" appear in the passage below? Count whole words only and ignore case.",
         "Count the occurrences of the word '{w}' in this passage (case-insensitive, whole words):", "In the following text, how often is the word \"{w}\" used? Ignore capitalization.",
         "Passage:\n{body}\n\nHow many times does the word \"{w}\" occur as a separate word (any case)?", "Ignoring case, how many times does \"{w}\" appear as a whole word in the text?",
         "How many separate occurrences of the word \"{w}\" are there in the passage below, regardless of case?"]
CW_ZH = ["词语“{w}”在下面这段话中出现了几次？", "数一数下文中“{w}”一共出现了多少次。", "在下面的文字里，“{w}”出现了几次？", "请统计“{w}”在以下段落中出现的次数。",
         "段落：\n{body}\n\n“{w}”在其中出现了几次？", "下面这段话里，“{w}”这个词出现了多少次？"]


def s_count_word(r, z):
    k = r.randint(2, 4)
    if z == "en":
        sents = en_passage(r, k, hand_p=0.5)
        text = " ".join(sents)
        wl = [w.lower() for w in en_words(text)]
        cnt = collections.Counter(wl)
        fun = [w for w in ("the", "a", "and", "in", "of", "to", "at", "on", "is", "it", "for", "with") if w in cnt]
        names = set(x.lower() for x in EN_NAMES)
        multi = [w for w, c in cnt.items() if c >= 2 and w not in names]
        other = [w for w in cnt if w not in names] or list(cnt)
        u = r.random()
        w = r.choice(fun) if fun and u < 0.45 else r.choice(multi) if multi and u < 0.8 else r.choice(other)
        per = [sum(1 for x in en_words(s) if x.lower() == w) for s in sents]
        n = sum(per)
        q = _q(r, z, CW_EN, CW_ZH, text, w=w, body=text)
        st = [f"Per sentence: " + ", ".join(str(p) for p in per) + ".", f"Total {' + '.join(map(str, per))} = {n}."]
        return _st(r, "string.count_word", z, q, "num", str(n), st, "medium")
    segs = [zh_seg(r, hand_p=0.4) for _ in range(k)]
    sents = [zh_join(s) for s in segs]
    text = "".join(sents)
    words = [w for s in segs for w in s.split() if HANZI.search(w)]
    cnt = collections.Counter(words)
    multi = [w for w, c in cnt.items() if c >= 2]
    longw = [w for w in cnt if len(w) >= 2]
    u = r.random()
    w = r.choice(multi) if multi and u < 0.5 else r.choice(longw) if longw and u < 0.9 else r.choice(list(cnt))
    per = [s.count(w) for s in sents]
    n = sum(per)
    q = _q(r, z, CW_EN, CW_ZH, text, w=w, body=text)
    st = ["各句出现次数：" + "、".join(str(p) for p in per) + "。", f"合计 {' + '.join(map(str, per))} = {n}。"]
    return _st(r, "string.count_word", z, q, "num", str(n), st, "medium")


# ---------------------------------------------------------------- reverse word order
RW_EN = ["Reverse the order of the words in this phrase:", "Write the words of the following phrase in reverse order.", "Rewrite the phrase below with its words in the opposite order.",
         "Take the phrase \"{body}\" and reverse the order of its words.", "Reverse the word order (keep each word unchanged):", "Put the words of this phrase in reverse order:"]
RW_ZH_EN = ["把下面这个英文短语中的单词顺序倒过来：", "将以下短语的单词按相反顺序重新排列。", "请把短语“{body}”中单词的顺序颠倒。", "把下列英文单词的顺序反转（单词本身不变）：",
            "将下面短语里的词倒序输出。", "颠倒以下短语中单词的先后顺序："]
RW_ZH = ["下面的句子已经用空格分好词，请把词的顺序倒过来（词之间仍用空格隔开）：", "把下列用空格隔开的词语按相反顺序排列：", "请将“{body}”中的词语倒序排列，词与词之间用空格隔开。",
         "以下是分好词的句子，把词序颠倒后写出来：", "将这些词语倒序：", "把下面这句话的词序反转（以空格分词）："]


def s_reverse_words(r, z):
    if z == "en" or r.random() < 0.3:
        s = en_sent(r, maxlen=60, punct=False)
        if not s:
            return None
        ws = s.split()
        gold = " ".join(ws[::-1])
        q = _q(r, z, RW_EN, RW_ZH_EN, s, body=s)
        st = [tl(z, f"The {len(ws)} words from last to first: {gold}.", f"从最后一个词到第一个词：{gold}。")]
    else:
        seg = zh_seg(r, hand_p=0.004, comma_ok=False)
        ws = seg.split()
        gold = " ".join(ws[::-1])
        if len(gold) > 60:
            return None
        q = _q(r, z, RW_EN, RW_ZH, seg, body=seg)
        st = [f"共 {len(ws)} 个词，从最后一个倒着写：{gold}。"]
    if len(gold) > 60:
        return None
    return _st(r, "string.reverse_words", z, q, "text", gold, st if r.random() < 0.7 else [], "easy")


# ---------------------------------------------------------------- case conversion
CASE_EN = {"upper": ["Convert the following text to uppercase:", "Rewrite this sentence in all capital letters.", "Change every letter in the text below to upper case.",
                     "Write \"{body}\" in uppercase.", "Turn all lowercase letters in this text into capitals:", "Convert to ALL CAPS:"],
           "lower": ["Convert the following text to lowercase:", "Rewrite this sentence using only lowercase letters.", "Change every capital letter in the text below to lower case.",
                     "Write \"{body}\" in lowercase.", "Turn all uppercase letters in this text into small letters:", "Convert to all lowercase:"],
           "title": ["Convert the following text to title case (capitalize the first letter of every word, the rest lowercase):",
                     "Rewrite the text below so that each word starts with a capital letter and the remaining letters are lowercase.",
                     "Capitalize the first letter of each word in this text and make all other letters lowercase:", "Put \"{body}\" into title case: every word capitalized, other letters lowercase.",
                     "Make every word in the text start with an uppercase letter, with the rest of each word in lowercase:", "Title-case this text (first letter of each word uppercase, the rest lowercase):"],
           "swap": ["Swap the case of every letter in the text below (uppercase becomes lowercase and vice versa).", "Invert the capitalization of each letter:",
                    "Change uppercase letters to lowercase and lowercase letters to uppercase in this text:", "Flip the case of all letters in \"{body}\".",
                    "Rewrite the text with every letter's case reversed:", "Toggle the case of each letter in the following text:"]}
CASE_ZH = {"upper": ["把下面的英文转换成全部大写：", "将这句英文中的所有字母改为大写。", "请把“{body}”中的字母全部变成大写。", "把以下文本中的小写字母都转换为大写字母：",
                     "将下列句子改写为全大写形式。", "把这段英文全部转成大写："],
           "lower": ["把下面的英文转换成全部小写：", "将这句英文中的所有字母改为小写。", "请把“{body}”中的字母全部变成小写。", "把以下文本中的大写字母都转换为小写字母：",
                     "将下列句子改写为全小写形式。", "把这段英文全部转成小写："],
           "title": ["把下面英文中每个单词的首字母大写、其余字母小写：", "将这句英文改成每个单词首字母大写的形式（其余字母小写）。", "请把“{body}”改写为每个单词首字母大写、其他字母小写。",
                     "把以下文本中每个词的第一个字母改为大写，其余改为小写：", "将下列句子转换成标题格式（各单词首字母大写，其余小写）。", "让下面每个英文单词都以大写字母开头，其余字母小写："],
           "swap": ["把下面英文中每个字母的大小写互换（大写变小写，小写变大写）：", "将这句英文的字母大小写全部反转。", "请把“{body}”中每个字母的大小写对调。",
                    "把以下文本里的大写字母改成小写、小写字母改成大写：", "反转下列句子中每个字母的大小写。", "对下面这段英文做大小写互换："]}


def _mixcase(r, s):
    k = r.choice(["title", "upper", "lower", "random", "sent"])
    if k == "title":
        return " ".join(w[:1].upper() + w[1:].lower() for w in s.split())
    if k == "upper":
        return s.upper()
    if k == "lower":
        return s.lower()
    if k == "random":
        return "".join(ch.upper() if r.random() < 0.3 else ch.lower() for ch in s)
    return s


def s_case(r, z):
    s = en_sent(r, maxlen=58, no_apos=True)
    if not s:
        return None
    mode = r.choice(["upper", "lower", "title", "swap"])
    src = _mixcase(r, s)
    gold = {"upper": src.upper(), "lower": src.lower(), "title": " ".join(w[:1].upper() + w[1:].lower() for w in src.split(" ")), "swap": src.swapcase()}[mode]
    if gold == src:
        return None
    q = _q(r, z, CASE_EN[mode], CASE_ZH[mode], src, body=src)
    st = [] if mode in ("upper", "lower") else [tl(z, {"title": "Each word: first letter up, the rest down.", "swap": "Every letter flips: capitals become small, small become capitals."}[mode],
                                                     {"title": "每个单词首字母大写，其余字母小写。", "swap": "每个字母都反转大小写。"}[mode])]
    return _st(r, "string.case_convert", z, q, "text", gold, st, "easy")


# ---------------------------------------------------------------- every k-th word
KW_EN = ["List every {ord} word of the sentence below (the {ord}, the {ord2}, and so on). Ignore punctuation.", "Extract words number {k}, {k2}, {k3}, ... from this sentence (punctuation ignored):",
         "Starting from the {ord} word, take every {ord} word of the text below. Which words do you get?", "From the following sentence, pick out every {ord} word in order. Ignore punctuation marks.",
         "Sentence: {body}\n\nWhich words are in positions {k}, {k2}, {k3}, and so on?", "Write down every {ord} word of this sentence, in order (punctuation does not count):"]
KW_ZH_EN = ["列出下面英文句子中的第 {k}、{k2}、{k3}……个单词（忽略标点）。", "从这句英文中每隔 {k} 个单词取一个（取第 {k}、{k2}……个），依次写出。", "请按顺序写出下面句子里位置是 {k} 的倍数的单词（不计标点）。",
            "句子：{body}\n\n第 {k}、{k2}、{k3}……个单词分别是什么？", "提取下列句子中第 {k} 个、第 {k2} 个……单词。", "把这句英文里每第 {k} 个单词按顺序找出来（忽略标点）。"]
KW_ZH = ["下面的句子已用空格分好词，请按顺序写出第 {k}、{k2}、{k3}……个词。", "从这句分好词的话中，每隔 {k} 个词取一个（取第 {k}、{k2}……个）。", "写出下列句子中位置为 {k} 的倍数的词语（以空格分词）。",
         "句子：{body}\n\n第 {k}、{k2}……个词分别是什么？", "按顺序提取下面句子的第 {k} 个、第 {k2} 个……词语。", "以空格为分隔，把这句话里每第 {k} 个词找出来。"]
ORD = {2: ("second", "fourth"), 3: ("third", "sixth"), 4: ("fourth", "eighth")}


def s_kth_word(r, z):
    k = r.choice([2, 2, 3, 3, 4])
    zh_native = z == "zh" and r.random() < 0.6
    if zh_native:
        seg = zh_seg(r, hand_p=0.004, comma_ok=False)
        ws = seg.split()
        body = seg
    else:
        body = " ".join(en_passage(r, r.choice([1, 1, 2]), hand_p=0.01))
        ws = en_words(body)
    pick = ws[k - 1::k]
    if len(pick) < 2:
        return None
    fm = dict(k=k, k2=2 * k, k3=3 * k, ord=ORD[k][0], ord2=ORD[k][1], body=body)
    q = _q(r, z, KW_EN, KW_ZH if zh_native else KW_ZH_EN, body, **fm)
    pos = jn(z, (f"{(i + 1) * k} {w}" for i, w in enumerate(pick)))
    st = [tl(z, f"The sentence has {len(ws)} words; positions {k}, {2 * k}, ...: {pos}.", f"共 {len(ws)} 个{'词' if zh_native else '单词'}；位置 {k}、{2 * k}……：{pos}。")]
    return _st(r, "string.kth_word", z, q, "list", pick, st, "medium", list_ordered=True)


# ---------------------------------------------------------------- sort words by length
SL_EN = {"asc": ["Sort these words from shortest to longest: {body}", "Arrange the following words by length, shortest first: {body}", "Order these words by the number of letters, from fewest to most: {body}",
                 "Words: {body}\n\nList them in order of increasing length.", "Put the words below in ascending order of length: {body}", "Rearrange by length (shortest word first): {body}"],
         "desc": ["Sort these words from longest to shortest: {body}", "Arrange the following words by length, longest first: {body}", "Order these words by the number of letters, from most to fewest: {body}",
                  "Words: {body}\n\nList them in order of decreasing length.", "Put the words below in descending order of length: {body}", "Rearrange by length (longest word first): {body}"]}
SL_ZH = {"asc": ["把下列词语按长度从短到长排列：{body}", "请将这些词按字数（字母数）由少到多排序：{body}", "按长度升序排列下面的词：{body}", "词语：{body}\n\n请按从短到长的顺序重新排列。",
                 "把以下单词按长度从短到长排好：{body}", "将下面的词由短到长排序：{body}"],
         "desc": ["把下列词语按长度从长到短排列：{body}", "请将这些词按字数（字母数）由多到少排序：{body}", "按长度降序排列下面的词：{body}", "词语：{body}\n\n请按从长到短的顺序重新排列。",
                  "把以下单词按长度从长到短排好：{body}", "将下面的词由长到短排序：{body}"]}
ZH_BY_LEN = {1: ["山", "水", "花", "书", "茶", "风", "雨", "云", "鸟", "鱼", "桥", "门", "灯", "船", "树", "月", "星", "雪", "河", "路"],
             2: ["天空", "学校", "苹果", "朋友", "城市", "森林", "大海", "音乐", "电影", "公园", "火车", "蛋糕", "季节", "窗户", "时间", "书包", "草原", "太阳", "雨伞", "厨房",
                 "邮局", "医院", "村庄", "河流", "沙漠", "熊猫", "钢琴", "篮球", "牛奶", "面包"],
             3: ["图书馆", "博物馆", "自行车", "动物园", "电冰箱", "游泳池", "向日葵", "长颈鹿", "火车站", "运动会", "巧克力", "望远镜", "洗衣机", "电视机", "飞行员", "科学家",
                 "西红柿", "菜市场", "停车场", "体育馆"],
             4: ["一帆风顺", "画龙点睛", "高速公路", "万里长城", "春暖花开", "风和日丽", "百花齐放", "五颜六色", "井井有条", "自言自语", "海阔天空", "水果沙拉", "环境保护",
                 "天气预报", "人工智能", "交通信号", "太阳能板", "国家公园"],
             5: ["电子计算机", "自然博物馆", "太阳能电池", "儿童游乐场", "国际飞机场", "高速列车站", "植物园温室", "社区图书馆", "海洋生物馆", "城市地铁线"]}


def s_sort_len(r, z):
    desc = r.random() < 0.45
    if z == "zh" and r.random() < 0.5:
        ls = r.sample(sorted(ZH_BY_LEN), r.randint(3, 5))
        ws = [r.choice(ZH_BY_LEN[L]) for L in ls]
        unit = "字"
    else:
        lens = r.sample(sorted(L for L in VOCAB_BY_LEN if 2 <= L <= 12 and VOCAB_BY_LEN[L]), r.randint(4, 7))
        ws = [r.choice(VOCAB_BY_LEN[L]) for L in lens]
        unit = tl(z, "letters", "个字母")
    r.shuffle(ws)
    gold = sorted(ws, key=len, reverse=desc)
    sep = r.choice([", ", ", ", " ", "; "]) if z == "en" or unit != "字" else r.choice(["、", "，", " "])
    body = sep.join(ws)
    q = r.choice((SL_EN if z == "en" else SL_ZH)["desc" if desc else "asc"]).format(body=body)
    st = [tl(z, "Lengths: " + ", ".join(f"{w} {len(w)}" for w in ws) + ".", "长度：" + "，".join(f"{w} {len(w)}" for w in ws) + "。")]
    return _st(r, "string.sort_by_length", z, q, "list", gold, st, "easy" if len(ws) <= 4 else "medium", list_ordered=True)


# ---------------------------------------------------------------- remove vowels
RV2_EN = ["Remove all vowels (a, e, i, o, u, both cases) from the following text:", "Delete every vowel (a, e, i, o, u, upper or lower case) from this sentence and write what remains.",
          "Write the text below without any of the letters a, e, i, o, u (in either case).", "Strip the vowels a, e, i, o and u out of \"{body}\", keeping everything else.",
          "Take out all vowels (A E I O U, a e i o u) from this text:", "What is left of the following sentence after deleting every a, e, i, o and u (any case)?"]
RV2_ZH = ["删去下面英文中所有的元音字母（a、e、i、o、u，大小写都算）：", "把这句英文里的元音字母 a、e、i、o、u（含大写）全部去掉，写出剩下的部分。", "请写出“{body}”去掉所有元音字母（a e i o u，不分大小写）后的结果。",
          "去掉下列文本中的 a、e、i、o、u（大小写均去掉），其余字符保持不变：", "把以下句子中的元音字母全部删除：", "删除下面这段英文中的每一个元音字母（a、e、i、o、u 及其大写）。"]


def s_remove_vowels(r, z):
    s = en_sent(r, maxlen=60)
    if not s:
        return None
    gold = "".join(ch for ch in s if ch.lower() not in "aeiou")
    if any(not re.sub(r"[.,!?]", "", w) for w in gold.split(" ")) or "  " in gold or not gold.strip():
        return None
    q = _q(r, z, RV2_EN, RV2_ZH, s, body=s)
    ws = [x.strip(".,!?") for x in s.split()]
    gw = [x.strip(".,!?") for x in gold.split(" ")]
    if len(ws) <= 7:
        st = [tl(z, "Word by word: " + ", ".join(f"{a} → {b}" for a, b in zip(ws, gw)) + ".", "逐词处理：" + "，".join(f"{a} → {b}" for a, b in zip(ws, gw)) + "。")]
    else:
        st = [tl(z, f"Removed {sum(1 for ch in s if ch.lower() in 'aeiou')} vowels; consonants, spaces and punctuation stay in place.",
                 f"共删去 {sum(1 for ch in s if ch.lower() in 'aeiou')} 个元音字母，辅音、空格和标点保持原位。")]
    return _st(r, "string.remove_vowels", z, q, "text", gold, st, "medium")


# ---------------------------------------------------------------- word / character count
WC_EN = ["How many words are in the following text?", "Count the words in this passage (words are separated by spaces).", "What is the word count of the text below?",
         "Text:\n{body}\n\nHow many words does it contain?", "How many words does the passage below have?", "Determine the number of words in the following sentences."]
WC_ZH = ["下面这段话一共有多少个汉字（标点不计）？", "数一数下文中有几个汉字，不算标点符号。", "请统计以下文字中汉字的个数（标点符号不计入）。", "文字：\n{body}\n\n其中共有多少个汉字（不含标点）？",
         "下面的句子共包含多少个汉字？标点不算。", "这段文字有几个汉字？（标点符号不计）"]
WC_ZH_EN = ["下面这段英文一共有多少个单词？（以空格分隔）", "数一数下列英文文本中的单词个数。", "英文文本：\n{body}\n\n共有多少个单词？", "请统计以下英文段落的单词数。",
            "下列英文句子包含几个单词？", "这段英文由多少个单词组成？"]


def s_word_count(r, z):
    if z == "en" or r.random() < 0.15:
        sents = en_passage(r, r.choice([1, 1, 2, 2, 3]), hand_p=0.02)
        text = " ".join(sents)
        per = [len(s.split()) for s in sents]
        q = _q(r, z, WC_EN, WC_ZH_EN, text, body=text)
        st = [tl(z, ("Sentence word counts: " + " + ".join(map(str, per)) + f" = {sum(per)}.") if len(per) > 1 else f"Counting the space-separated tokens gives {per[0]}.",
                 ("各句单词数：" + " + ".join(map(str, per)) + f" = {sum(per)}。") if len(per) > 1 else f"按空格分隔共 {per[0]} 个单词。")]
        return _st(r, "string.word_count", z, q, "num", str(sum(per)), st, "easy" if len(per) == 1 else "medium")
    segs = [zh_seg(r, hand_p=0.02) for _ in range(r.choice([1, 1, 2, 3]))]
    sents = [zh_join(s, end=r.choice(["。", "。", "！"])) for s in segs]
    text = "".join(sents)
    per = [len(HANZI.findall(s)) for s in sents]
    q = _q(r, z, WC_EN, WC_ZH, text, body=text)
    st = [("各句汉字数：" + " + ".join(map(str, per)) + f" = {sum(per)}。") if len(per) > 1 else f"逐字数下来共 {per[0]} 个汉字，标点不计。"]
    return _st(r, "string.word_count", z, q, "num", str(sum(per)), st, "easy" if len(per) == 1 else "medium", unit="个")


# ---------------------------------------------------------------- sentence count
SC_EN = ["How many sentences are in the following paragraph?", "Count the sentences in this text.", "Paragraph:\n{body}\n\nHow many sentences does it contain?",
         "How many separate sentences make up the passage below?", "Determine the number of sentences in the text that follows.", "What is the sentence count of this paragraph?"]
SC_ZH = ["下面这段话一共有几个句子？", "数一数下文包含多少个句子。", "段落：\n{body}\n\n这段话由几个句子组成？", "请统计以下文字中句子的数量。", "下面的段落共有多少句话？", "这段文字里有几句话？"]


def s_sentence_count(r, z):
    n = r.randint(2, 6)
    if z == "en":
        sents = en_passage(r, n, hand_p=0.6)
        sents = [s[:-1] + "!" if r.random() < 0.15 else s for s in sents]
        text = " ".join(sents)
        heads = [" ".join(s.split()[:2]) for s in sents]
        st = [f"Sentences start with: " + "; ".join(f"\"{h} ...\"" for h in heads) + ".", f"That is {n} sentences."]
    else:
        segs = []
        while len(segs) < n:
            sg = zh_seg(r, hand_p=0.4)
            if sg not in segs:
                segs.append(sg)
        sents = [zh_join(s, end=r.choice(["。", "。", "。", "！"])) for s in segs]
        text = "".join(sents)
        heads = [s.split()[0] for s in segs]
        st = ["各句开头：" + "、".join(f"“{h}……”" for h in heads) + "。", f"共 {n} 句。"]
    q = _q(r, z, SC_EN, SC_ZH, text, body=text)
    return _st(r, "string.sentence_count", z, q, "num", str(n), st, "easy" if n <= 3 else "medium")


# ---------------------------------------------------------------- longest word
LW_EN = ["What is the longest word in the following sentence?", "Which word in this sentence has the most letters?", "Find the longest word in the text below.",
         "Sentence: {body}\n\nWhich word is the longest?", "Identify the word with the greatest number of letters in this sentence:", "Which is the longest word here?"]
LW_ZH = ["下面这句话（已用空格分词）中，哪个词最长？", "在下列分好词的句子里，字数最多的词是哪个？", "找出下面句子中最长的词语（以空格分词）。", "句子：{body}\n\n其中最长的词是哪个？",
         "以空格为分隔，这句话中哪个词的字数最多？", "下面句子里最长的那个词是什么？"]
LW_ZH_EN = ["下面这句英文中最长的单词是哪个？", "找出以下英文句子里字母最多的单词。", "英文句子：{body}\n\n其中哪个单词最长？", "请指出下列英文句子中字母数最多的单词。",
            "在下面的英文句子里，哪个词的字母最多？", "这句英文中最长的那个单词是什么？"]


def s_longest(r, z):
    if z == "en" or r.random() < 0.25:
        s = en_sent(r, hand_p=0.004)
        ws = en_words(s)
        q = _q(r, z, LW_EN, LW_ZH_EN, s, body=s)
    else:
        s = zh_seg(r, hand_p=0.004, comma_ok=False)
        ws = s.split()
        q = _q(r, z, LW_EN, LW_ZH, s, body=s)
    L = [len(w.replace("'", "")) for w in ws]
    m = max(L)
    if L.count(m) > 1:
        return None
    gold = ws[L.index(m)]
    st = [tl(z, "Lengths: " + ", ".join(f"{w} {l}" for w, l in zip(ws, L)) + ".", "长度：" + "，".join(f"{w} {l}" for w, l in zip(ws, L)) + "。"),
          tl(z, r.choice([f"The unique maximum is {m}: {gold}.", f"{gold} is the only word with {m} letters."]), f"最长的是 {gold}（{m} 个{'字母' if gold.isascii() else '字'}）。")]
    return _st(r, "string.longest_word", z, q, "text", gold, st, "easy" if len(ws) <= 6 else "medium")


# ---------------------------------------------------------------- acronym
AC_A = ["national", "global", "central", "regional", "advanced", "open", "public", "digital", "urban", "rural", "coastal", "northern", "southern",
        "international", "modern", "applied", "joint", "independent", "local", "creative", "marine", "solar", "rapid", "young", "green", "united",
        "eastern", "western", "royal", "civic", "federal", "metropolitan", "alpine", "pacific", "atlantic", "arctic", "tropical", "continental",
        "community", "student", "senior", "virtual", "mobile", "sustainable", "clinical", "industrial", "cultural", "scientific"]
AC_B = ["ocean", "health", "energy", "water", "climate", "transport", "science", "language", "music", "data", "food", "forest", "space", "housing",
        "education", "safety", "wildlife", "design", "software", "history", "art", "river", "soil", "weather", "trade", "youth", "sports", "media",
        "robotics", "nutrition", "tourism", "archive", "heritage", "fisheries", "aviation", "railway", "library", "mountain", "desert", "garden",
        "network", "security", "chemistry", "physics", "geology", "astronomy", "theater", "film", "craft", "mapping", "farming", "coffee"]
AC_C = ["research", "development", "planning", "monitoring", "policy", "support", "training", "testing", "exchange", "network", "management", "innovation",
        "studies", "outreach", "analysis", "operations", "standards", "learning", "advisory", "rescue", "survey", "observation"]
AC_D = ["council", "institute", "agency", "society", "association", "center", "foundation", "office", "board", "alliance", "program", "laboratory", "service", "league"]
AC_EN = ["What acronym is formed from the first letters of \"{body}\"? Use capital letters.", "Form an acronym from the initial letter of each word: {body}",
         "Take the first letter of every word in \"{body}\" and write them together in uppercase.", "What is the uppercase abbreviation made of the initials of: {body}?",
         "Write the acronym (initials, all caps) for the phrase below.", "Build the acronym of this name by joining the capitalized first letter of each word:"]
AC_ZH = ["取英文短语“{body}”中每个单词的首字母并大写，组成的缩写是什么？", "把下面短语各单词的首字母连起来（大写），得到什么缩写？", "请写出下列英文名称的首字母缩写（全大写）：",
         "“{body}”的首字母缩写（大写）是什么？", "用每个单词的第一个字母组成大写缩写：{body}", "下面这个英文机构名称的首字母缩写是什么？"]


def s_acronym(r, z):
    ws = [r.choice(AC_A)]
    if r.random() < 0.35:
        ws.append(r.choice([w for w in AC_A if w != ws[0]]))
    ws.append(r.choice(AC_B))
    if r.random() < 0.4:
        ws.append(r.choice([w for w in AC_B if w not in ws]))
    if r.random() < 0.6:
        ws.append(r.choice(AC_C))
    ws.append(r.choice(AC_D))
    style = r.choice(["lower", "title", "title"])
    phrase = " ".join(w.capitalize() if style == "title" else w for w in ws)
    gold = "".join(w[0].upper() for w in ws)
    q = _q(r, z, AC_EN, AC_ZH, phrase, body=phrase)
    st = [tl(z, "Initials: " + ", ".join(f"{w} → {w[0].upper()}" for w in phrase.split()) + ".", "首字母：" + "，".join(f"{w} → {w[0].upper()}" for w in phrase.split()) + "。")]
    return _st(r, "string.acronym", z, q, "text", gold, st if r.random() < 0.8 else [], "easy")


# ---------------------------------------------------------------- caesar shift
CS_EN = {"enc": ["Apply a Caesar shift of {k} to the text below: move every letter {k} places forward in the alphabet, wrapping from z to a. Leave spaces unchanged.",
                 "Encode \"{body}\" with a Caesar cipher, shifting each letter forward by {k} (z wraps around to a).", "Shift each letter of the following text {k} positions forward in the alphabet (wrap around after z):",
                 "Using a Caesar cipher with key {k} (shift letters forward, wrapping around), encrypt: {body}", "Replace every letter with the letter {k} places after it in the alphabet (after z comes a): {body}",
                 "What is \"{body}\" after a forward Caesar shift of {k}?"],
         "dec": ["The text below was encoded by shifting every letter {k} places forward in the alphabet (wrapping z to a). Decode it.",
                 "Decrypt this Caesar cipher (each letter was shifted forward by {k}): {body}", "Shift each letter of the following text {k} positions BACK in the alphabet (wrap around before a):",
                 "\"{body}\" was produced with a Caesar shift of {k}. What was the original text?", "Undo a forward Caesar shift of {k} on the text below (spaces unchanged):",
                 "Move every letter of \"{body}\" back by {k} places in the alphabet, wrapping from a to z. What do you get?"]}
CS_ZH = {"enc": ["用凯撒密码加密下面的文本：每个字母在字母表中向后移 {k} 位（z 之后回到 a），空格不变。", "把“{body}”中每个字母向后移动 {k} 位（循环移位），结果是什么？",
                 "对下列英文做位移为 {k} 的凯撒加密（字母向后移，超过 z 从 a 重新开始）：", "密钥为 {k} 的凯撒密码（字母后移）把“{body}”加密成什么？",
                 "将下面每个字母替换为字母表中它后面第 {k} 个字母（z 后接 a）：{body}", "把以下文本的字母循环后移 {k} 位："],
         "dec": ["下面的文本是把每个字母向后移 {k} 位（循环）得到的，请解密。", "解密这段凯撒密码（加密时每个字母后移了 {k} 位）：{body}", "把下列文本中每个字母在字母表中向前移 {k} 位（a 之前回到 z）：",
                 "“{body}”是用位移 {k} 的凯撒密码加密的，原文是什么？", "对下面的密文做逆向凯撒位移 {k}（字母前移，空格不变）：", "将“{body}”中每个字母前移 {k} 位，得到什么？"]}


def _shift(s, k):
    return "".join(chr((ord(c) - 97 + k) % 26 + 97) if "a" <= c <= "z" else c for c in s)


def s_caesar(r, z):
    ws = r.sample(VOCAB_EN, r.choice([1, 2, 2, 2, 3, 3]))
    plain = " ".join(ws)
    if len(plain) > 32:
        return None
    k = r.randint(1, 25)
    enc = r.random() < 0.6
    src, gold = (plain, _shift(plain, k)) if enc else (_shift(plain, k), plain)
    q = _q(r, z, CS_EN["enc" if enc else "dec"], CS_ZH["enc" if enc else "dec"], src, k=k, body=src)
    w0 = src.split()[0]
    mp = jn(z, (f"{c}→{_shift(c, k if enc else -k)}" for c in w0[:6]))
    st = [tl(z, f"Shift {'forward' if enc else 'back'} by {k}: {mp}{' …' if len(w0) > 6 else ''}.", f"{'后移' if enc else '前移'} {k} 位：{mp}{'……' if len(w0) > 6 else ''}。"),
          tl(z, f"Applying this to every letter gives {gold}.", f"对所有字母这样处理，得到 {gold}。")]
    return _st(r, "string.caesar", z, q, "text", gold, st, "medium" if k <= 13 else "hard")


# ---------------------------------------------------------------- palindrome check
PAL_WORDS = ["level", "radar", "civic", "kayak", "rotor", "refer", "madam", "racecar", "noon", "stats", "tenet", "deified", "reviver",
             "redder", "solos", "sagas", "minim", "repaper", "rotator", "Hannah", "Anna", "Otto", "Bob"]
PAL_PHRASES = ["Never odd or even", "Step on no pets", "Top spot", "No lemon, no melon", "Was it a car or a cat I saw?", "Taco cat",
               "Madam, in Eden, I'm Adam", "Race car", "Don't nod", "Live not on evil", "Too hot to hoot", "Borrow or rob?", "Murder for a jar of red rum"]
NEAR_PAL = ["levels", "radars", "civics", "kayaks", "rotors", "referee", "madame", "racecars", "noons", "states", "tenets", "revive", "reader",
            "solo", "saga", "rotate", "Hanna", "Never odd or event", "Step on no pet", "Top spots", "No lemon, no melons", "Taco cats"]
ZH_PAL = ["上海自来水来自海上", "山东落花生花落东山", "雾锁山头山锁雾", "天连水尾水连天", "人过大佛寺，寺佛大过人", "客上天然居，居然天上客", "清水池里池水清",
          "静泉山上山泉静", "我为人人，人人为我", "地满红花红满地", "风扇能扇风", "黄山落叶松叶落山黄"]
ZH_NEAR = ["上海自来水来自海边", "山东落花生花落西山", "雾锁山头山锁云", "天连水尾水连地", "清水池里池水凉", "风扇能扇凉风", "我为人人，人人为他"]
PL_EN = {"chr": ["Is the following string a palindrome when spaces, punctuation and capitalization are ignored?", "Ignoring case, spaces and punctuation, does this read the same forwards and backwards?",
                 "Text: \"{body}\"\n\nIs it a palindrome (letters and digits only, case-insensitive)?", "Does \"{body}\" read the same in both directions if you ignore spaces, punctuation and case?",
                 "Check whether the text below is a palindrome, considering only letters and digits and ignoring case.", "Palindrome test (ignore spaces, punctuation and upper/lower case):"],
         "word": ["Read word by word, is the following sequence the same forwards and backwards?", "Is this list of words a word-level palindrome (same sequence when the word order is reversed)?",
                  "Words: {body}\n\nIf you reverse the order of the words, do you get the same sequence?", "Does the word sequence \"{body}\" stay the same when the words are reversed?",
                  "Check whether the following words form a palindrome at the word level (compare whole words, not letters).", "Word-level palindrome check: is the sequence below symmetric?"]}
PL_ZH = {"chr": ["忽略空格、标点和大小写，下面的字符串是回文吗？", "不考虑大小写、空格和标点，这段文字正着读和倒着读一样吗？", "文本：“{body}”\n\n只看字母、数字和汉字（不分大小写），它是回文吗？",
                 "“{body}”去掉空格和标点、忽略大小写后，是否正读反读都相同？", "判断下面的内容是不是回文（忽略标点、空格和大小写）。", "回文判断（标点、空格、大小写都忽略）："],
         "word": ["以词为单位，下面这串词正着读和倒着读一样吗？", "把下列词语的顺序倒过来，得到的序列和原来相同吗？", "词语序列：{body}\n\n按词倒序后是否与原序列一致？",
                  "“{body}”在词的层面上是回文吗？", "判断下面这组词是否构成以词为单位的回文。", "按整词比较（不是按字母），这组词是对称的吗？"]}


def _norm_pal(s):
    return "".join(ch.lower() for ch in s if ch.isalnum())


def s_palindrome(r, z):
    k = _wpick(r, [("num", 4), ("word", 4), ("code", 1.5), ("real", 0.02)])
    if k == "word":
        pool = r.choice(DD_POOLS_ZH) if (z == "zh" and r.random() < 0.6) else r.choice(DD_POOLS_EN + [VOCAB_EN])
        sep = " "
        half = [r.choice(pool) for _ in range(r.randint(3, 4) if len(pool) < 30 else r.randint(2, 4))]
        seq = half + ([r.choice(pool)] if r.random() < 0.5 else []) + half[::-1]
        if r.random() < 0.5:
            i = r.randrange(len(seq))
            alt = r.choice(pool)
            seq = seq[:i] + [alt] + seq[i + 1:]
            if r.random() < 0.3:
                seq = seq[:len(seq) // 2] + seq[len(seq) // 2:][::-1] if len(seq) > 3 else seq
        body = sep.join(seq)
        gold = seq == seq[::-1]
        q = _q(r, z, PL_EN["word"], PL_ZH["word"], body, body=body)
        st = [tl(z, f"Reversed word order: {' '.join(seq[::-1])}.", f"倒序后：{' '.join(seq[::-1])}。"),
              tl(z, "It matches the original." if gold else "It differs from the original.", "与原序列相同。" if gold else "与原序列不同。")]
        return _st(r, "string.palindrome", z, q, "yesno", gold, st, "easy")
    if k == "num":
        half = str(r.randint(1, 9)) + "".join(str(r.randint(0, 9)) for _ in range(r.randint(2, 5)))
        s = half + (str(r.randint(0, 9)) if r.random() < 0.5 else "") + half[::-1]
        if r.random() < 0.5:
            i = r.randrange(len(s))
            s = s[:i] + str((int(s[i]) + r.randint(1, 9)) % 10) + s[i + 1:]
            if s[0] == "0":
                s = "1" + s[1:]
        body = s
    elif k == "code":
        al = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
        half = "".join(r.choice(al) for _ in range(r.randint(3, 5)))
        s = half + (r.choice(al) if r.random() < 0.5 else "") + half[::-1]
        if r.random() < 0.5:
            i = r.randrange(len(s))
            s = s[:i] + r.choice([c for c in al if c != s[i]]) + s[i + 1:]
        if r.random() < 0.5:
            s = "".join(c.lower() if r.random() < 0.4 else c for c in s)
        if r.random() < 0.4 and len(s) > 3:
            m = len(s) // 2
            s = s[:m] + r.choice(["-", " ", "."]) + s[m:]
        body = s
    else:
        if z == "zh" and r.random() < 0.6:
            body = r.choice(ZH_PAL + ZH_NEAR)
        else:
            body = r.choice(PAL_WORDS + PAL_PHRASES + NEAR_PAL)
    nm = _norm_pal(body)
    gold = nm == nm[::-1]
    q = _q(r, z, PL_EN["chr"], PL_ZH["chr"], body, body=body)
    diffs = [i for i in range(len(nm) // 2) if nm[i] != nm[-1 - i]]
    st = [tl(z, f"Normalized: {nm}; reversed: {nm[::-1]}.", f"规范化后：{nm}；倒过来：{nm[::-1]}。"),
          tl(z, "They are identical." if gold else f"Position {diffs[0] + 1} from each end differs ({nm[diffs[0]]} vs {nm[-1 - diffs[0]]}).",
             "两者完全相同。" if gold else f"从两端数第 {diffs[0] + 1} 个字符不同（{nm[diffs[0]]} 与 {nm[-1 - diffs[0]]}）。")]
    return _st(r, "string.palindrome", z, q, "yesno", gold, st, "easy")


# ---------------------------------------------------------------- dedupe keeping order
DD_EN = ["Remove the duplicates from this list, keeping the first occurrence of each item in its original order: {body}",
         "List each distinct item once, in the order it first appears: {body}", "Deduplicate the following list while preserving order: {body}",
         "Items: {body}\n\nWrite the list with repeated items removed (keep the first time each one appears).", "Here is a list with repeats: {body}. Give the unique items in first-seen order.",
         "Drop every repeated entry from the list below, keeping the original order of first appearances: {body}"]
DD_ZH = ["去掉下面列表中的重复项，保留每项第一次出现的位置和顺序：{body}", "按首次出现的顺序列出下列各项（每项只写一次）：{body}", "对以下列表去重，并保持原有顺序：{body}",
         "列表：{body}\n\n删除重复的项，只保留第一次出现的。", "下面的列表里有重复的元素：{body}。请按首次出现顺序写出不重复的元素。", "把下列清单去重（保留首次出现，顺序不变）：{body}"]
DD_POOLS_EN = [EN_CITIES, EN_FRUITS, EN_NAMES, ["red", "blue", "green", "yellow", "purple", "orange", "black", "white", "pink", "brown", "gray", "teal", "navy", "gold"],
               ["cat", "dog", "horse", "rabbit", "goat", "sheep", "duck", "goose", "fox", "owl", "bear", "deer", "wolf", "frog", "otter", "panda"], CW]
DD_POOLS_ZH = [ZH_CITIES, ZH_FRUITS, ZH_NAMES, ["红色", "蓝色", "绿色", "黄色", "紫色", "橙色", "黑色", "白色", "粉色", "棕色", "灰色"],
               ["小猫", "小狗", "兔子", "山羊", "绵羊", "鸭子", "狐狸", "熊猫", "老虎", "狮子", "大象", "猴子", "松鼠", "孔雀"], ZH_BY_LEN[2]]


def s_dedupe(r, z):
    pool = r.choice(DD_POOLS_EN if z == "en" else DD_POOLS_ZH)
    if z == "zh" and r.random() < 0.15:
        pool = r.choice(DD_POOLS_EN)
    base = r.sample(pool, r.randint(3, 6))
    items = list(base)
    for _ in range(r.randint(2, 5)):
        items.insert(r.randint(0, len(items)), r.choice(base))
    gold = list(dict.fromkeys(items))
    sep = r.choice([", ", ", ", "; ", " | "]) if z == "en" else r.choice(["、", "，", ", "])
    body = sep.join(items)
    if r.random() < 0.25:
        body = "[" + ", ".join(json.dumps(x, ensure_ascii=False) for x in items) + "]"
    q = r.choice(DD_EN if z == "en" else DD_ZH).format(body=body)
    seen, rep = set(), []
    for i, x in enumerate(items):
        if x in seen:
            rep.append(f"{x}@{i + 1}")
        seen.add(x)
    st = [tl(z, "Repeats removed (item@position): " + ", ".join(rep) + ".", "删去的重复项（项@位置）：" + "、".join(rep) + "。")]
    return _st(r, "string.dedupe", z, q, "list", gold, st, "easy" if len(items) <= 7 else "medium", list_ordered=True)


# ---------------------------------------------------------------- extract numbers
EX_T_EN = ["The train left at {h} and arrived {m} minutes later with {p} passengers on board.", "She bought {a} apples, {b} pears and {c} oranges for {e} dollars.",
           "Our team scored {a} points in the first half and {b} in the second, in front of {p} fans.", "The recipe needs {a} eggs, {g} grams of flour and {g2} ml of milk.",
           "Room {r} is on floor {c}, next to room {r2}.", "The hike was {d} km long and took {a} hours, with a {m} minute break.",
           "In {y}, the town had {p} residents and {a} schools.", "He ran {a} laps in {m} minutes and drank {b} cups of water.",
           "The parcel weighs {d} kg and costs {e} dollars to ship.", "Bus {r} leaves every {m} minutes from stop {a}.",
           "The library lent {p} books on Monday and {p2} on Tuesday.", "A ticket costs {e} dollars for adults and {e2} for children.",
           "The class of {s} students raised {p} dollars in {c} weeks.", "The bridge is {p} meters long and {a} meters high.",
           "We waited {m} minutes, then drove {d} km to gate {a}.", "The garden has {a} rows with {s} plants in each row.",
           "The museum opened in {y} and welcomed {p} visitors last year.", "Mix {g} grams of sugar with {c} cups of water and boil for {m} minutes.",
           "Flight {r} departs at gate {a} and lands after {m} minutes in the air.", "The shop sold {s} umbrellas on Monday and {s2} on Tuesday at {e} dollars each.",
           "Lena read for {a} days and finished {p} pages of a {pbig} page novel.", "The tank holds {g} liters and fills at {d} liters per minute.",
           "There are {s} houses on the street, numbered from {a} to {ab}.", "The concert had {p} seats, and {p2} tickets were sold by {y}.",
           "Our hotel room was number {r}, and breakfast cost {e2} dollars.", "The car used {d} liters of fuel for {g} km of driving."]
EX_T_ZH = ["小王买了{a}斤苹果和{b}斤香蕉，一共花了{e}元。", "这列火车早上{h}点出发，运行{m}分钟后到站，车上有{p}名乘客。", "我们年级有{p}名同学，其中{sp}人参加了{y}年的运动会。",
           "这本书共{p}页，我已经读了{pp}页。", "他每天跑步{d}公里，坚持了{m}天。", "会议室在{c}楼{r}号房间，可以坐{s}个人。", "这座桥长{p}米，高{a}米，建于{y}年。",
           "妈妈做蛋糕用了{a}个鸡蛋、{g}克面粉和{g2}毫升牛奶。", "图书馆周一借出{p}本书，周二借出{p2}本。", "包裹重{d}千克，运费{e}元。",
           "{y}年这个小镇有{p}位居民和{a}所学校。", "公交{r}路每隔{m}分钟发一班车。", "比赛上半场我们得了{a}分，下半场得了{b}分，观众有{p}人。", "门票成人{e}元，儿童{e2}元。",
           "我们走了{d}公里，中间休息了{m}分钟。", "花园里有{a}行花，每行{s}株，其中{sp}株已经开花。", "这趟航班{h}点起飞，飞行{m}分钟，机上有{p}名乘客。",
           "小区里有{s}栋楼，每栋{fl}层，共住着{p}户人家。", "他花了{e}元买了{a}本笔记本和{b}支笔。", "水箱能装{g}升水，每分钟注入{d}升。", "这次考试满分{full}分，{zname}考了{score}分，比上次多了{c}分。",
           "{zname}老师带着{s}名学生参观了{y}年建成的博物馆。", "这辆车行驶了{g}公里，用了{d}升油。", "商店第一天卖出{s}把伞，第二天卖出{s2}把，每把{e}元。", "这家店上午卖出{s}杯奶茶，下午卖出{s2}杯，每杯{e2}元。", "气温从{t1}度升到了{t2}度，湿度是百分之{s}。"]
EXN_EN = ["List all the numbers that appear in the following sentence, in order.", "Extract every number from this text, in the order they appear:",
          "Which numbers occur in the sentence below? List them from left to right.", "Sentence: {body}\n\nWrite down all the numbers it contains, in order.",
          "Pull out the numeric values from the text below, keeping their order.", "What numbers are mentioned in this sentence? Give them in order of appearance."]
EXN_ZH = ["按顺序列出下面这句话中出现的所有数字。", "从以下文字中提取全部数字，保持出现顺序：", "下面的句子里出现了哪些数？请从左到右列出。", "句子：{body}\n\n其中出现的数字依次是哪些？",
          "把下列文本中的数值按出现顺序提取出来。", "这句话里提到了哪些数字？按出现先后写出。"]


def s_extract_numbers(r, z):
    t = r.choice(EX_T_EN if z == "en" else EX_T_ZH)
    vals = dict(h=r.randint(5, 11), m=r.randint(5, 95), p=r.randint(100, 9000), a=r.randint(2, 99), b=r.randint(2, 99), c=r.randint(2, 12),
                e=f"{r.randint(2, 99)}.{r.randint(1, 9)}0".rstrip("0") if r.random() < 0.5 else str(r.randint(3, 200)),
                e2=f"{r.randint(1, 40)}.5" if r.random() < 0.5 else str(r.randint(1, 60)), g=r.randint(50, 900), g2=r.randint(50, 900),
                r=r.randint(10, 999), r2=r.randint(10, 999), d=f"{r.randint(1, 40)}.{r.randint(1, 9)}" if r.random() < 0.5 else str(r.randint(1, 60)),
                y=r.randint(1950, 2024), s=r.randint(10, 99), p2=r.randint(100, 9000), s2=r.randint(10, 90), t1=r.randint(-5, 30),
                full=r.choice([100, 120, 150]), fl=r.randint(5, 33))
    vals["ab"] = vals["a"] + r.randint(1, 12)
    vals["sp"] = r.randint(1, vals["s"] - 1)
    vals["zname"] = r.choice(ZH_NAMES)
    vals["pp"] = r.randint(1, vals["p"] - 1)
    vals["pbig"] = vals["p"] + r.randint(1, 500)
    vals["t2"] = vals["t1"] + r.randint(1, 12)
    vals["score"] = r.randint(vals["full"] // 2, vals["full"])
    s = t.format(**vals)
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if len(nums) < 2:
        return None
    q = _q(r, z, EXN_EN, EXN_ZH, s, body=s)
    st = [tl(z, f"Reading left to right: {', '.join(nums)}.", f"从左到右依次是：{'、'.join(nums)}。")] if r.random() < 0.6 else []
    return _st(r, "string.extract_numbers", z, q, "list", nums, st, "easy", list_ordered=True)


# ---------------------------------------------------------------- full-width / half-width (zh)
FW_PRE = ["订单号：", "型号：", "房间号：", "航班号：", "快递单号：", "产品编号：", "座位号：", "车次：", "会员编号：", "批次号：", "货号：", "密码提示：", ""]
FW_ZH = {"f2h": ["把下面字符串中的全角字母和数字转换成半角（其他字符不变）：", "将以下内容里的全角英文字母、数字改为半角形式，汉字和中文标点保持不变。", "请把“{body}”中的全角字母和全角数字转成半角。",
                 "全角转半角（只转换字母和数字）：{body}", "把这段文字里的全角字母、数字换成对应的半角字符：", "下面的编号是用全角字符输入的，请把其中的字母和数字改成半角。"],
         "h2f": ["把下面字符串中的半角字母和数字转换成全角（其他字符不变）：", "将以下内容里的英文字母、数字改为全角形式，汉字和中文标点保持不变。", "请把“{body}”中的半角字母和数字转成全角。",
                 "半角转全角（只转换字母和数字）：{body}", "把这段文字里的半角字母、数字换成对应的全角字符：", "请把下面编号中的字母和数字都写成全角。"]}


def _to_full(s):
    return "".join(chr(ord(c) + 0xFEE0) if c.isascii() and c.isalnum() else c for c in s)


def _to_half(s):
    return "".join(chr(ord(c) - 0xFEE0) if 0xFF10 <= ord(c) <= 0xFF5A and chr(ord(c) - 0xFEE0).isalnum() else c for c in s)


def s_fullwidth(r, z):
    al = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz0123456789"
    tok = "".join(r.choice(al) for _ in range(r.randint(3, 10)))
    if r.random() < 0.3:
        tok = tok[:len(tok) // 2] + "-" + tok[len(tok) // 2:]
    pre = r.choice(FW_PRE)
    half = pre + tok
    f2h = r.random() < 0.6
    src, gold = (_to_full(half), half) if f2h else (half, _to_full(half))
    if _to_half(_to_full(half)) != half or src == gold:
        return None
    q = _q(r, z, FW_ZH["h2f"], FW_ZH["h2f"], src, body=src) if not f2h else _q(r, z, FW_ZH["f2h"], FW_ZH["f2h"], src, body=src)
    chg = [c for c in src if (c != _to_half(c)) if f2h] if f2h else [c for c in src if c != _to_full(c)]
    st = [f"需要转换的字符共 {len(chg)} 个：" + "、".join(f"{c}→{_to_half(c) if f2h else _to_full(c)}" for c in chg[:5]) + ("……" if len(chg) > 5 else "") + "；"
          + ("“-”和" if "-" in tok else "") + "其余字符保持不变。"]
    return _st(r, "string.fullwidth", z, q, "text", gold, st, "easy")


# ======================================================================================================================
# registry
# ======================================================================================================================
def _safe(fn):
    def w(rng, lang):
        try:
            it = fn(rng, lang)
            if it is not None:
                v = fmt_item.validate(it)
                if v:
                    STATS["invalid:" + it["task"] + ":" + v] += 1
                    return None
            return it
        except Exception as e:  # noqa
            STATS["exception:" + fn.__name__ + ":" + type(e).__name__] += 1
            if os.environ.get("GEN_CODETABLE_RAISE"):
                raise
            return None
    w.__name__ = fn.__name__
    return w


_BOTH = ("en", "zh")
GENERATORS = {
    "code_io.output": dict(fn=_safe(gen_code_output), langs=_BOTH, weight=4.0),
    "code_io.return_value": dict(fn=_safe(gen_code_return), langs=_BOTH, weight=2.0),
    "code_io.first_line": dict(fn=_safe(gen_code_firstline), langs=_BOTH, weight=1.0),
    "code_io.line_count": dict(fn=_safe(gen_code_linecount), langs=_BOTH, weight=0.6),
    "table.lookup": dict(fn=_safe(t_lookup), langs=_BOTH, weight=1.0),
    "table.extreme": dict(fn=_safe(t_extreme), langs=_BOTH, weight=1.2),
    "table.aggregate": dict(fn=_safe(t_aggregate), langs=_BOTH, weight=1.5),
    "table.count": dict(fn=_safe(t_count), langs=_BOTH, weight=1.2),
    "table.percent": dict(fn=_safe(t_percent), langs=_BOTH, weight=0.8),
    "table.topk": dict(fn=_safe(t_topk), langs=_BOTH, weight=1.0),
    "table.filter": dict(fn=_safe(t_filter), langs=_BOTH, weight=1.0),
    "table.derived": dict(fn=_safe(t_derived), langs=_BOTH, weight=0.8),
    "table.groupby": dict(fn=_safe(t_groupby), langs=_BOTH, weight=0.8),
    "table.timetable": dict(fn=_safe(t_timetable), langs=_BOTH, weight=0.8),
    "string.count_char": dict(fn=_safe(s_count_char), langs=_BOTH, weight=1.0),
    "string.count_word": dict(fn=_safe(s_count_word), langs=_BOTH, weight=0.8),
    "string.reverse_words": dict(fn=_safe(s_reverse_words), langs=_BOTH, weight=0.8),
    "string.case_convert": dict(fn=_safe(s_case), langs=_BOTH, weight=0.7),
    "string.kth_word": dict(fn=_safe(s_kth_word), langs=_BOTH, weight=0.7),
    "string.sort_by_length": dict(fn=_safe(s_sort_len), langs=_BOTH, weight=0.7),
    "string.remove_vowels": dict(fn=_safe(s_remove_vowels), langs=_BOTH, weight=0.6),
    "string.word_count": dict(fn=_safe(s_word_count), langs=_BOTH, weight=0.8),
    "string.sentence_count": dict(fn=_safe(s_sentence_count), langs=_BOTH, weight=0.6),
    "string.longest_word": dict(fn=_safe(s_longest), langs=_BOTH, weight=0.7),
    "string.acronym": dict(fn=_safe(s_acronym), langs=_BOTH, weight=0.4),
    "string.caesar": dict(fn=_safe(s_caesar), langs=_BOTH, weight=0.6),
    "string.palindrome": dict(fn=_safe(s_palindrome), langs=_BOTH, weight=0.3),
    "string.dedupe": dict(fn=_safe(s_dedupe), langs=_BOTH, weight=0.7),
    "string.extract_numbers": dict(fn=_safe(s_extract_numbers), langs=_BOTH, weight=0.7),
    "string.fullwidth": dict(fn=_safe(s_fullwidth), langs=("zh",), weight=0.4),
}


# ======================================================================================================================
# self-test
# ======================================================================================================================
def _selftest(n, seed, only=None, show=2, mix_n=20000):
    import random
    rows = []
    allitems = []
    diffs = collections.Counter()
    for task, g in GENERATORS.items():
        if only and not any(task.startswith(o) for o in only):
            continue
        for lang in g["langs"]:
            r = random.Random(f"{seed}:{task}:{lang}")
            items, att, bad = [], 0, collections.Counter()
            t0 = time.time()
            while len(items) < n and att < 30 * n:
                att += 1
                it = g["fn"](r, lang)
                if it is None:
                    continue
                v = fmt_item.validate(it)
                if v:
                    bad[v] += 1
                    if bad[v] <= 2:
                        print("VALIDATE FAIL", task, lang, v, json.dumps(it, ensure_ascii=False)[:600])
                if it["task"] != task or it["lang"] != lang or it["family"] != task.split(".")[0]:
                    bad["task_mismatch"] += 1
                items.append(it)
            dt = time.time() - t0
            qs = [it["question"] + "\x00" + json.dumps(it.get("choices"), ensure_ascii=False) for it in items]
            dup = 1 - len(set(qs)) / max(1, len(qs))
            dd = collections.Counter(it["difficulty"] for it in items)
            diffs.update({k: v * g["weight"] / max(1, len(items)) for k, v in dd.items()})
            nst = sum(len(it["steps"]) for it in items) / max(1, len(items))
            rows.append((task, lang, len(items), 100 * (1 - len(items) / max(1, att)), 100 * dup, len(items) / max(dt, 1e-9), sum(bad.values()), nst,
                         dd["easy"] / max(1, len(items))))
            for it in r.sample(items, min(show, len(items))):
                allitems.append(it)
    print(f"\n{'task':28s} {'lang':4s} {'n':>6s} {'rej%':>6s} {'dup%':>6s} {'it/s':>8s} {'valfail':>7s} {'steps':>5s} {'easy%':>5s}")
    for t in rows:
        print(f"{t[0]:28s} {t[1]:4s} {t[2]:6d} {t[3]:6.1f} {t[4]:6.2f} {t[5]:8.0f} {t[6]:7d} {t[7]:5.1f} {100 * t[8]:5.0f}")
    tot = sum(diffs.values())
    print("\nweighted difficulty mix:", {k: f"{100 * v / tot:.1f}%" for k, v in diffs.items()})
    print("internal stats:", dict(STATS))
    for m in MISMATCH[:5]:
        print("== MISMATCH/EXEC_FAIL", m[0], "\n" + m[1], "\nEXP:", repr(m[2]), "\nGOT:", repr(m[3]))
    # whole-mix throughput
    if mix_n and not only:
        r = random.Random(seed)
        keys = [(t, l) for t, g in GENERATORS.items() for l in g["langs"]]
        ws = [GENERATORS[t]["weight"] / len(GENERATORS[t]["langs"]) for t, l in keys]
        t0 = time.time()
        got = 0
        while got < mix_n:
            t, l = r.choices(keys, ws)[0]
            if GENERATORS[t]["fn"](r, l) is not None:
                got += 1
        print(f"\nwhole mix: {mix_n / (time.time() - t0):.0f} items/s (incl. rejects, one core)")
    print("\n" + "#" * 100 + "\nEXAMPLES")
    for it in allitems:
        print("\n" + "=" * 100)
        print(f"[{it['task']} | {it['lang']} | {it['atype']} | {it['difficulty']}]" + (f" unit={it.get('unit')}" if it.get("unit") else ""))
        print(it["question"])
        if it.get("choices"):
            for i, c in enumerate(it["choices"]):
                print(f"   ({chr(65 + i)}) {c}")
        print("STEPS:")
        for s in it["steps"]:
            print("  -", s)
        print("GOLD:", json.dumps(it["gold"], ensure_ascii=False), ("aliases=" + json.dumps(it["aliases"], ensure_ascii=False)) if it.get("aliases") else "")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", default="", help="comma-separated task prefixes")
    ap.add_argument("--show", type=int, default=2)
    ap.add_argument("--mix", type=int, default=20000)
    a = ap.parse_args()
    _selftest(a.n, a.seed, [x for x in a.only.split(",") if x] or None, a.show, a.mix)
