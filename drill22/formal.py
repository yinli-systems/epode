"""Executing formal statements in the head: predicate-logic translation, truth tables, validity, counting and probability
by enumeration, number theory, and what a Python snippet prints. Every answer is computed here: a truth table over all
models, a brute-force count, or the snippet actually run. Wrong options are the classic confusions, and each is checked
to be different in meaning from the answer (not just in spelling)."""
import itertools, math
from fractions import Fraction as Fr
from core import fam, item, names

GROUPS = [('D', 'doctors'), ('P', 'pilots'), ('G', 'gardeners'), ('C', 'chefs'), ('M', 'musicians'), ('T', 'tailors'), ('F', 'farmers'), ('L', 'lawyers'), ('N', 'nurses'), ('A', 'architects')]
ACTS = [('r', 'read poetry'), ('k', 'keep bees'), ('v', 'vote early'), ('j', 'jog daily'), ('b', 'bake bread'), ('h', 'hike'), ('c', 'play chess'), ('o', 'own boats'), ('s', 'sing'), ('w', 'write letters')]
# (text with S and W, quantifier, body) ; body over booleans s, w
FORMS = {'some': ('Some {S} {W}.', 'E', lambda s, w: s and w), 'all': ('All {S} {W}.', 'A', lambda s, w: (not s) or w),
         'no': ('No {S} {W}.', 'A', lambda s, w: (not s) or (not w)), 'notall': ('Not all {S} {W}.', 'E', lambda s, w: s and not w),
         'only': ('Only {S} {W}.', 'A', lambda s, w: (not w) or s), 'somenot': ('Some {S} do not {W}.', 'E', lambda s, w: s and not w)}
BODIES = [('{S}x {and} {W}x', lambda s, w: s and w), ('{S}x {imp} {W}x', lambda s, w: (not s) or w), ('{S}x {or} {W}x', lambda s, w: s or w),
          ('{S}x {and} {not}{W}x', lambda s, w: s and not w), ('{S}x {imp} {not}{W}x', lambda s, w: (not s) or (not w)), ('{W}x {imp} {S}x', lambda s, w: (not w) or s),
          ('{not}{S}x {imp} {W}x', lambda s, w: s or w), ('{not}{S}x {and} {W}x', lambda s, w: (not s) and w)]
MODELS = [m for n in (1, 2, 3) for m in itertools.product([(a, b) for a in (0, 1) for b in (0, 1)], repeat=n)]


def meaning(q, body):
    return tuple((any if q == 'E' else all)(body(s, w) for s, w in m) for m in MODELS)


@fam('formal')
def sentence_to_predicate_logic(rng):
    (S, sn), (W, wn) = rng.choice(GROUPS), rng.choice(ACTS); W = W.upper() if W.upper() != S else 'Q'
    kind = rng.choice(list(FORMS)); text, q0, b0 = FORMS[kind]; target = meaning(q0, b0)
    sym = rng.choice([dict(E='∃x', A='∀x', **{'and': '∧', 'or': '∨', 'imp': '→', 'not': '¬'}), dict(E='(∃x)', A='(∀x)', **{'and': '•', 'or': '∨', 'imp': '⊃', 'not': '~'})])
    show = lambda q, b: f"{sym[q]}({b.format(S=S, W=W, **sym)})"
    cands = [(show(q, b), meaning(q, f)) for q in 'EA' for b, f in BODIES]
    right = [c for c, m in cands if m == target]; wrong = [c for c, m in cands if m != target]
    a = rng.choice(right); rng.shuffle(wrong)
    sent = text.format(S=sn, W=wn)
    why = {'some': 'there is at least one thing that is both', 'all': 'whatever is in the first group is in the second', 'no': 'whatever is in the first group is not in the second',
           'notall': 'there is at least one member of the first group that is not in the second', 'only': 'whatever is in the second group is in the first',
           'somenot': 'there is at least one member of the first group that is not in the second'}[kind]
    q = f'Let {S}x mean "x is one of the {sn}" and {W}x mean "x is one of those who {wn}". Which formula of predicate logic says: "{sent}"'
    return item(q, [f'"{sent}" says that {why}.'], a, wrong[:9], kind='text')


def rand_formula(rng, depth, vs):
    if depth == 0 or rng.random() < .25:
        v = rng.choice(vs); return (v, lambda e, v=v: e[v])
    op = rng.choice(['and', 'or', 'imp', 'not', 'iff'])
    if op == 'not':
        s, f = rand_formula(rng, depth - 1, vs); return (f'¬{s}' if len(s) == 1 else f'¬({s})', lambda e, f=f: not f(e))
    (s1, f1), (s2, f2) = rand_formula(rng, depth - 1, vs), rand_formula(rng, depth - 1, vs)
    while s2 == s1 or s2 == f'¬{s1}' or s1 == f'¬{s2}': s2, f2 = rand_formula(rng, max(depth - 1, 1), vs)      # no p ∧ p, no p → ¬p fillers
    p = lambda s: s if len(s) <= 2 else f'({s})'
    if op == 'and': return (f'{p(s1)} ∧ {p(s2)}', lambda e: f1(e) and f2(e))
    if op == 'or': return (f'{p(s1)} ∨ {p(s2)}', lambda e: f1(e) or f2(e))
    if op == 'imp': return (f'{p(s1)} → {p(s2)}', lambda e: (not f1(e)) or f2(e))
    return (f'{p(s1)} ↔ {p(s2)}', lambda e: f1(e) == f2(e))


def envs(vs):
    return [dict(zip(vs, bits)) for bits in itertools.product([True, False], repeat=len(vs))]


@fam('formal')
def truth_value_of_formula(rng):
    vs = ['p', 'q', 'r']; want = rng.random() < .5
    while True:
        s, f = rand_formula(rng, 3, vs); e = {v: rng.random() < .5 for v in vs}
        if len(s) > 8 and all(v in s for v in vs) and f(e) == want: break
    given = ', '.join(f'{v} is {"true" if e[v] else "false"}' for v in vs)
    return item(f'Suppose {given}. What is the truth value of {s} ?', [], 'true' if want else 'false', ['false' if want else 'true'], kind='text')


@fam('formal')
def formula_kind(rng):
    vs = ['p', 'q']; want = rng.choice(['a tautology', 'a contradiction', 'contingent'])
    for _ in range(4000):
        s, f = rand_formula(rng, 3, vs); col = [f(e) for e in envs(vs)]
        k = 'a tautology' if all(col) else 'a contradiction' if not any(col) else 'contingent'
        if k == want and len(s) > 6 and all(v in s for v in vs): break
    else: return formula_kind(rng)
    rows = '; '.join(f'p={"T" if e["p"] else "F"}, q={"T" if e["q"] else "F"}: {"T" if c else "F"}' for e, c in zip(envs(vs), col))
    return item(f'Is the formula {s} a tautology, a contradiction, or contingent?', [f'Truth table: {rows}.'], want,
                [x for x in ('a tautology', 'a contradiction', 'contingent') if x != want], kind='text')


@fam('formal')
def argument_validity(rng):
    vs = ['p', 'q', 'r']; want = rng.random() < .5
    for _ in range(4000):
        prem = [rand_formula(rng, 2, vs) for _ in range(rng.randint(2, 3))]; con = rand_formula(rng, rng.randint(0, 2), vs)
        if any(len(s) < 3 for s, _ in prem) or len({s for s, _ in prem} | {con[0]}) < len(prem) + 1: continue
        ok = [e for e in envs(vs) if all(f(e) for _, f in prem)]
        if not ok: continue                                   # inconsistent premises: skip, the question would be a trick
        bad = [e for e in ok if not con[1](e)]
        if (not bad) == want: break
    else: return argument_validity(rng)
    arg = ' ; '.join(s for s, _ in prem) + f' ; therefore {con[0]}'
    if want: why = f'In every row of the truth table where all premises are true ({len(ok)} of 8 rows), the conclusion is true as well.'
    else:
        e = bad[0]; why = 'Counterexample: ' + ', '.join(f'{v} {"true" if e[v] else "false"}' for v in vs) + ' makes every premise true and the conclusion false.'
    return item(f'Is this argument valid?  {arg}', [why], 'valid' if want else 'invalid', ['invalid' if want else 'valid'], kind='text')


TERMS = ['poets', 'sailors', 'bakers', 'runners', 'painters', 'miners', 'divers', 'weavers', 'jugglers', 'clerks', 'porters', 'singers']
REGIONS = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


WORLDS = [w for k in range(1, 9) for w in itertools.combinations(REGIONS, k) if all(any(r[i] for r in w) for i in range(3))]   # which Venn regions are inhabited; every term non-empty


def cat_holds(form, X, Y, nonempty):
    both = any(r[X] and r[Y] for r in nonempty); only = any(r[X] and not r[Y] for r in nonempty)
    return {'A': not only, 'E': not both, 'I': both, 'O': only}[form]


def cat_text(form, x, y):
    return {'A': f'All {x} are {y}.', 'E': f'No {x} are {y}.', 'I': f'Some {x} are {y}.', 'O': f'Some {x} are not {y}.'}[form]


@fam('formal')
def syllogism(rng):
    want = rng.random() < .5; s, m, p = rng.sample(TERMS, 3); T = (s, m, p)
    worlds = WORLDS
    for _ in range(2000):
        f1, f2, f3 = (rng.choice('AEIO') for _ in range(3)); p1 = rng.choice([(1, 2), (2, 1)]); p2 = rng.choice([(0, 1), (1, 0)])
        ok = [w for w in worlds if cat_holds(f1, *p1, w) and cat_holds(f2, *p2, w)]
        if ok and all(cat_holds(f3, 0, 2, w) for w in ok) == want: break
    else: return syllogism(rng)
    q = (f'{cat_text(f1, T[p1[0]], T[p1[1]])} {cat_text(f2, T[p2[0]], T[p2[1]])} Assume there is at least one of each kind. '
         f'Does it follow that: {cat_text(f3, s, p)}')
    return item(q, [], 'yes' if want else 'no', ['no' if want else 'yes'], kind='text')


# ---------------------------------------------------------------- counting, probability, number theory
@fam('formal')
def counting_by_rule(rng):
    k = rng.randrange(7)
    if k == 0:
        m, n = rng.randint(2, 6), rng.randint(2, 8); a = sum(1 for _ in itertools.product(range(n), repeat=m))
        return item(f'A set X has {m} elements and a set Y has {n} elements. How many different functions are there from X to Y?',
                    [f'Each of the {m} elements of X can be sent to any of the {n} elements of Y, independently: {n}^{m} = {a}.'], a,
                    [m ** n, math.comb(max(m, n), min(m, n)), m * n, math.factorial(n) // math.factorial(max(n - m, 0)) if n >= m else m + n, math.factorial(m)])
    if k == 1:
        m = rng.randint(2, 5); n = rng.randint(m, 9); a = sum(1 for t in itertools.permutations(range(n), m))
        return item(f'A set X has {m} elements and a set Y has {n} elements. How many one-to-one (injective) functions are there from X to Y?',
                    [f'The first element has {n} choices, the next {n - 1}, and so on for {m} elements: ' + ' x '.join(str(n - i) for i in range(m)) + f' = {a}.'], a,
                    [n ** m, math.comb(n, m), m ** n, math.factorial(m), n * m])
    if k == 2:
        n = rng.randint(5, 16); r = rng.randint(2, n - 2); a = sum(1 for _ in itertools.combinations(range(n), r))
        return item(f'How many different committees of {r} people can be chosen from {n} people?',
                    [f'The order of the members does not matter: C({n}, {r}) = {a}.'], a, [math.perm(n, r), n ** r, n * r, math.factorial(r), r ** n])
    if k == 3:
        w = rng.choice(['LEVEL', 'BANANA', 'PEPPER', 'TOOTH', 'COFFEE', 'LETTER', 'MAMMAL', 'ERROR', 'APPLE', 'SEEDS', 'KAYAK', 'NOON', 'BALLOON', 'COOKIE', 'PUZZLE', 'RIBBON', 'TENNIS',
                        'GOOGOL', 'ARRAY', 'QUEUE', 'GEESE', 'SASSY', 'CANAL', 'RADAR', 'OTTER', 'BUBBLE', 'COMMON', 'ADDED', 'PARALLEL', 'CABBAGE', 'SUCCESS', 'MINIMUM']); a = len(set(itertools.permutations(w)))
        cnt = {c: w.count(c) for c in dict.fromkeys(w)}
        return item(f'How many different arrangements are there of the letters of the word {w}?',
                    [f'{len(w)} letters with repeats ' + ', '.join(f'{c} x {v}' for c, v in cnt.items() if v > 1) + f': {len(w)}! / (' + ' x '.join(f'{v}!' for v in cnt.values() if v > 1) + f') = {a}.'],
                    a, [math.factorial(len(w)), math.factorial(len(cnt)), len(w) ** len(cnt), math.factorial(len(w)) // 2 if a != math.factorial(len(w)) // 2 else 7])
    if k == 4:
        n = rng.randint(3, 16); a = sum(1 for b in itertools.product('01', repeat=n) if '11' not in ''.join(b))
        return item(f'How many binary strings of length {n} contain no two consecutive 1s?',
                    [f'Let a(n) be the number. a(1) = 2, a(2) = 3 and a(n) = a(n-1) + a(n-2); this gives a({n}) = {a}.'], a, [2 ** n, 2 ** (n - 1), n * (n + 1) // 2 + 1, 2 ** n - n + 1])
    if k == 5:
        w, m, r = rng.randint(3, 8), rng.randint(3, 8), rng.randint(2, 4); ppl = ['w'] * w + ['m'] * m
        a = sum(1 for c in itertools.combinations(range(w + m), r) if any(ppl[i] == 'w' for i in c))
        return item(f'From {w} women and {m} men, how many groups of {r} contain at least one woman?',
                    [f'All groups: C({w + m}, {r}) = {math.comb(w + m, r)}. Groups with no woman: C({m}, {r}) = {math.comb(m, r)}.', f'{math.comb(w + m, r)} - {math.comb(m, r)} = {a}.'], a,
                    [math.comb(w + m, r), w * math.comb(w + m - 1, r - 1), math.comb(m, r), math.comb(w, r)])
    n = rng.randint(3, 14); a = sum(1 for k2 in range(n + 1) for _ in itertools.combinations(range(n), k2))
    return item(f'How many subsets does a set with {n} elements have, counting the empty set and the set itself?', [f'Each element is either in or out: 2^{n} = {a}.'], a,
                [n * n, math.factorial(n), 2 * n, 2 ** n - 1, 2 ** n - 2])


@fam('formal')
def probability_by_enumeration(rng):
    k = rng.randrange(4)
    if k == 0:
        nd = rng.choice([2, 2, 3]); s = rng.randint(nd + 1, 6 * nd - 1); mode = rng.choice(['exactly', 'at least', 'at most']); outs = list(itertools.product(range(1, 7), repeat=nd))
        good = [o for o in outs if (sum(o) == s if mode == 'exactly' else sum(o) >= s if mode == 'at least' else sum(o) <= s)]; a = Fr(len(good), len(outs))
        return item(f'{["", "", "Two", "Three"][nd]} fair six-sided dice are rolled. What is the probability that the sum is {mode} {s}? Give a fraction in lowest terms.',
                    [f'There are {len(outs)} equally likely outcomes and {len(good)} of them have a sum of {mode} {s}: {len(good)}/{len(outs)} = {a}.'], a,
                    [Fr(1, 5 * nd + 1), Fr(s, len(outs)), Fr(len(good), 2 * len(outs)), Fr(len(good) + 1, len(outs)), Fr(1, 6)])
    if k == 1:
        n = rng.randint(3, 9); j = rng.randint(1, n - 1); mode = rng.choice(['exactly', 'at least']); outs = list(itertools.product('HT', repeat=n))
        good = [o for o in outs if (o.count('H') == j if mode == 'exactly' else o.count('H') >= j)]; a = Fr(len(good), len(outs)); what = rng.choice(['heads', 'tails'])
        return item(f'A fair coin is tossed {n} times. What is the probability of {mode} {j} {what}? Give a fraction in lowest terms.',
                    [f'There are 2^{n} = {len(outs)} equally likely sequences and {len(good)} of them have {mode} {j} {what}: {a}.'], a,
                    [Fr(j, n), Fr(1, 2), Fr(len(good), 2 * len(outs)), Fr(math.comb(n, j), len(outs)) if mode != 'exactly' else Fr(j, len(outs)), Fr(1, n)])
    if k == 2:
        r, b = rng.randint(2, 12), rng.randint(2, 12); col = rng.choice(['red', 'blue']); balls = ['red'] * r + ['blue'] * b
        outs = list(itertools.permutations(range(r + b), 2)); good = [o for o in outs if all(balls[i] == col for i in o)]; a = Fr(len(good), len(outs)); x = r if col == 'red' else b
        return item(f'A bag holds {r} red and {b} blue balls. Two balls are drawn one after the other without putting the first back. '
                    f'What is the probability that both are {col}? Give a fraction in lowest terms.',
                    [f'First {col}: {x}/{r + b}. Second {col}, with one {col} ball gone: {x - 1}/{r + b - 1}.', f'{x}/{r + b} x {x - 1}/{r + b - 1} = {a}.'], a,
                    [Fr(x * x, (r + b) ** 2), Fr(x, r + b), Fr(2 * x, r + b) if 2 * x < r + b else Fr(1, r + b), Fr(x - 1, r + b - 1), Fr(1, 2)])
    n = rng.randint(3, 8); j = rng.randint(1, n - 1); outs = list(itertools.product('GB', repeat=n)); good = [o for o in outs if o.count('G') == j]; a = Fr(len(good), len(outs))
    return item(f'A family has {n} children; each is a girl or a boy with equal probability, independently. '
                f'What is the probability that exactly {j} of them {"is a girl" if j == 1 else "are girls"}? Give a fraction in lowest terms.',
                [f'There are 2^{n} = {len(outs)} equally likely orders, and C({n}, {j}) = {len(good)} of them have exactly {j} girl{"s" if j > 1 else ""}: {a}.'], a,
                [Fr(j, n), Fr(1, len(outs)), Fr(1, 2), Fr(j, len(outs)), Fr(1, n + 1)])


@fam('formal')
def number_theory(rng):
    k = rng.randrange(6)
    if k == 0:
        g = rng.choice([2, 3, 4, 6, 8, 9, 12, 15]); a, b = g * rng.randint(2, 9), g * rng.randint(2, 9)
        while a == b: b = g * rng.randint(2, 9)
        gg = math.gcd(a, b); l = a * b // gg; ask = rng.choice(['gcd', 'lcm'])
        return item(f'What is the {"greatest common divisor" if ask == "gcd" else "least common multiple"} of {a} and {b}?',
                    [f'gcd({a}, {b}) = {gg}.'] + ([f'lcm = {a} x {b} / {gg} = {l}.'] if ask == 'lcm' else []), gg if ask == 'gcd' else l, [l if ask == 'gcd' else gg, a * b, g, abs(a - b)])
    if k == 1:
        b, e, m = rng.randint(2, 9), rng.randint(5, 40), rng.choice([5, 7, 9, 10, 11, 13]); a = pow(b, e, m)
        return item(f'What is the remainder when {b}^{e} is divided by {m}?', [f'Reducing the powers of {b} modulo {m} step by step gives {b}^{e} ≡ {a} (mod {m}).'], a,
                    [x for x in {pow(b, e - 1, m), (b * e) % m, pow(b, e + 1, m), b % m, e % m} if x != a])
    if k == 2:
        n = rng.choice([36, 48, 60, 72, 84, 90, 96, 100, 108, 120, 144, 150, 180, 196, 200, 225, 240, 360]); a = sum(1 for d in range(1, n + 1) if n % d == 0)
        f = {}; x = n; p = 2
        while x > 1:
            while x % p == 0: f[p] = f.get(p, 0) + 1; x //= p
            p += 1
        return item(f'How many positive divisors does {n} have?', [f'{n} = ' + ' x '.join(f'{p}^{e}' for p, e in f.items()) + ', so the number of divisors is ' + ' x '.join(f'({e} + 1)' for e in f.values()) + f' = {a}.'], a,
                    [len(f), sum(f.values()), a - 1, a - 2, math.prod(f.values())])
    if k == 3:
        n, b = rng.randint(20, 400), rng.choice([2, 3, 5, 7, 8]); d = ''; x = n
        while x: d = str(x % b) + d; x //= b
        assert int(d, b) == n
        return item(f'Write the decimal number {n} in base {b}.', [f'Dividing by {b} repeatedly and reading the remainders from last to first gives {d}.'], d,
                    [d[::-1] if d[::-1] != d and d[::-1][0] != '0' else d + '0', str(n), d[:-1] + str((int(d[-1]) + 1) % b), d[1:] if len(d) > 2 and d[1] != '0' else '1' + d], kind='text')
    if k == 4:
        lo = rng.randint(1, 60); hi = lo + rng.randint(40, 300); m = rng.choice([3, 4, 6, 7, 9, 11, 12]); a = sum(1 for x in range(lo, hi + 1) if x % m == 0)
        return item(f'How many integers from {lo} to {hi} inclusive are multiples of {m}?', [f'The multiples of {m} up to {hi} number {hi // m}; those below {lo} number {(lo - 1) // m}.', f'{hi // m} - {(lo - 1) // m} = {a}.'], a,
                    [(hi - lo) // m, hi // m, a + 1, a - 1, (hi - lo + 1) // m + 1])
    b, e = rng.randint(2, 19), rng.randint(10, 99); a = pow(b, e, 10)
    return item(f'What is the last digit of {b}^{e}?', [f'The last digits of the powers of {b} repeat in a cycle; following the cycle to the exponent {e} gives {a}.'], a,
                [x for x in {b % 10, (b * e) % 10, pow(b, e + 1, 10), pow(b, e - 1, 10), (a + 5) % 10} if x != a])


# ---------------------------------------------------------------- what does the code print (the snippet is run)
class TooLong(BaseException):
    pass


def run(code, limit=5000):
    """Run a snippet with a few safe builtins and a cap on executed lines (a changed number can make a loop endless)."""
    import builtins, sys
    out = []; n = [0]
    def tracer(frame, event, arg):
        n[0] += 1
        if n[0] > limit: raise TooLong
        return tracer
    env = {'print': lambda *a: out.append(' '.join(str(x) for x in a)),
           '__builtins__': {k: getattr(builtins, k) for k in ('len', 'sum', 'max', 'min', 'sorted', 'range', 'list', 'str', 'int', 'abs', 'enumerate', 'zip', 'set', 'dict',
                                                             'tuple', 'reversed', 'any', 'all', 'round', 'bool')}}
    sys.settrace(tracer)
    try: exec(code, env)
    except TooLong: raise RuntimeError('too many steps')
    finally: sys.settrace(None)
    return '\n'.join(out)


WORDS = ['Hi!', 'ab', 'go', 'xyz', 'no', 'ok', 'la', 'tick']
TEXTS = ['mississippi', 'banana bread', 'level up', 'data pipeline', 'open sesame', 'green tea', 'hello world', 'pack my box']


def snippet(rng, k):
    L = [rng.randint(1, 9) for _ in range(rng.randint(4, 6))]; s = rng.choice(TEXTS); w = rng.choice(WORDS); n = rng.randint(2, 5); a, b = sorted(rng.sample(range(0, 7), 2))
    return [
        f'print([{w!r}] * {n})', f'print({w!r} * {n})', f'x = {L}\nprint(x[{a}:{b}])', f'x = {L}\nprint(x[::-1][:{n}])', f's = {s!r}\nprint(s[{a}:{b + 3}])',
        f'x = {L}\nprint([v * 2 for v in x if v % 2 == {n % 2}])', f'x = {L}\nprint(sum(x) // len(x), sum(x) % len(x))', f's = {s!r}\nprint(s.count({s[a % len(s)]!r}), s.find({s[b % len(s)]!r}))',
        f's = {s!r}\nprint(s.upper().split())', f's = {s!r}\nprint("-".join(s.split()))', f'x = {L}\nx.append({n})\nx.pop(0)\nprint(x)', f'x = {L}\nx.insert({a}, 0)\nprint(len(x), x[{a}])',
        f'd = {{"a": {L[0]}, "b": {L[1]}}}\nd["a"] += {n}\nd["c"] = d["a"] * 2\nprint(d)', f'total = 0\nfor i in range({a}, {b + 4}):\n    if i % 2 == 0:\n        total += i\nprint(total)',
        f'n = {L[0] * 10 + L[1]}\ncount = 0\nwhile n > 1:\n    n = n // 2\n    count += 1\nprint(count)', f'a, b = {L[0]}, {L[1]}\na, b = b, a + b\nprint(a, b)',
        f'print(list(range({a}, {b + 8}, {n})))', f'print({L[0]} // {n}, {L[0] * 7} % {n + 2}, {n} ** {a % 4 + 1})', f'x = {L}\nprint(sorted(x, reverse=True)[:{n % 3 + 1}])',
        f'x = {L}\ny = x\ny.append({n})\nprint(len(x))', f'x = {L}\ny = x[:]\ny.append({n})\nprint(len(x))', f's = {s!r}\nprint(s.replace({s[a % len(s)]!r}, "", 1))',
        # probe templates start at index 22
        f'x = {L}\nprint([i for i, v in enumerate(x) if v > {n + 2}])', f'a = {L[:3]}\nb = {L[1:4]}\nprint([p + q for p, q in zip(a, b)])', f'print(sorted(set({L})))',
        f's = {s!r}\nprint({{c: s.count(c) for c in sorted(set(s))[:3]}})', f'x = {L}\nprint(max(x) - min(x), x.index(max(x)))', f's = {s!r}\nprint("".join(reversed(s.split()[0])))'][k]


def code_item(rng, lo, hi):
    """The answer is what the snippet prints when it is run. Wrong options: what it prints after one number in it is
    changed by one (the off-by-one readings), then outputs of other snippets of the same kind."""
    import re
    while True:
        k = rng.randrange(lo, hi)
        try: code = snippet(rng, k); a = run(code)
        except Exception: continue
        if a and len(a) <= 60: break
    wrong = []; spots = [m for m in re.finditer(r'(?<![\w.])\d+(?![\w.])', code)]
    for _ in range(80):
        if not spots or len(wrong) >= 6: break
        m = rng.choice(spots); v = int(m.group()) + rng.choice([-1, 1, 2])
        if v < 0: continue
        try: o = run(code[:m.start()] + str(v) + code[m.end():])
        except Exception: continue
        if o and o != a and o not in wrong and len(o) <= 60: wrong.append(o)
    for _ in range(80):
        if len(wrong) >= 9: break
        try: o = run(snippet(rng, k))
        except Exception: continue
        if o != a and o not in wrong and len(o) <= 60: wrong.append(o)
    return item(f'What does this Python code print?\n\n{code}\n', [], a, wrong, kind='text')


@fam('formal')
def python_prints(rng): return code_item(rng, 0, 22)


# ---------------------------------------------------------------- probe families (never in the training mix)
@fam('formal', 'probe')
def python_prints_other_constructs(rng): return code_item(rng, 22, 28)


@fam('formal', 'probe')
def equivalent_formulas(rng):
    vs = ['p', 'q']; want = rng.random() < .5
    pairs = [('¬(p ∧ q)', '¬p ∨ ¬q'), ('¬(p ∨ q)', '¬p ∧ ¬q'), ('p → q', '¬q → ¬p'), ('p → q', '¬p ∨ q'), ('p ↔ q', '(p → q) ∧ (q → p)'), ('¬(p → q)', 'p ∧ ¬q'),
             ('p → q', 'q → p'), ('p → q', '¬p → ¬q'), ('¬(p ∧ q)', '¬p ∧ ¬q'), ('¬(p ∨ q)', '¬p ∨ ¬q'), ('p ∨ q', '¬p → q'), ('¬(p → q)', '¬p → ¬q'), ('p ∧ (p → q)', 'p ∧ q'), ('p ∨ (p ∧ q)', 'p')]
    ev = lambda s, e: eval(s.replace('¬', ' not ').replace('∧', ' and ').replace('∨', ' or '), {}, e)
    def val(s, e):
        if '↔' in s and s.count('↔') == 1 and '(' not in s: l, r = s.split('↔'); return val(l, e) == val(r, e)
        if '→' in s and '(' not in s: l, r = s.split('→', 1); return (not val(l, e)) or val(r, e)
        if s.startswith('¬(') and s.endswith(')') and s.count('(') == 1: return not val(s[2:-1], e)
        if s.count('(') == 2 and ') ∧ (' in s: l, r = s[1:-1].split(') ∧ ('); return val(l, e) and val(r, e)
        if '(' in s:
            i, j = s.index('('), s.rindex(')'); inner = val(s[i + 1:j], e); return val(s[:i] + ('T' if inner else 'F') + s[j + 1:], e)
        return ev(s, dict(e, T=True, F=False))
    while True:
        x, y = rng.choice(pairs); same = all(val(x, e) == val(y, e) for e in envs(vs))
        if same == want: break
    if rng.random() < .5: x, y = y, x
    return item(f'Are the formulas {x} and {y} logically equivalent?', [], 'yes' if want else 'no', ['no' if want else 'yes'], kind='text')


@fam('formal', 'probe')
def round_table_and_overlap(rng):
    if rng.random() < .5:
        n = rng.randint(4, 7); ppl = list(range(n)); seen = set()
        for p in itertools.permutations(ppl[1:]): seen.add((0,) + p)
        a = len(seen)
        return item(f'In how many different ways can {n} people sit around a round table, if two seatings count as the same when one is a rotation of the other?',
                    [f'Fix one person; the other {n - 1} can be arranged in {n - 1}! = {a} ways.'], a, [math.factorial(n), math.factorial(n) // 2, a // 2, n ** 2, 2 ** n])
    N = rng.choice([100, 150, 200, 300, 500]); x, y = rng.choice([(2, 3), (3, 4), (4, 6), (3, 5), (6, 9), (4, 10), (5, 7)]); a = sum(1 for v in range(1, N + 1) if v % x == 0 or v % y == 0); l = x * y // math.gcd(x, y)
    return item(f'How many integers from 1 to {N} are divisible by {x} or by {y} (or both)?',
                [f'Divisible by {x}: {N // x}. By {y}: {N // y}. By both, that is by {l}: {N // l}.', f'{N // x} + {N // y} - {N // l} = {a}.'], a,
                [N // x + N // y, N // x + N // y - N // (x * y) if x * y != l else N // l, N // l, N // x, a + 1])
