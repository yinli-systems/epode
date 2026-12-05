"""Independently re-solve selected Epode-bench math families by parsing the MODEL-VISIBLE prompt and brute force.
Usage: python3 -I bench_math_resolve.py PRIVATE_MATH.jsonl
Does not import or execute any bench code. Families: M018 M024 M034 M043 M049 M050 M053 M080 M090 M092 M098.
"""
import ast
import collections
import itertools
import json
import re
import sys
from fractions import Fraction as F

import sympy as sp

priv = [json.loads(l) for l in open(sys.argv[1])]
INT = r'(-?\d+)'


def nums(s):
    return [int(x) for x in re.findall(r'-?\d+', s)]


def lit(s):
    return ast.literal_eval(s)


def m018(p):
    a, b, c = map(int, re.search(r'\|x-\(' + INT + r'\)\|\+\|x-\(' + INT + r'\)\|=' + INT, p).groups())
    x = sp.symbols('x', real=True)
    sol = sp.solveset(sp.Abs(x - a) + sp.Abs(x - b) - c, x, sp.S.Reals)
    if isinstance(sol, sp.FiniteSet):
        return sorted(str(sp.nsimplify(v)) for v in sol)
    if sol == sp.S.EmptySet:
        return []
    return ['INTERVAL:' + str(sol)]


def m024(p):
    n, k, g = map(int, re.search(r'length (\d+) have exactly (\d+) ones?, with at least (\d+) zeros?', p).groups())
    cnt = 0
    for pos in itertools.combinations(range(n), k):
        if all(pos[i + 1] - pos[i] - 1 >= g for i in range(k - 1)):
            cnt += 1
    return str(cnt)


def m034(p):
    jobs = lit(re.search(r'\(start,end,prize\): (\[.*?\])\.', p).group(1))
    best = -1
    cnt = 0
    for r in range(len(jobs) + 1):
        for sub in itertools.combinations(jobs, r):
            ok = all(a[1] <= b[0] or b[1] <= a[0] for a, b in itertools.combinations(sub, 2))
            if not ok:
                continue
            s = sum(j[2] for j in sub)
            if s > best:
                best, cnt = s, 1
            elif s == best:
                cnt += 1
    return str(cnt) if 'number of subsets' in p else str(best)


def m043(p):
    # velocity printed as v(t)=<expr in x>; we treat x as t (the only sensible reading)
    expr = re.search(r'v\(t\)=(.*?) on ', p).group(1)
    lo, hi = map(int, re.search(r'on (-?\d+) <= t <= (-?\d+)', p).groups())
    x0 = int(re.search(r'position at t=-?\d+ is (-?\d+)', p).group(1))
    t = sp.symbols('x')
    v = sp.sympify(expr)
    disp = sp.integrate(v, (t, lo, hi))
    if 'displacement' in p:
        return str(sp.nsimplify(disp))
    if 'total distance' in p or 'distance traveled' in p:
        return str(sp.nsimplify(sp.integrate(sp.Abs(v), (t, lo, hi))))
    return str(sp.nsimplify(x0 + disp))


def m049(p):
    lo, hi = map(int, re.search(r'of (\d+),\.\.\.,(\d+) having', p).groups())
    d = int(re.search(r'exactly (\d+) descents', p).group(1))
    endc = re.search(r'Also p_(\d+) must be (even|odd)', p)
    cnt = 0
    for perm in itertools.permutations(range(lo, hi + 1)):
        if sum(perm[i] > perm[i + 1] for i in range(len(perm) - 1)) != d:
            continue
        if endc:
            idx = int(endc.group(1)) - 1  # p_1 is first
            if (perm[idx] % 2 == 0) != (endc.group(2) == 'even'):
                continue
        cnt += 1
    return str(cnt)


def m050(p):
    n, k = map(int, re.search(r'has (\d+) positions and exactly (\d+) ones', p).groups())
    noadj = 'No two cyclically adjacent' in p
    seen = set()
    for pos in itertools.combinations(range(n), k):
        s = [0] * n
        for i in pos:
            s[i] = 1
        if noadj and n > 1 and any(s[i] and s[(i + 1) % n] for i in range(n)):
            continue
        canon = min(tuple(s[i:] + s[:i]) for i in range(n))
        seen.add(canon)
    return str(len(seen))


def m053(p):
    lo, hi = map(int, re.search(r'events (\d+),\.\.\.,(\d+)', p).groups())
    pairs = lit(re.search(r'in (\[\[.*?\]\]) requires', p).group(1))
    e, r1, r2 = map(int, re.search(r'Event (\d+) must occupy a rank from (\d+) through (\d+)', p).groups())
    cnt = 0
    for perm in itertools.permutations(range(lo, hi + 1)):
        pos = {v: i + 1 for i, v in enumerate(perm)}
        if all(pos[a] < pos[b] for a, b in pairs) and r1 <= pos[e] <= r2:
            cnt += 1
    return str(cnt)


def m080(p):
    u0, u1 = map(int, re.search(r'Let u_0=(-?\d+), u_1=(-?\d+)', p).groups())
    tab = lit(re.search(r'entry t mod 3 of (\[\[.*?\]\])', p).group(1))
    T = int(re.search(r'sum_\(t=0\)\^\((\d+)\)', p).group(1))
    u = [u0, u1]
    for t in range(1, T):
        a, b = tab[t % 3]
        u.append(a * u[t] + b * u[t - 1])
    return str(sum((-1) ** t * t * u[t] for t in range(T + 1)))


def m090(p):
    lo, hi = map(int, re.search(r'graph on (\d+),\.\.\.,(\d+)', p).groups())
    edges = lit(re.search(r'has edges (\[.*?\])\.', p).group(1))
    sink = int(re.search(r'have vertex (\d+) as their unique sink', p).group(1))
    V = list(range(lo, hi + 1))
    cnt = 0
    for bits in itertools.product([0, 1], repeat=len(edges)):
        out = collections.defaultdict(list)
        for (a, b), bt in zip(edges, bits):
            if bt:
                out[a].append(b)
            else:
                out[b].append(a)
        # acyclic?
        state = {}

        def dfs(v):
            state[v] = 1
            for w in out[v]:
                if state.get(w) == 1:
                    return False
                if w not in state and not dfs(w):
                    return False
            state[v] = 2
            return True
        if not all(dfs(v) for v in V if v not in state):
            continue
        sinks = [v for v in V if not out[v]]
        if sinks == [sink]:
            cnt += 1
    return str(cnt)


def m092(p):
    lo, hi = map(int, re.search(r'vertices (\d+),\.\.\.,(\d+)', p).groups())
    edges = lit(re.search(r'\(u,v,weight,marked\): (\[.*?\])\.', p).group(1))
    r0, r1 = map(int, re.search(r'one containing root (\d+) and one containing root (\d+)', p).groups())
    dv, dk = map(int, re.search(r'Require degree\((\d+)\)=(\d+)', p).groups())
    mk = int(re.search(r'exactly (\d+) marked edges?', p).group(1))
    V = list(range(lo, hi + 1))
    n = len(V)
    total = 0
    for sub in itertools.combinations(edges, n - 2):
        par = {v: v for v in V}

        def f(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        ok = True
        for a, b, w, m in sub:
            ra, rb = f(a), f(b)
            if ra == rb:
                ok = False
                break
            par[ra] = rb
        if not ok or f(r0) == f(r1):
            continue
        if sum(1 for e in sub if dv in (e[0], e[1])) != dk:
            continue
        if sum(e[3] for e in sub) != mk:
            continue
        prod = 1
        for e in sub:
            prod *= e[2]
        total += prod
    return str(total)


def m098(p):
    mu = sp.Matrix(lit(re.search(r'mean (\[.*?\]) and', p).group(1)))
    S = sp.Matrix(lit(re.search(r'covariance matrix (\[\[.*?\]\])\.', p).group(1)))
    obs = re.findall(r'X_(\d)\+(-?\d+)X_(\d)=(-?\d+)', p)
    A = []
    c = []
    for i, coef, j, val in obs:
        row = [0, 0, 0, 0]
        row[int(i) - 1] += 1
        row[int(j) - 1] += int(coef)
        A.append(row)
        c.append(int(val))
    A = sp.Matrix(A)
    c = sp.Matrix(c)
    wv = sp.Matrix(lit(re.search(r'dot product of (\[.*?\]) with X', p).group(1)))
    SA = S * A.T
    K = (A * S * A.T).inv()
    mean = (wv.T * (mu + SA * K * (c - A * mu)))[0]
    var = (wv.T * (S - SA * K * SA.T) * wv)[0]
    return [str(sp.nsimplify(mean)), str(sp.nsimplify(var))]


SOLVERS = dict(M018=m018, M024=m024, M034=m034, M043=m043, M049=m049, M050=m050, M053=m053, M080=m080, M090=m090,
               M092=m092, M098=m098)
res = collections.Counter()
bad = []
for r in priv:
    fn = SOLVERS.get(r['family'])
    if not fn:
        continue
    try:
        mine = fn(r['prompt'])
    except Exception as e:  # parse failure is reported, not hidden
        bad.append((r['id'], 'ERROR ' + repr(e)[:120]))
        res[(r['family'], 'error')] += 1
        continue
    gold = r['answer']['value']
    if isinstance(gold, list):
        same = sorted(sp.nsimplify(g) for g in gold) == sorted(sp.nsimplify(m) for m in mine) if r['answer']['kind'] == 'unordered_set' else [sp.nsimplify(g) for g in gold] == [sp.nsimplify(m) for m in mine]
    else:
        same = sp.nsimplify(gold) == sp.nsimplify(mine)
    res[(r['family'], 'ok' if same else 'DIFF')] += 1
    if not same:
        bad.append((r['id'], 'mine', mine, 'gold', gold))
fams = sorted({k[0] for k in res})
for f in fams:
    print(f, 'ok', res[(f, 'ok')], 'DIFF', res[(f, 'DIFF')], 'error', res[(f, 'error')])
print('total ok', sum(v for k, v in res.items() if k[1] == 'ok'), 'of', sum(res.values()))
for b in bad[:20]:
    print(b)
