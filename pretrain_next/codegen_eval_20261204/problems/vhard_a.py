# EpodeCode very hard 001-025 (2026-12-05). Original problems (classic ideas or real-world tasks with their own specification);
# format: see build_codegen.py. Prompts and solutions are raw strings (backslashes kept as written).
P = []

P.append(dict(id="vhard_001", entry="spreadsheet_eval", prompt=r'''from typing import Dict


def spreadsheet_eval(cells: Dict[str, str]) -> Dict[str, object]:
    """Evaluate a spreadsheet. Keys are cell names (column letters A-Z, AA, ... then a row number, e.g. "B7"). A value is
    either an integer literal ("42", "-3") or a formula starting with '=' built from integers, cell names, + - * /,
    unary minus, parentheses and SUM(X:Y), the sum over the rectangle with corners X and Y. '/' divides integers
    truncating toward zero. Cells that are not keys count as 0.
    Return {cell: result} for every key. A cell that lies on a reference cycle, or depends (directly or through other
    cells, ranges included) on such a cell, gives "#CYCLE!". Otherwise a cell whose evaluation divides by zero, or that
    uses such a cell's value, gives "#DIV/0!"; any other cell gives its integer value.
    >>> spreadsheet_eval({"A1": "5", "A2": "=A1*2", "B1": "=SUM(A1:A3)", "C1": "=C2", "C2": "=C1+1", "D1": "=A1/(A2-10)", "E1": "=C1+D1", "F1": "=D1*0"})
    {'A1': 5, 'A2': 10, 'B1': 15, 'C1': '#CYCLE!', 'C2': '#CYCLE!', 'D1': '#DIV/0!', 'E1': '#CYCLE!', 'F1': '#DIV/0!'}
    """
''', solution=r'''    import re
    DIV, CYC = "#DIV/0!", "#CYCLE!"
    def col_num(s):
        n = 0
        for ch in s:
            n = n * 26 + ord(ch) - 64
        return n
    def col_name(n):
        out = ""
        while n:
            n, r = divmod(n - 1, 26); out = chr(65 + r) + out
        return out
    def split(ref):
        m = re.fullmatch(r"([A-Z]+)(\d+)", ref)
        return col_num(m.group(1)), int(m.group(2))
    def parse(src):
        toks = re.findall(r"\s*(\d+|[A-Z]+\d+|SUM|\S)", src); pos = 0
        def peek():
            return toks[pos] if pos < len(toks) else ""
        def take():
            nonlocal pos
            pos += 1
            return toks[pos - 1]
        def expr():
            node = term()
            while peek() in ("+", "-"):
                op = take(); node = (op, node, term())
            return node
        def term():
            node = unary()
            while peek() in ("*", "/"):
                op = take(); node = (op, node, unary())
            return node
        def unary():
            if peek() == "-":
                take()
                return ("neg", unary())
            if peek() == "+":
                take()
                return unary()
            return atom()
        def atom():
            t = take()
            if t == "(":
                node = expr(); take()
                return node
            if t == "SUM":
                take(); a = take(); take(); b = take(); take()
                (c1, r1), (c2, r2) = split(a), split(b)
                return ("sum", [col_name(c) + str(r) for c in range(min(c1, c2), max(c1, c2) + 1) for r in range(min(r1, r2), max(r1, r2) + 1)])
            if t.isdigit():
                return ("num", int(t))
            return ("ref", t)
        return expr()
    asts = {}; deps = {}
    for name, content in cells.items():
        found = []
        if content.startswith("="):
            asts[name] = parse(content[1:])
            def collect(node):
                if node[0] == "ref":
                    found.append(node[1])
                elif node[0] == "sum":
                    found.extend(node[1])
                elif node[0] == "neg":
                    collect(node[1])
                elif node[0] != "num":
                    collect(node[1]); collect(node[2])
            collect(asts[name])
        deps[name] = {d for d in found if d in cells}
    users = {n: [] for n in cells}; pending = {}
    for n in cells:
        pending[n] = len(deps[n])
        for d in deps[n]:
            users[d].append(n)
    order = [n for n in cells if pending[n] == 0]; k = 0
    while k < len(order):
        d = order[k]; k += 1
        for u in users[d]:
            pending[u] -= 1
            if pending[u] == 0:
                order.append(u)
    vals = {}
    def value(name):
        return vals[name] if name in cells else 0
    def ev(node):
        kind = node[0]
        if kind == "num":
            return node[1]
        if kind == "ref":
            return value(node[1])
        if kind == "sum":
            xs = [value(r) for r in node[1]]
            return DIV if DIV in xs else sum(xs)
        if kind == "neg":
            v = ev(node[1])
            return v if v == DIV else -v
        a, b = ev(node[1]), ev(node[2])
        if a == DIV or b == DIV:
            return DIV
        if kind == "+":
            return a + b
        if kind == "-":
            return a - b
        if kind == "*":
            return a * b
        if b == 0:
            return DIV
        q = abs(a) // abs(b)
        return q if (a >= 0) == (b > 0) else -q
    for n in order:
        vals[n] = ev(asts[n]) if n in asts else int(cells[n])
    return {n: vals.get(n, CYC) for n in cells}
''', tests=["({'A1': '5', 'A2': '=A1*2', 'B1': '=SUM(A1:A3)', 'C1': '=C2', 'C2': '=C1+1', 'D1': '=A1/(A2-10)', 'E1': '=C1+D1', 'F1': '=D1*0'},)", "({},)",
            "({'A1': '-7', 'B1': '=A1/2', 'C1': '=-A1/2*-1', 'D1': '=(1+2)*(3-4)-5', 'E1': '=- (B1 - C1)'},)", "({'Z9': '=Z9'},)",
            "({'A1': '1', 'B2': '2', 'C3': '3', 'D1': '=SUM(C3:A1)', 'D2': '=SUM(A1:C1)+SUM(B2:B2)', 'D3': '=SUM(A1:C3)/SUM(X1:X5)'},)",
            "({'AA1': '4', 'AB1': '=AA1*AA1', 'Z1': '=SUM(Z1:AB1)', 'AC1': '=AB1-AA1'},)", "({'A1': '=B1', 'B1': '=C1', 'C1': '=SUM(A1:A1)', 'D1': '=A2+1', 'E1': '=D1/D1'},)",
            "args = ({f'A{i}': (f'=A{i - 1}+{i}' if i > 1 else '1') for i in range(1, 60)},)", "({'A1': '=1/0', 'B1': '=SUM(A1:A2)', 'C1': '=B1+Q7', 'D1': '=7/2+(-7)/2+7/(-2)'},)",
            "({'B1': '=SUM(A1:A3)', 'A2': '=B1', 'C1': '=B2', 'B2': '6'},)"],
mutants=[("        q = abs(a) // abs(b)\n        return q if (a >= 0) == (b > 0) else -q", "        return a // b"),
         ("for r in range(min(r1, r2), max(r1, r2) + 1)])", "for r in range(min(r1, r2), max(r1, r2))])"), ("return DIV if DIV in xs else sum(xs)", "return sum(x for x in xs if x != DIV)"),
         ("return {n: vals.get(n, CYC) for n in cells}", "return {n: vals.get(n, DIV) for n in cells}")]))

P.append(dict(id="vhard_002", entry="min_cost_max_flow", prompt=r'''from typing import List, Tuple


def min_cost_max_flow(n: int, edges: List[Tuple[int, int, int, int]], s: int, t: int) -> Tuple[int, int]:
    """Directed edges (u, v, capacity, cost per unit) on nodes 0..n-1 with u != v and non-negative costs; parallel edges are
    allowed. Return (maximum flow from s to t, minimum total cost among all maximum flows). s == t gives (0, 0).
    >>> min_cost_max_flow(4, [(0, 1, 2, 1), (0, 2, 1, 2), (1, 2, 1, 1), (1, 3, 1, 3), (2, 3, 2, 1)], 0, 3)
    (3, 10)
    """
''', solution=r'''    if s == t:
        return (0, 0)
    INF = float("inf")
    graph = [[] for _ in range(n)]
    for u, v, c, w in edges:
        graph[u].append([v, c, w, len(graph[v])]); graph[v].append([u, 0, -w, len(graph[u]) - 1])
    flow = cost = 0
    while True:
        dist = [INF] * n; dist[s] = 0; prev = [None] * n
        for _ in range(n):
            updated = False
            for u in range(n):
                if dist[u] == INF:
                    continue
                for i, (v, c, w, r) in enumerate(graph[u]):
                    if c > 0 and dist[u] + w < dist[v]:
                        dist[v] = dist[u] + w; prev[v] = (u, i); updated = True
            if not updated:
                break
        if dist[t] == INF:
            return (flow, cost)
        f = INF; v = t
        while v != s:
            u, i = prev[v]; f = min(f, graph[u][i][1]); v = u
        v = t
        while v != s:
            u, i = prev[v]; e = graph[u][i]; e[1] -= f; graph[v][e[3]][1] += f; v = u
        flow += f; cost += f * dist[t]
''', tests=["(4, [(0, 1, 2, 1), (0, 2, 1, 2), (1, 2, 1, 1), (1, 3, 1, 3), (2, 3, 2, 1)], 0, 3)", "(2, [], 0, 1)", "(3, [(0, 1, 5, 2)], 1, 1)", "(2, [(0, 1, 3, 4), (0, 1, 2, 1)], 0, 1)",
            "(4, [(0, 1, 1, 1), (0, 2, 1, 5), (1, 2, 1, 1), (1, 3, 1, 6), (2, 3, 2, 1)], 0, 3)",
            "(6, [(0, 1, 4, 1), (0, 2, 2, 5), (1, 2, 2, 1), (1, 3, 3, 4), (2, 4, 4, 2), (3, 5, 4, 1), (4, 3, 2, 1), (4, 5, 3, 3)], 0, 5)",
            "(5, [(0, 1, 10, 0), (1, 2, 10, 0), (2, 4, 3, 7), (1, 3, 4, 2), (3, 4, 5, 2), (0, 3, 2, 9)], 0, 4)",
            "(8, [(0, 1, 1, 1), (1, 2, 1, 1), (2, 3, 1, 1), (3, 7, 1, 1), (0, 4, 1, 1), (4, 5, 1, 1), (5, 6, 1, 1), (6, 7, 1, 1), (1, 6, 1, 1)], 0, 7)",
            "(7, [(i, j, (i * 3 + j) % 4 + 1, (i * j) % 5) for i in range(7) for j in range(7) if i != j and (i + 2 * j) % 3 != 0], 0, 6)"],
mutants=[("graph[v].append([u, 0, -w, len(graph[u]) - 1])", "graph[v].append([u, 0, w, len(graph[u]) - 1])"), ("flow += f; cost += f * dist[t]", "flow += f; cost += dist[t]"),
         ("u, i = prev[v]; e = graph[u][i]; e[1] -= f; graph[v][e[3]][1] += f; v = u", "u, i = prev[v]; e = graph[u][i]; e[1] -= f; v = u")]))

P.append(dict(id="vhard_003", entry="min_cost_assignment", prompt=r'''from typing import List


def min_cost_assignment(cost: List[List[int]]) -> int:
    """cost is an n x n matrix (n up to 100, entries may be negative): cost[i][j] is the cost of giving task j to worker i.
    Assign every task to a different worker so the total cost is minimal and return that total (0 for n = 0). Trying
    every permutation is far too slow.
    >>> min_cost_assignment([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
    5
    """
''', solution=r'''    n = len(cost)
    if n == 0:
        return 0
    INF = float("inf")
    u = [0] * (n + 1); v = [0] * (n + 1); p = [0] * (n + 1); way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0; minv = [INF] * (n + 1); used = [False] * (n + 1)
        while True:
            used[j0] = True; i0 = p[j0]; delta = INF; j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0:
                break
    return sum(cost[p[j] - 1][j - 1] for j in range(1, n + 1))
''', tests=["([[4, 1, 3], [2, 0, 5], [3, 2, 2]],)", "([],)", "([[7]],)", "([[1, 2], [3, 4]],)", "([[-5, 3], [2, -9]],)", "([[9, 2, 7, 8], [6, 4, 3, 7], [5, 8, 1, 8], [7, 6, 9, 4]],)",
            "([[(i * 7 + j * 13) % 17 - 3 for j in range(8)] for i in range(8)],)", "import random\nrandom.seed(51)\nargs = ([[random.randint(-1000, 1000) for _ in range(60)] for _ in range(60)],)",
            "import random\nrandom.seed(52)\nargs = ([[random.randint(0, 9) for _ in range(100)] for _ in range(100)],)"],
time_mult=3,
mutants=[("u[p[j]] += delta; v[j] -= delta", "u[p[j]] += delta; v[j] += delta"), ("return sum(cost[p[j] - 1][j - 1] for j in range(1, n + 1))", "return sum(cost[j - 1][p[j] - 1] for j in range(1, n + 1))"),
         ("if cur < minv[j]:\n                        minv[j] = cur; way[j] = j0", "if cur < minv[j]:\n                        minv[j] = cur")]))

P.append(dict(id="vhard_004", entry="two_sat_smallest", prompt=r'''from typing import List, Optional, Tuple


def two_sat_smallest(n: int, clauses: List[Tuple[int, int]]) -> Optional[List[bool]]:
    """Boolean variables x1..xn; a clause (a, b) means "literal a OR literal b", where literal k > 0 is x_k and k < 0 is
    NOT x_|k|. Return the satisfying assignment [x1, ..., xn] that is lexicographically smallest (False < True), or None
    if the clauses cannot all be satisfied. n is at most 200 and there are at most 1000 clauses.
    >>> two_sat_smallest(2, [(1, 2), (-1, 2)])
    [False, True]
    >>> two_sat_smallest(1, [(1, 1), (-1, -1)]) is None
    True
    """
''', solution=r'''    def lit(x):
        return 2 * (abs(x) - 1) + (x < 0)
    def satisfiable(cls):
        N = 2 * n; adj = [[] for _ in range(N)]
        for a, b in cls:
            adj[lit(a) ^ 1].append(lit(b)); adj[lit(b) ^ 1].append(lit(a))
        seen = [False] * N; order = []
        for s in range(N):
            if seen[s]:
                continue
            seen[s] = True; stack = [(s, 0)]
            while stack:
                u, i = stack.pop()
                if i < len(adj[u]):
                    stack.append((u, i + 1)); w = adj[u][i]
                    if not seen[w]:
                        seen[w] = True; stack.append((w, 0))
                else:
                    order.append(u)
        radj = [[] for _ in range(N)]
        for u in range(N):
            for w in adj[u]:
                radj[w].append(u)
        comp = [-1] * N; c = 0
        for s in reversed(order):
            if comp[s] != -1:
                continue
            comp[s] = c; stack = [s]
            while stack:
                u = stack.pop()
                for w in radj[u]:
                    if comp[w] == -1:
                        comp[w] = c; stack.append(w)
            c += 1
        return all(comp[2 * i] != comp[2 * i + 1] for i in range(n))
    cls = list(clauses)
    if not satisfiable(cls):
        return None
    res = []
    for i in range(1, n + 1):
        if satisfiable(cls + [(-i, -i)]):
            cls.append((-i, -i)); res.append(False)
        else:
            cls.append((i, i)); res.append(True)
    return res
''', tests=["(2, [(1, 2), (-1, 2)])", "(1, [(1, 1), (-1, -1)])", "(3, [])", "(1, [(1, 1)])", "(3, [(1, 2), (-1, 3), (-2, -3), (2, 3)])", "(4, [(1, 2), (-1, -2), (2, 3), (-2, -3), (3, 4), (-3, -4), (-4, 1)])",
            "(4, [(1, 2), (-1, -2), (2, 3), (-2, -3), (3, 1), (-3, -1)])", "(5, [(-1, 2), (-2, 3), (-3, 4), (-4, 5), (1, 1)])", "(5, [(-5, -4), (5, 4), (-4, 3), (2, -1), (1, 3), (-3, -2)])",
            "import random\nrandom.seed(61)\nargs = (60, [(random.choice([-1, 1]) * random.randint(1, 60), random.choice([-1, 1]) * random.randint(1, 60)) for _ in range(90)])"],
time_mult=2,
mutants=[("adj[lit(a) ^ 1].append(lit(b)); adj[lit(b) ^ 1].append(lit(a))", "adj[lit(a) ^ 1].append(lit(b))"), ("if satisfiable(cls + [(-i, -i)]):", "if satisfiable(cls + [(i, i)]):"),
         ("for s in reversed(order):", "for s in order:")]))

P.append(dict(id="vhard_005", entry="count_distinct_substrings", prompt=r'''def count_distinct_substrings(s: str) -> int:
    """Number of different non-empty substrings of s. len(s) can be up to 20_000, so collecting all substrings is too
    slow.
    >>> count_distinct_substrings("abab")
    7
    >>> count_distinct_substrings("aaa")
    3
    """
''', solution=r'''    maxlen = [0]; link = [-1]; nxt = [{}]; last = 0
    for ch in s:
        cur = len(maxlen); maxlen.append(maxlen[last] + 1); link.append(-1); nxt.append({})
        p = last
        while p != -1 and ch not in nxt[p]:
            nxt[p][ch] = cur; p = link[p]
        if p == -1:
            link[cur] = 0
        else:
            q = nxt[p][ch]
            if maxlen[p] + 1 == maxlen[q]:
                link[cur] = q
            else:
                clone = len(maxlen); maxlen.append(maxlen[p] + 1); link.append(link[q]); nxt.append(dict(nxt[q]))
                while p != -1 and nxt[p].get(ch) == q:
                    nxt[p][ch] = clone; p = link[p]
                link[q] = clone; link[cur] = clone
        last = cur
    return sum(maxlen[v] - maxlen[link[v]] for v in range(1, len(maxlen)))
''', tests=["('abab',)", "('aaa',)", "('',)", "('z',)", "('abcd',)", "('abcabcabc',)", "('mississippi',)", "('ab' * 500,)",
            "import random\nrandom.seed(71)\nargs = (''.join(random.choice('ab') for _ in range(20000)),)", "import random\nrandom.seed(72)\nargs = (''.join(random.choice('acgt') for _ in range(15000)),)"],
time_mult=3,
mutants=[("clone = len(maxlen); maxlen.append(maxlen[p] + 1); link.append(link[q])", "clone = len(maxlen); maxlen.append(maxlen[p] + 1); link.append(q)"),
         ("link[q] = clone; link[cur] = clone", "link[cur] = clone"), ("if maxlen[p] + 1 == maxlen[q]:", "if True:")]))

P.append(dict(id="vhard_006", entry="count_palindromic_substrings_fast", prompt=r'''def count_palindromic_substrings_fast(s: str) -> int:
    """Number of (start, end) positions whose substring is a palindrome (equal substrings at different positions count
    separately). len(s) can be up to 200_000, so quadratic methods are too slow.
    >>> count_palindromic_substrings_fast("abc")
    3
    >>> count_palindromic_substrings_fast("aaa")
    6
    """
''', solution=r'''    t = "^#" + "#".join(s) + "#$"
    p = [0] * len(t); c = r = 0
    for i in range(1, len(t) - 1):
        if i < r:
            p[i] = min(r - i, p[2 * c - i])
        while t[i + p[i] + 1] == t[i - p[i] - 1]:
            p[i] += 1
        if i + p[i] > r:
            c, r = i, i + p[i]
    return sum((v + 1) // 2 for v in p)
''', tests=["('abc',)", "('aaa',)", "('',)", "('x',)", "('abba',)", "('abacdfgdcaba',)", "('aabaa' * 7,)", "('a' * 200000,)",
            "import random\nrandom.seed(81)\nargs = (''.join(random.choice('ab') for _ in range(200000)),)", "args = (('ab' * 50000) + ('ba' * 50000),)"],
time_mult=3,
mutants=[("p[i] = min(r - i, p[2 * c - i])", "p[i] = p[2 * c - i]"), ("return sum((v + 1) // 2 for v in p)", "return sum(v // 2 for v in p)")]))

P.append(dict(id="vhard_007", entry="tsp_cycle_cost", prompt=r'''from typing import List


def tsp_cycle_cost(dist: List[List[int]]) -> int:
    """dist is an n x n matrix (1 <= n <= 12) of non-negative travel costs, not necessarily symmetric. Return the minimum
    cost of a round trip that starts at city 0, visits every other city exactly once and returns to city 0 (0 for one
    city). Trying every order is too slow for n = 12.
    >>> tsp_cycle_cost([[0, 10, 15, 20], [10, 0, 35, 25], [15, 35, 0, 30], [20, 25, 30, 0]])
    80
    """
''', solution=r'''    n = len(dist)
    if n == 1:
        return 0
    FULL = 1 << n; INF = float("inf")
    dp = [[INF] * n for _ in range(FULL)]; dp[1][0] = 0
    for mask in range(1, FULL, 2):
        row = dp[mask]
        for last in range(n):
            cur = row[last]
            if cur == INF:
                continue
            for nx in range(n):
                if mask >> nx & 1:
                    continue
                nm = mask | (1 << nx); val = cur + dist[last][nx]
                if val < dp[nm][nx]:
                    dp[nm][nx] = val
    return min(dp[FULL - 1][last] + dist[last][0] for last in range(1, n))
''', tests=["([[0, 10, 15, 20], [10, 0, 35, 25], [15, 35, 0, 30], [20, 25, 30, 0]],)", "([[0]],)", "([[0, 3], [8, 0]],)", "([[0, 1, 9], [9, 0, 1], [1, 9, 0]],)",
            "([[0, 2, 9, 10], [1, 0, 6, 4], [15, 7, 0, 8], [6, 3, 12, 0]],)", "([[(i * 17 + j * 31) % 23 if i != j else 0 for j in range(9)] for i in range(9)],)",
            "import random\nrandom.seed(91)\nargs = ([[0 if i == j else random.randint(1, 100) for j in range(12)] for i in range(12)],)"],
time_mult=4,
mutants=[("return min(dp[FULL - 1][last] + dist[last][0] for last in range(1, n))", "return min(dp[FULL - 1][last] for last in range(1, n))"),
         ("if mask >> nx & 1:\n                    continue", "if nx == last or nx == 0:\n                    continue")]))

P.append(dict(id="vhard_008", entry="digit_constrained_count", prompt=r'''def digit_constrained_count(lo: int, hi: int, k: int) -> int:
    """Count the integers x with lo <= x <= hi (0 <= lo <= hi <= 10**18) whose decimal digit sum is divisible by k
    (1 <= k <= 100) and in which no two adjacent digits are equal (0 itself counts if k divides 0, which it always does).
    >>> digit_constrained_count(0, 20, 1)
    20
    >>> digit_constrained_count(10, 30, 3)
    7
    """
''', solution=r'''    from functools import lru_cache
    def f(N):
        if N < 0:
            return 0
        ds = list(map(int, str(N)))
        @lru_cache(maxsize=None)
        def go(i, tight, started, prev, mod):
            if i == len(ds):
                return 1 if mod == 0 else 0
            lim = ds[i] if tight else 9; total = 0
            for d in range(lim + 1):
                nt = tight and d == lim
                if not started:
                    if d == 0:
                        total += go(i + 1, nt, False, -1, 0)
                    else:
                        total += go(i + 1, nt, True, d, d % k)
                elif d != prev:
                    total += go(i + 1, nt, True, d, (mod + d) % k)
            return total
        return go(0, True, False, -1, 0)
    return f(hi) - f(lo - 1)
''', tests=["(0, 20, 1)", "(10, 30, 3)", "(0, 0, 7)", "(5, 5, 5)", "(11, 11, 1)", "(0, 1000, 1)", "(100, 999, 9)", "(123456, 987654, 13)", "(0, 10 ** 18, 1)", "(10 ** 17, 10 ** 18, 97)",
            "(999999999999, 1000000000123, 4)"],
time_mult=3,
mutants=[("elif d != prev:", "else:"), ("total += go(i + 1, nt, False, -1, 0)", "total += go(i + 1, nt, True, 0, 0)"), ("return f(hi) - f(lo - 1)", "return f(hi) - f(lo)")]))

P.append(dict(id="vhard_009", entry="split_take_game", prompt=r'''from typing import List


def split_take_game(heaps: List[int], take: List[int]) -> bool:
    """Two players alternate moves on heaps of stones (each heap <= 300). A move either removes t stones from one heap
    for some t in `take` (t >= 1 and at most the heap size), or splits one heap into two non-empty heaps of different
    sizes. A player who cannot move loses. Return True if the first player can force a win.
    >>> split_take_game([1], [1])
    True
    >>> split_take_game([2], [1])
    False
    """
''', solution=r'''    M = max(heaps, default=0); g = [0] * (M + 1)
    for n in range(1, M + 1):
        opts = {g[n - t] for t in take if t <= n}
        for a in range(1, (n + 1) // 2):
            opts.add(g[a] ^ g[n - a])
        m = 0
        while m in opts:
            m += 1
        g[n] = m
    x = 0
    for h in heaps:
        x ^= g[h]
    return x != 0
''', tests=["([1], [1])", "([2], [1])", "([], [1])", "([3], [5])", "([4], [5])", "([7, 7], [1, 2])", "([7, 8], [1, 2])", "([10, 20, 30], [2, 3])", "([300], [1, 4, 9])",
            "([5, 6, 11, 250], [3])", "([299, 1, 17], [1, 2, 3, 4, 5])", "([21], [2])", "([28, 34], [5])", "([33, 24, 35], [3, 5])"],
mutants=[("for a in range(1, (n + 1) // 2):", "for a in range(1, n // 2 + 1):"), ("opts.add(g[a] ^ g[n - a])", "opts.add(g[a] + g[n - a])"), ("opts = {g[n - t] for t in take if t <= n}", "opts = {g[n - t] for t in take if t < n}")]))

P.append(dict(id="vhard_010", entry="linear_recurrence_nth", prompt=r'''from typing import List


def linear_recurrence_nth(coeffs: List[int], init: List[int], n: int, mod: int) -> int:
    """The sequence a has a_i = init[i] for i < k = len(coeffs) (1 <= k <= 10) and a_i = coeffs[0] * a_(i-1) + coeffs[1] *
    a_(i-2) + ... + coeffs[k-1] * a_(i-k) for i >= k. Return a_n modulo mod (mod >= 1, n up to 10**18).
    >>> linear_recurrence_nth([1, 1], [0, 1], 10, 1000)
    55
    """
''', solution=r'''    k = len(coeffs)
    if n < k:
        return init[n] % mod
    M = [[0] * k for _ in range(k)]
    M[0] = [c % mod for c in coeffs]
    for i in range(1, k):
        M[i][i - 1] = 1
    def mul(A, B):
        return [[sum(A[i][t] * B[t][j] for t in range(k)) % mod for j in range(k)] for i in range(k)]
    R = [[int(i == j) % mod for j in range(k)] for i in range(k)]; P = M; e = n - (k - 1)
    while e:
        if e & 1:
            R = mul(R, P)
        P = mul(P, P); e >>= 1
    state = [init[k - 1 - i] for i in range(k)]
    return sum(R[0][j] * state[j] for j in range(k)) % mod
''', tests=["([1, 1], [0, 1], 10, 1000)", "([1, 1], [0, 1], 10 ** 18, 10 ** 9 + 7)", "([2], [3], 0, 100)", "([2], [3], 5, 1000)", "([1, 1], [0, 1], 5, 1)",
            "([0, 0, 1], [1, 2, 3], 10 ** 15, 998244353)", "([3, -1, 4, 1], [5, 9, 2, 6], 123456789012, 1000003)", "([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], list(range(10)), 9, 7)",
            "([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], list(range(10)), 10 ** 18 - 1, 10 ** 9 + 9)"],
mutants=[("e = n - (k - 1)", "e = n - k"), ("state = [init[k - 1 - i] for i in range(k)]", "state = [init[i] for i in range(k)]"), ("M[i][i - 1] = 1", "M[i][i] = 1")]))

P.append(dict(id="vhard_011", entry="binomial_mod_prime", prompt=r'''def binomial_mod_prime(n: int, r: int, p: int) -> int:
    """C(n, r) modulo the prime p (2 <= p <= 100_000), where 0 <= n <= 10**18 (C(n, r) = 0 if r < 0 or r > n).
    >>> binomial_mod_prime(10, 3, 7)
    1
    >>> binomial_mod_prime(4, 2, 3)
    0
    """
''', solution=r'''    if r < 0 or r > n:
        return 0
    fact = [1] * p
    for i in range(1, p):
        fact[i] = fact[i - 1] * i % p
    def small(a, b):
        if b > a:
            return 0
        return fact[a] * pow(fact[b], p - 2, p) % p * pow(fact[a - b], p - 2, p) % p
    res = 1
    while n or r:
        res = res * small(n % p, r % p) % p
        n //= p; r //= p
    return res
''', tests=["(10, 3, 7)", "(4, 2, 3)", "(0, 0, 2)", "(5, 6, 13)", "(5, -1, 13)", "(1000, 500, 2)", "(10 ** 18, 10 ** 9, 99991)", "(10 ** 18, 123456789123, 2)", "(97, 13, 97)",
            "(123456789, 98765, 10007)", "(999999999999999999, 500000000000000000, 3)", "(10, 2, 13)", "(20, 7, 101)"],
mutants=[("        if b > a:\n            return 0\n", ""), ("res = res * small(n % p, r % p) % p", "res = res * (small(n % p, r % p) if r % p <= n % p else 1) % p"),
         ("return fact[a] * pow(fact[b], p - 2, p) % p * pow(fact[a - b], p - 2, p) % p", "return fact[a] * pow(fact[b], p - 2, p) % p")]))

P.append(dict(id="vhard_012", entry="crt_general", prompt=r'''from typing import List


def crt_general(remainders: List[int], moduli: List[int]) -> int:
    """Smallest non-negative x with x % moduli[i] == remainders[i] % moduli[i] for every i (moduli are positive and need
    not be pairwise coprime; numbers can exceed 10**18). Return -1 if no such x exists, and 0 for empty lists.
    >>> crt_general([2, 3, 2], [3, 5, 7])
    23
    >>> crt_general([1, 2], [2, 4])
    -1
    """
''', solution=r'''    from math import gcd
    x, m = 0, 1
    for r, mi in zip(remainders, moduli):
        r %= mi
        g = gcd(m, mi)
        if (r - x) % g:
            return -1
        l = m // g * mi
        mg = mi // g
        t = (r - x) // g * pow(m // g, -1, mg) % mg if mg > 1 else 0
        x = (x + m * t) % l; m = l
    return x
''', tests=["([2, 3, 2], [3, 5, 7])", "([1, 2], [2, 4])", "([], [])", "([5], [7])", "([12], [7])", "([3, 5], [4, 6])", "([0, 0, 0], [6, 10, 15])", "([1, 1, 1], [6, 10, 15])",
            "([4, 7], [6, 9])", "([123456789, 987654321], [10 ** 9 + 7, 998244353])", "([2, 3, 4, 5, 6], [10 ** 12, 999999999989, 10 ** 12 + 39, 7, 11])", "([-1, -1], [4, 6])", "([0, 0, 1], [2, 4, 3])", "([3, 9, 1, 5], [6, 12, 10, 7])"],
mutants=[("        if (r - x) % g:\n            return -1\n", ""), ("l = m // g * mi", "l = m * mi"), ("x = (x + m * t) % l; m = l", "x = (x + m * t) % l; m = m * mi")]))

P.append(dict(id="vhard_013", entry="factorize_large", prompt=r'''from typing import List


def factorize_large(n: int) -> List[int]:
    """Prime factors of 1 <= n <= 10**18 in non-decreasing order, with multiplicity ([] for 1). n may be a product of two
    primes near 10**9, so trial division is too slow.
    >>> factorize_large(600851475143)
    [71, 839, 1471, 6857]
    >>> factorize_large(1)
    []
    """
''', solution=r'''    import math, random
    BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    def is_prime(m):
        if m < 2:
            return False
        for q in BASES:
            if m % q == 0:
                return m == q
        d = m - 1; s = 0
        while d % 2 == 0:
            d //= 2; s += 1
        for a in BASES:
            x = pow(a, d, m)
            if x in (1, m - 1):
                continue
            for _ in range(s - 1):
                x = x * x % m
                if x == m - 1:
                    break
            else:
                return False
        return True
    def rho(m):
        rng = random.Random(m)
        while True:
            c = rng.randrange(1, m); x = y = rng.randrange(2, m); d = 1
            while d == 1:
                x = (x * x + c) % m; y = (y * y + c) % m; y = (y * y + c) % m
                d = math.gcd(abs(x - y), m)
            if d != m:
                return d
    out = []
    def fac(m):
        if m == 1:
            return
        if is_prime(m):
            out.append(m)
            return
        for q in BASES:
            if m % q == 0:
                out.append(q); fac(m // q)
                return
        d = rho(m); fac(d); fac(m // d)
    fac(n)
    return sorted(out)
''', tests=["(600851475143,)", "(1,)", "(2,)", "(97,)", "(2 ** 60,)", "(1000000007 * 998244353,)", "((10 ** 9 + 7) ** 2,)", "(614889782588491410,)", "(999999999999999989,)",
            "(999999999999999999,)", "(1000000000000000000,)", "(999999866000004473,)", "(3 * 5 * 7 * 1000003 * 1000033,)"],
time_mult=3,
mutants=[("if x in (1, m - 1):", "if x == 1:"), ("for _ in range(s - 1):", "for _ in range(max(s - 2, 0)):"), ("out.append(q); fac(m // q)", "out.append(q); fac(m // q // q if m % (q * q) == 0 else m // q)")]))

P.append(dict(id="vhard_014", entry="weighted_eight_puzzle", prompt=r'''from typing import List


def weighted_eight_puzzle(board: List[List[int]]) -> int:
    """board is 3 x 3 with tiles 1-8 and 0 for the gap. A move slides a tile next to the gap (up, down, left or right) into
    it and costs the number on that tile. Return the minimum total cost to reach [[1, 2, 3], [4, 5, 6], [7, 8, 0]], or
    -1 if that position cannot be reached.
    >>> weighted_eight_puzzle([[1, 2, 3], [4, 5, 6], [7, 0, 8]])
    8
    >>> weighted_eight_puzzle([[1, 2, 3], [4, 5, 6], [8, 7, 0]])
    -1
    """
''', solution=r'''    import heapq
    start = "".join(str(x) for row in board for x in row); goal = "123456780"
    nbr = [(1, 3), (0, 2, 4), (1, 5), (0, 4, 6), (1, 3, 5, 7), (2, 4, 8), (3, 7), (4, 6, 8), (5, 7)]
    def parity(s):
        a = [c for c in s if c != "0"]
        return sum(1 for i in range(8) for j in range(i + 1, 8) if a[i] > a[j]) % 2
    if parity(start) != parity(goal):
        return -1
    dist = {start: 0}; heap = [(0, start)]
    while heap:
        d, s = heapq.heappop(heap)
        if s == goal:
            return d
        if d > dist[s]:
            continue
        z = s.index("0")
        for j in nbr[z]:
            t = list(s); t[z], t[j] = t[j], t[z]; t = "".join(t); nd = d + int(s[j])
            if nd < dist.get(t, float("inf")):
                dist[t] = nd; heapq.heappush(heap, (nd, t))
    return -1
''', tests=["([[1, 2, 3], [4, 5, 6], [7, 0, 8]],)", "([[1, 2, 3], [4, 5, 6], [8, 7, 0]],)", "([[1, 2, 3], [4, 5, 6], [7, 8, 0]],)", "([[1, 2, 3], [4, 0, 6], [7, 5, 8]],)",
            "([[0, 1, 2], [3, 4, 5], [6, 7, 8]],)", "([[8, 6, 7], [2, 5, 4], [3, 0, 1]],)", "([[2, 1, 3], [4, 5, 6], [7, 8, 0]],)"],
time_mult=6,
mutants=[("nd = d + int(s[j])", "nd = d + 1"), ("nd = d + int(s[j])", "nd = d + int(s[j]) * (j % 2 + 1)")]))

P.append(dict(id="vhard_015", entry="mini_sql", prompt=r'''from typing import Dict, List


def mini_sql(rows: List[Dict[str, object]], query: str) -> List[tuple]:
    """Run a query over rows (dicts with the same keys; each column holds only ints or only strings). Grammar, keywords
    in upper case, tokens separated by optional spaces:
        SELECT cols [WHERE cond] [ORDER BY col [ASC|DESC] {, col [ASC|DESC]}] [LIMIT n]
    cols is "*" (all columns, in the key order of the first row) or a comma-separated list of column names. cond combines
    comparisons "col op literal" (op one of = != < <= > >=; a literal is an integer, possibly negative, or a single-quoted
    string without quotes inside) with AND and OR (AND binds tighter) and parentheses; a literal always has the column's
    type. Sorting is stable, keys are applied in priority order, ASC is the default. LIMIT keeps the first n rows after
    sorting. Return one tuple of the selected values per resulting row.
    >>> rows = [{"name": "ann", "age": 31, "city": "Oslo"}, {"name": "bob", "age": 25, "city": "Rome"}, {"name": "cy", "age": 31, "city": "Rome"}]
    >>> mini_sql(rows, "SELECT name, age WHERE age > 26 OR city = 'Rome' ORDER BY age DESC, name LIMIT 2")
    [('ann', 31), ('cy', 31)]
    """
''', solution=r'''    import re
    toks = re.findall(r"\s*(-?\d+|'[^']*'|<=|>=|!=|=|<|>|,|\(|\)|\*|[A-Za-z_][A-Za-z_0-9]*)", query); pos = 0
    def peek():
        return toks[pos] if pos < len(toks) else None
    def take():
        nonlocal pos
        pos += 1
        return toks[pos - 1]
    take()
    cols = [take()]
    while peek() == ",":
        take(); cols.append(take())
    OPS = {"=": lambda a, b: a == b, "!=": lambda a, b: a != b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
           ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
    def or_expr():
        left = and_expr()
        while peek() == "OR":
            take(); right = and_expr(); left = (lambda a, b: lambda r: a(r) or b(r))(left, right)
        return left
    def and_expr():
        left = atom()
        while peek() == "AND":
            take(); right = atom(); left = (lambda a, b: lambda r: a(r) and b(r))(left, right)
        return left
    def atom():
        if peek() == "(":
            take(); e = or_expr(); take()
            return e
        col = take(); f = OPS[take()]; lit = take()
        val = lit[1:-1] if lit.startswith("'") else int(lit)
        return lambda r: f(r[col], val)
    cond = None
    if peek() == "WHERE":
        take(); cond = or_expr()
    order = []
    if peek() == "ORDER":
        take(); take()
        while True:
            col = take(); desc = False
            if peek() in ("ASC", "DESC"):
                desc = take() == "DESC"
            order.append((col, desc))
            if peek() != ",":
                break
            take()
    limit = None
    if peek() == "LIMIT":
        take(); limit = int(take())
    res = [r for r in rows if cond is None or cond(r)]
    for col, desc in reversed(order):
        res.sort(key=lambda r: r[col], reverse=desc)
    if limit is not None:
        res = res[:limit]
    if cols == ["*"]:
        cols = list(rows[0].keys()) if rows else []
    return [tuple(r[c] for c in cols) for r in res]
''', tests=["([{'name': 'ann', 'age': 31, 'city': 'Oslo'}, {'name': 'bob', 'age': 25, 'city': 'Rome'}, {'name': 'cy', 'age': 31, 'city': 'Rome'}], \"SELECT name, age WHERE age > 26 OR city = 'Rome' ORDER BY age DESC, name LIMIT 2\")",
            "([], 'SELECT *')", "([{'a': 1, 'b': 'x'}, {'a': 2, 'b': 'y'}], 'SELECT *')", "([{'a': 1, 'b': 'x'}, {'a': 2, 'b': 'y'}], 'SELECT b,a ORDER BY a DESC')",
            "([{'k': i, 'g': 'abc'[i % 3], 'v': (i * 7) % 5} for i in range(12)], \"SELECT k WHERE g = 'a' AND v >= 2 OR g = 'c' AND v < 1\")",
            "([{'k': i, 'g': 'abc'[i % 3], 'v': (i * 7) % 5} for i in range(12)], \"SELECT k, v WHERE (g = 'a' OR g = 'c') AND v >= 2 ORDER BY v, k DESC\")",
            "([{'k': i, 'g': 'abc'[i % 3], 'v': (i * 7) % 5} for i in range(12)], 'SELECT g, k ORDER BY g DESC, v ASC LIMIT 5')",
            "([{'n': -3}, {'n': 0}, {'n': -10}, {'n': 4}], 'SELECT n WHERE n != 0 AND n <= -3 ORDER BY n')", "([{'n': 5}, {'n': 1}], 'SELECT n LIMIT 0')",
            "([{'s': 'b', 't': 2}, {'s': 'a', 't': 2}, {'s': 'c', 't': 1}, {'s': 'a', 't': 1}], 'SELECT s, t ORDER BY t')"],
mutants=[("for col, desc in reversed(order):", "for col, desc in order:"), ("val = lit[1:-1] if lit.startswith(\"'\") else int(lit)", "val = lit.strip(\"'\")"),
         ("desc = take() == \"DESC\"", "take()"), ("            take(); right = atom(); left = (lambda a, b: lambda r: a(r) and b(r))(left, right)", "            take(); right = or_expr(); left = (lambda a, b: lambda r: a(r) and b(r))(left, right)")]))

P.append(dict(id="vhard_016", entry="parse_relaxed_json", prompt=r'''def parse_relaxed_json(text: str):
    r"""Parse a relaxed form of JSON into Python values (dict, list, str, int, float, True, False, None). On top of
    standard JSON it allows: // comments to the end of the line and /* block */ comments wherever whitespace may appear,
    a trailing comma after the last element of an array or object, strings in single quotes as well as double quotes,
    and object keys written as bare identifiers (letters, digits, '_' and '$', not starting with a digit). Escapes are
    \" \' \\ \/ \b \f \n \r \t and \uXXXX (a surrogate pair written as two \u escapes is one character). Numbers follow
    JSON: an int if there is no fraction or exponent, else a float. The input is always valid.
    >>> parse_relaxed_json("{a: 1, 'b': [true, null, 2.5e1,], /* note */ c: {}}")
    {'a': 1, 'b': [True, None, 25.0], 'c': {}}
    """
''', solution=r'''    import re
    s = text; i = 0; n = len(s)
    NUM = re.compile(r"-?\d+(\.\d+)?([eE][+-]?\d+)?")
    def skip():
        nonlocal i
        while i < n:
            if s[i] in " \t\r\n":
                i += 1
            elif s.startswith("//", i):
                j = s.find("\n", i); i = n if j == -1 else j + 1
            elif s.startswith("/*", i):
                i = s.find("*/", i + 2) + 2
            else:
                break
    def string():
        nonlocal i
        q = s[i]; i += 1; out = []
        while s[i] != q:
            if s[i] == "\\":
                e = s[i + 1]
                if e == "u":
                    cp = int(s[i + 2:i + 6], 16); i += 6
                    if 0xD800 <= cp < 0xDC00 and s.startswith("\\u", i):
                        lo = int(s[i + 2:i + 6], 16)
                        if 0xDC00 <= lo < 0xE000:
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); i += 6
                    out.append(chr(cp))
                    continue
                out.append({"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}.get(e, e)); i += 2
            else:
                out.append(s[i]); i += 1
        i += 1
        return "".join(out)
    def value():
        nonlocal i
        skip(); c = s[i]
        if c == "{":
            i += 1; obj = {}
            while True:
                skip()
                if s[i] == "}":
                    i += 1
                    return obj
                if s[i] in "\"'":
                    key = string()
                else:
                    j = i
                    while j < n and (s[j].isalnum() or s[j] in "_$"):
                        j += 1
                    key = s[i:j]; i = j
                skip(); i += 1
                obj[key] = value(); skip()
                if s[i] == ",":
                    i += 1
        if c == "[":
            i += 1; arr = []
            while True:
                skip()
                if s[i] == "]":
                    i += 1
                    return arr
                arr.append(value()); skip()
                if s[i] == ",":
                    i += 1
        if c in "\"'":
            return string()
        for word, val in (("true", True), ("false", False), ("null", None)):
            if s.startswith(word, i):
                i += len(word)
                return val
        m = NUM.match(s, i); i = m.end()
        return float(m.group(0)) if (m.group(1) or m.group(2)) else int(m.group(0))
    return value()
''', tests=["(\"{a: 1, 'b': [true, null, 2.5e1,], /* note */ c: {}}\",)", "('0',)", "('  -12 ',)", "('[]',)", "('[1, -0.5, 3E2, 4e-1]',)", "('\"tab\\\\there\"',)",
            "(\"{'it\\\\'s': 'say \\\"hi\\\"', $x_1: false}\",)", "('// lead\\n[1, // one\\n 2 /* two */, ]',)", "('\"\\\\u00e9\\\\u4e2d\\\\ud83d\\\\ude00\\\\/\"',)",
            "('{\"nested\": {\"deep\": [[], [{}], [[\"x\"]]]}, \"n\": null,}',)", "('/* a */ {/* b */ k /* c */ : /* d */ \"v\" /* e */ , /* f */ } /* g */',)",
            "('[\"a\\\\\\\\b\", \"line\\\\nnext\", \"\\\\b\\\\f\\\\r\"]',)"],
mutants=[("out.append({\"n\": \"\\n\", \"t\": \"\\t\", \"r\": \"\\r\", \"b\": \"\\b\", \"f\": \"\\f\"}.get(e, e)); i += 2", "out.append(e); i += 2"),
         ("            elif s.startswith(\"/*\", i):\n                i = s.find(\"*/\", i + 2) + 2\n", ""),
         ("return float(m.group(0)) if (m.group(1) or m.group(2)) else int(m.group(0))", "return float(m.group(0)) if m.group(1) else int(float(m.group(0)))"),
         ("                    while j < n and (s[j].isalnum() or s[j] in \"_$\"):", "                    while j < n and s[j].isalnum():")]))

P.append(dict(id="vhard_017", entry="render_template", prompt=r'''def render_template(template: str, context: dict) -> str:
    """Render a small template language.
      {{ path }}            insert a value; path is name or name.key.key... (dict keys, or list indexes written as
                            digits); optional filters after '|': upper, lower, len (e.g. {{ user.name|upper }}).
                            A missing value or None renders as "" and filters treat it as "".
      {% for x in path %}...{% endfor %}   repeat the body for each item of the list at path (a missing list repeats
                            zero times); inside, x is the item and loop.index is the 1-based position.
      {% if path %}...{% else %}...{% endif %}   (the else part is optional; "if not path" negates) chooses by Python
                            truthiness, a missing value counting as false.
    Blocks nest; inner loop variables hide outer names. Spaces inside the braces are optional. Other text is copied.
    >>> render_template("Hi {{ user.name|upper }}!{% for t in tags %} {{loop.index}}:{{ t }}{% endfor %}{% if not admin %} (guest){% endif %}", {"user": {"name": "ada"}, "tags": ["x", "y"]})
    'Hi ADA! 1:x 2:y (guest)'
    """
''', solution=r'''    import re
    parts = re.split(r"({{.*?}}|{%.*?%})", template, flags=re.S); pos = 0
    def parse(stop):
        nonlocal pos
        nodes = []
        while pos < len(parts):
            p = parts[pos]
            if p.startswith("{%"):
                words = p[2:-2].split()
                if words[0] in stop:
                    return nodes, words[0]
                pos += 1
                if words[0] == "for":
                    body, _ = parse(("endfor",)); pos += 1
                    nodes.append(("for", words[1], words[3], body))
                elif words[0] == "if":
                    neg = words[1] == "not"; path = words[2] if neg else words[1]
                    body, end = parse(("else", "endif")); pos += 1; other = []
                    if end == "else":
                        other, _ = parse(("endif",)); pos += 1
                    nodes.append(("if", neg, path, body, other))
                continue
            if p.startswith("{{"):
                inner = [x.strip() for x in p[2:-2].split("|")]
                nodes.append(("var", inner[0], inner[1:]))
            elif p:
                nodes.append(("text", p))
            pos += 1
        return nodes, None
    MISSING = object()
    def lookup(path, scopes):
        keys = path.split(".")
        for sc in reversed(scopes):
            if keys[0] in sc:
                cur = sc[keys[0]]
                break
        else:
            return MISSING
        for key in keys[1:]:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            elif isinstance(cur, (list, tuple)) and key.isdigit() and int(key) < len(cur):
                cur = cur[int(key)]
            else:
                return MISSING
        return cur
    def render(nodes, scopes):
        out = []
        for node in nodes:
            kind = node[0]
            if kind == "text":
                out.append(node[1])
            elif kind == "var":
                v = lookup(node[1], scopes)
                if v is MISSING or v is None:
                    v = ""
                for f in node[2]:
                    v = str(v).upper() if f == "upper" else str(v).lower() if f == "lower" else len(v)
                out.append(str(v))
            elif kind == "for":
                seq = lookup(node[2], scopes)
                if seq is MISSING or seq is None:
                    seq = []
                for i, item in enumerate(seq, 1):
                    out.append(render(node[3], scopes + [{node[1]: item, "loop": {"index": i}}]))
            else:
                v = lookup(node[2], scopes); t = v is not MISSING and bool(v)
                if node[1]:
                    t = not t
                out.append(render(node[3] if t else node[4], scopes))
        return "".join(out)
    tree, _ = parse(())
    return render(tree, [context])
''', tests=["('Hi {{ user.name|upper }}!{% for t in tags %} {{loop.index}}:{{ t }}{% endfor %}{% if not admin %} (guest){% endif %}', {'user': {'name': 'ada'}, 'tags': ['x', 'y']})",
            "('', {})", "('plain text', {'a': 1})", "('[{{ missing }}][{{ missing|len }}][{{ none|upper }}][{{ n }}]', {'none': None, 'n': 0})",
            "('{% for row in grid %}{% for c in row %}{{ c }}{% endfor %};{% endfor %}', {'grid': [[1, 2], [], [3]]})",
            "('{% for x in xs %}{% for x in ys %}{{ x }}{% endfor %}{{ x }}|{% endfor %}', {'xs': ['a', 'b'], 'ys': [1, 2]})",
            "('{% if flag %}yes{% else %}no{% endif %}/{% if list %}L{% endif %}/{% if not zero %}Z{% endif %}', {'flag': 'x', 'list': [], 'zero': 0})",
            "('{{ items.1.name|lower }} {{ items.5.name }} {{ items|len }} {{ items.0 }}', {'items': [{'name': 'A'}, {'name': 'BoB'}]})",
            "('{%for i in n%}{{loop.index}}{%if i%}+{%else%}-{%endif%}{%endfor%}', {'n': [True, 0, 'z']})", "('{{ loop.index }}{% for a in b %}{{ loop.index }}{% endfor %}{{ loop.index }}', {'b': [1, 1, 1], 'loop': {'index': 'top'}})"],
mutants=[("for sc in reversed(scopes):", "for sc in scopes:"), ("out.append(render(node[3] if t else node[4], scopes))", "out.append(render(node[3], scopes) if t else \"\")"),
         ("for i, item in enumerate(seq, 1):", "for i, item in enumerate(seq):"), ("                if v is MISSING or v is None:\n                    v = \"\"\n                for f", "                if v is MISSING:\n                    v = \"\"\n                for f")]))

P.append(dict(id="vhard_018", entry="order_book_trades", prompt=r'''from typing import List, Tuple


def order_book_trades(orders: List[tuple]) -> List[Tuple[int, int, int, int]]:
    """Process limit orders in sequence. An order is ("buy", id, price, qty), ("sell", id, price, qty) or ("cancel", id);
    ids are unique. An incoming buy trades with resting sells whose price is <= its price, best (lowest) price first and,
    at equal prices, the earliest resting order first; a sell trades with resting buys priced >= its price, highest
    price first, then earliest. Each trade happens at the resting order's price for as much quantity as both have left.
    Any unfilled quantity of the incoming order then rests in the book. A cancel removes what is left of a resting order
    (unknown or finished ids are ignored). Return the trades as (buy_id, sell_id, price, qty) in execution order.
    >>> order_book_trades([("sell", 1, 101, 5), ("sell", 2, 100, 3), ("buy", 3, 101, 6), ("cancel", 1), ("buy", 4, 105, 2)])
    [(3, 2, 100, 3), (3, 1, 101, 3)]
    """
''', solution=r'''    import heapq
    buys = []; sells = []; live = {}; seq = 0; trades = []
    for o in orders:
        if o[0] == "cancel":
            live.pop(o[1], None)
            continue
        side, oid, price, qty = o
        book, other = (buys, sells) if side == "buy" else (sells, buys)
        while qty > 0 and other:
            key, _, rid = other[0]
            if rid not in live:
                heapq.heappop(other)
                continue
            rprice = key if side == "buy" else -key
            if (side == "buy" and rprice > price) or (side == "sell" and rprice < price):
                break
            q = min(qty, live[rid])
            trades.append((oid, rid, rprice, q) if side == "buy" else (rid, oid, rprice, q))
            qty -= q; live[rid] -= q
            if live[rid] == 0:
                del live[rid]; heapq.heappop(other)
        if qty > 0:
            seq += 1; live[oid] = qty
            heapq.heappush(book, (-price if side == "buy" else price, seq, oid))
    return trades
''', tests=["([('sell', 1, 101, 5), ('sell', 2, 100, 3), ('buy', 3, 101, 6), ('cancel', 1), ('buy', 4, 105, 2)],)", "([],)", "([('buy', 1, 10, 5), ('cancel', 1), ('sell', 2, 1, 5)],)",
            "([('buy', 1, 10, 5), ('buy', 2, 11, 5), ('buy', 3, 11, 5), ('sell', 4, 10, 12)],)", "([('sell', 1, 50, 10), ('buy', 2, 49, 10), ('sell', 3, 49, 4), ('buy', 4, 60, 20), ('sell', 5, 1, 30)],)",
            "([('buy', 1, 5, 1), ('buy', 2, 5, 1), ('cancel', 1), ('cancel', 9), ('sell', 3, 5, 2), ('buy', 4, 6, 1)],)",
            "([('sell', i, 100 + (i * 7) % 5, 1 + i % 3) for i in range(1, 15)] + [('buy', 99, 103, 12), ('cancel', 4), ('buy', 100, 200, 100)],)"],
mutants=[("trades.append((oid, rid, rprice, q) if side == \"buy\" else (rid, oid, rprice, q))", "trades.append((oid, rid, price, q) if side == \"buy\" else (rid, oid, price, q))"),
         ("heapq.heappush(book, (-price if side == \"buy\" else price, seq, oid))", "heapq.heappush(book, (-price if side == \"buy\" else price, -seq, oid))"),
         ("            live.pop(o[1], None)\n            continue", "            continue")]))

P.append(dict(id="vhard_019", entry="stack_lang_eval", prompt=r'''from typing import List


def stack_lang_eval(program: str) -> List[int]:
    """Run a small stack language and return the final stack (bottom first). Tokens are separated by whitespace and are
    case-insensitive. An integer (optionally negative) is pushed. Built-in words: + - * / (pop b, pop a, push a op b; '/'
    truncates toward zero), dup, drop, swap, over. ": name body ;" defines (or redefines) a word, including built-in
    names; numbers are never redefined. A definition captures the meaning its words have when it is defined, so
    redefining a word later does not change earlier definitions that used it. Programs are always valid.
    >>> stack_lang_eval(": square dup * ; 3 square 4 square +")
    [25]
    >>> stack_lang_eval(": foo 5 ; : bar foo ; : foo 6 ; bar foo")
    [5, 6]
    """
''', solution=r'''    defs = {}
    def expand(tok):
        t = tok.lower()
        return list(defs[t]) if t in defs else [t]
    st = []
    def run(op):
        if op.lstrip("-").isdigit():
            st.append(int(op))
        elif op in ("+", "-", "*", "/"):
            b = st.pop(); a = st.pop()
            if op == "+":
                st.append(a + b)
            elif op == "-":
                st.append(a - b)
            elif op == "*":
                st.append(a * b)
            else:
                q = abs(a) // abs(b); st.append(q if (a >= 0) == (b > 0) else -q)
        elif op == "dup":
            st.append(st[-1])
        elif op == "drop":
            st.pop()
        elif op == "swap":
            st[-1], st[-2] = st[-2], st[-1]
        elif op == "over":
            st.append(st[-2])
    tokens = program.split(); i = 0
    while i < len(tokens):
        t = tokens[i].lower()
        if t == ":":
            name = tokens[i + 1].lower(); j = i + 2; body = []
            while tokens[j] != ";":
                body += expand(tokens[j]); j += 1
            defs[name] = body; i = j + 1
            continue
        for op in expand(t):
            run(op)
        i += 1
    return st
''', tests=["(': square dup * ; 3 square 4 square +',)", "(': foo 5 ; : bar foo ; : foo 6 ; bar foo',)", "('',)", "('1 2 3 swap over drop',)", "('-7 2 / 7 -2 / -7 -2 / 7 2 /',)",
            "(': + * ; 3 4 +',)", "(': swap dup ; 1 swap',)", "(': foo 10 ; : foo foo 1 + ; foo',)", "('1 DUP Dup dUp + + +',)", "(': a 1 ; : b a a + ; : a 100 ; b a : c b b * ; c',)",
            "('5 3 - 2 * 4 over over / swap -',)", "('1 2 3 over',)", "(': SQ DUP * ; 3 sq 2 SQ',)"],
mutants=[("body += expand(tokens[j]); j += 1", "body.append(tokens[j].lower()); j += 1"), ("q = abs(a) // abs(b); st.append(q if (a >= 0) == (b > 0) else -q)", "st.append(a // b)"),
         ("        t = tok.lower()\n        return list(defs[t])", "        t = tok\n        return list(defs[t])"), ("st.append(st[-2])", "st.append(st[0])")]))

P.append(dict(id="vhard_020", entry="resolve_dependencies", prompt=r'''from typing import Dict, Optional


def resolve_dependencies(index: Dict[str, Dict[str, Dict[str, str]]], requirements: Dict[str, str]) -> Optional[Dict[str, str]]:
    """index[package][version] maps each dependency of that version to a constraint. Versions are "X.Y.Z" (compared as
    numbers). A constraint is "" or "*" (anything) or comma-separated clauses like ">=1.2.0", "<2.0.0", "==1.4.1",
    "!=1.3.0", ">", "<=" (spaces allowed). requirements maps root packages to constraints.
    Choose one version for every package that is required (by the root or by a chosen version) so that every
    constraint on it holds, using this search: repeatedly take the alphabetically smallest required package without a
    version, try its versions from highest to lowest, skip a version that breaks a constraint already known for it or
    whose own dependency constraints are broken by already chosen versions, otherwise choose it and continue; when
    nothing fits, go back to the most recent choice and try its next version. Return the first complete choice found as
    {package: version}, or None if there is none.
    >>> idx = {"app": {"1.0.0": {"lib": ">=2.0.0", "util": "<1.5.0"}}, "lib": {"2.1.0": {"util": ">=1.4.0"}, "2.0.0": {}}, "util": {"1.5.0": {}, "1.4.2": {}, "1.3.0": {}}}
    >>> resolve_dependencies(idx, {"app": "*"})
    {'app': '1.0.0', 'lib': '2.1.0', 'util': '1.4.2'}
    """
''', solution=r'''    def vkey(v):
        return tuple(int(x) for x in v.split("."))
    def ok(v, cons):
        if cons.strip() in ("", "*"):
            return True
        x = vkey(v)
        for part in cons.split(","):
            part = part.strip()
            for op in (">=", "<=", "==", "!=", ">", "<"):
                if part.startswith(op):
                    w = vkey(part[len(op):].strip())
                    good = {">=": x >= w, "<=": x <= w, "==": x == w, "!=": x != w, ">": x > w, "<": x < w}[op]
                    if not good:
                        return False
                    break
        return True
    def solve(assign, cons):
        todo = sorted(p for p in cons if p not in assign)
        if not todo:
            return dict(assign)
        p = todo[0]
        for v in sorted(index.get(p, {}), key=vkey, reverse=True):
            if not all(ok(v, c) for c in cons[p]):
                continue
            deps = index[p][v]
            if any(q in assign and not ok(assign[q], c) for q, c in deps.items()):
                continue
            new_cons = {k: list(vs) for k, vs in cons.items()}
            for q, c in deps.items():
                new_cons.setdefault(q, []).append(c)
            assign[p] = v
            r = solve(assign, new_cons)
            if r is not None:
                return r
            del assign[p]
        return None
    return solve({}, {p: [c] for p, c in requirements.items()})
''', tests=["({'app': {'1.0.0': {'lib': '>=2.0.0', 'util': '<1.5.0'}}, 'lib': {'2.1.0': {'util': '>=1.4.0'}, '2.0.0': {}}, 'util': {'1.5.0': {}, '1.4.2': {}, '1.3.0': {}}}, {'app': '*'})",
            "({}, {})", "({'a': {'1.0.0': {}}}, {'b': ''})", "({'a': {'1.9.0': {}, '1.10.0': {}, '1.2.0': {}}}, {'a': '<2.0.0, !=1.10.0'})",
            "({'a': {'2.0.0': {'c': '>=2.0.0'}, '1.0.0': {'c': '<2.0.0'}}, 'b': {'1.0.0': {'c': '==1.5.0'}}, 'c': {'2.1.0': {}, '1.5.0': {}, '1.0.0': {}}}, {'a': '', 'b': ''})",
            "({'x': {'3.0.0': {'y': '>1.0.0'}, '2.0.0': {'y': '>=0.0.0'}}, 'y': {'1.0.0': {}}}, {'x': '>=2.0.0'})",
            "({'a': {'1.0.0': {'b': '==1.0.0'}}, 'b': {'1.0.0': {'a': '==2.0.0'}}}, {'a': ''})",
            "({'p': {'1.0.0': {'q': '*'}, '0.9.0': {}}, 'q': {'5.0.0': {'r': '>=1.0.0'}, '4.0.0': {'r': '<1.0.0'}}, 'r': {'0.5.0': {'p': '<1.0.0'}, '1.2.0': {'p': '==0.9.0'}}}, {'p': '', 'r': ''})",
            "({'m': {'1.0.0': {'n': '>= 1.0.0 , < 3.0.0'}}, 'n': {'3.0.0': {}, '2.5.1': {}, '1.0.0': {}}}, {'m': '==1.0.0'})", "({'a': {'1.9.0': {}, '1.10.0': {}}}, {'a': ''})"],
mutants=[("for v in sorted(index.get(p, {}), key=vkey, reverse=True):", "for v in sorted(index.get(p, {}), reverse=True):"),
         ("            if any(q in assign and not ok(assign[q], c) for q, c in deps.items()):\n                continue\n", ""),
         ("for v in sorted(index.get(p, {}), key=vkey, reverse=True):", "for v in sorted(index.get(p, {}), key=vkey):")]))

P.append(dict(id="vhard_021", entry="canonical_huffman", prompt=r'''from typing import Dict


def canonical_huffman(freqs: Dict[str, int]) -> Dict[str, str]:
    """Build a canonical Huffman code. Code lengths come from Huffman's algorithm: start with one tree per symbol, created
    in alphabetical order of the symbols, and repeatedly merge the two lightest trees into a new tree (created after all
    existing ones); among trees of equal weight the earlier-created one counts as lighter. A symbol's code length is its
    depth. Then assign canonical codes: sort symbols by (length, symbol); the first gets all zeros, and each next code is
    the previous code plus one, shifted left by the increase in length. A single symbol gets "0"; no symbols give {}.
    >>> canonical_huffman({"a": 5, "b": 9, "c": 12, "d": 13, "e": 16, "f": 45})
    {'f': '0', 'c': '100', 'd': '101', 'e': '110', 'a': '1110', 'b': '1111'}
    """
''', solution=r'''    import heapq
    if not freqs:
        return {}
    if len(freqs) == 1:
        return {next(iter(freqs)): "0"}
    heap = []; cnt = 0
    for sym in sorted(freqs):
        heapq.heappush(heap, (freqs[sym], cnt, [sym])); cnt += 1
    depth = {s: 0 for s in freqs}
    while len(heap) > 1:
        w1, _, a = heapq.heappop(heap); w2, _, b = heapq.heappop(heap)
        for s in a + b:
            depth[s] += 1
        heapq.heappush(heap, (w1 + w2, cnt, a + b)); cnt += 1
    codes = {}; code = 0; prev = 0
    for sym in sorted(freqs, key=lambda s: (depth[s], s)):
        code <<= depth[sym] - prev; prev = depth[sym]
        codes[sym] = format(code, "0%db" % prev); code += 1
    return codes
''', tests=["({'a': 5, 'b': 9, 'c': 12, 'd': 13, 'e': 16, 'f': 45},)", "({},)", "({'z': 3},)", "({'x': 1, 'y': 1},)", "({'a': 1, 'b': 1, 'c': 2, 'd': 2},)", "({'d': 2, 'c': 2, 'b': 1, 'a': 1},)",
            "({'a': 1, 'b': 1, 'c': 1, 'd': 1, 'e': 1},)", "({c: i + 1 for i, c in enumerate('abcdefghijklmnop')},)", "({'s': 1, 't': 2, 'u': 4, 'v': 8, 'w': 16, 'x': 32},)", "({'k': 7, 'm': 7, 'n': 7, 'q': 21},)"],
mutants=[("heapq.heappush(heap, (w1 + w2, cnt, a + b)); cnt += 1", "heapq.heappush(heap, (w1 + w2, -cnt, a + b)); cnt += 1"), ("code <<= depth[sym] - prev; prev = depth[sym]", "code <<= min(depth[sym] - prev, 1); prev = depth[sym]"),
         ("for sym in sorted(freqs, key=lambda s: (depth[s], s)):", "for sym in sorted(freqs, key=lambda s: (depth[s], -freqs[s], s)):")]))

P.append(dict(id="vhard_022", entry="lzw_decode_reset", prompt=r'''from typing import List


def lzw_decode_reset(codes: List[int], max_size: int) -> str:
    """Decode LZW output produced by this encoder (max_size >= 257):
        table = {chr(i): i for i in range(256)}; n = 256; w = ""
        for each character ch: if w + ch is in table, w += ch; otherwise output table[w], add table[w + ch] = n, n += 1,
        and if n == max_size reset the table to the 256 single characters and n to 256; then w = ch.
        At the end output table[w] if w is not empty.
    Return the original string.
    >>> lzw_decode_reset([84, 79, 66, 69, 79, 82, 78, 79, 84, 256, 258, 260, 265, 259, 261, 263], 4096)
    'TOBEORNOTTOBEORTOBEORNOT'
    >>> lzw_decode_reset([97, 256, 257], 4096)
    'aaaaaa'
    """
''', solution=r'''    if not codes:
        return ""
    def fresh():
        return {i: chr(i) for i in range(256)}
    table = fresh(); n = 256
    prev = table[codes[0]]; out = [prev]
    for c in codes[1:]:
        entry = table[c] if c in table else prev + prev[0]
        table[n] = prev + entry[0]; n += 1
        if n == max_size:
            table = fresh(); n = 256
        out.append(entry); prev = entry
    return "".join(out)
''', tests=["([84, 79, 66, 69, 79, 82, 78, 79, 84, 256, 258, 260, 265, 259, 261, 263], 4096)", "([97, 256, 257], 4096)", "([], 300)", "([65], 257)",
            "def _enc(s, m):\n    fresh = lambda: {chr(i): i for i in range(256)}\n    t = fresh(); n = 256; w = ''; out = []\n    for ch in s:\n        if w + ch in t:\n            w += ch\n        else:\n            out.append(t[w]); t[w + ch] = n; n += 1\n            if n == m:\n                t = fresh(); n = 256\n            w = ch\n    if w:\n        out.append(t[w])\n    return out\nargs = (_enc('TOBEORNOTTOBEORTOBEORNOT' * 6, 270), 270)",
            "def _enc(s, m):\n    fresh = lambda: {chr(i): i for i in range(256)}\n    t = fresh(); n = 256; w = ''; out = []\n    for ch in s:\n        if w + ch in t:\n            w += ch\n        else:\n            out.append(t[w]); t[w + ch] = n; n += 1\n            if n == m:\n                t = fresh(); n = 256\n            w = ch\n    if w:\n        out.append(t[w])\n    return out\nargs = (_enc('a' * 300 + 'ab' * 150 + 'abc' * 100, 258), 258)",
            "def _enc(s, m):\n    fresh = lambda: {chr(i): i for i in range(256)}\n    t = fresh(); n = 256; w = ''; out = []\n    for ch in s:\n        if w + ch in t:\n            w += ch\n        else:\n            out.append(t[w]); t[w + ch] = n; n += 1\n            if n == m:\n                t = fresh(); n = 256\n            w = ch\n    if w:\n        out.append(t[w])\n    return out\nimport random\nrandom.seed(5)\nargs = (_enc(''.join(random.choice('xyz ') for _ in range(1500)), 400), 400)"],
mutants=[("        if n == max_size:\n            table = fresh(); n = 256\n", ""), ("table[n] = prev + entry[0]; n += 1", "table[n] = prev + entry; n += 1"),
         ("entry = table[c] if c in table else prev + prev[0]", "entry = table.get(c, prev)")]))

P.append(dict(id="vhard_023", entry="tag_validator", prompt=r'''def tag_validator(code: str) -> bool:
    """Check a tag-structured snippet. Rules:
    1. The whole string must be exactly one closed tag (nothing before or after it).
    2. A closed tag is <NAME>content</NAME> with the same NAME at both ends; NAME is 1 to 9 upper-case letters A-Z.
    3. content may contain properly nested closed tags, CDATA sections and plain characters, but every '<' must begin a
       start tag, an end tag or a CDATA section; an end tag must close the most recently opened tag.
    4. A CDATA section is "<![CDATA[" followed by anything up to and including the first "]]>"; its text is not
       interpreted. CDATA may appear only inside a tag.
    >>> tag_validator("<DIV>This is the first line <![CDATA[<div>]]></DIV>")
    True
    >>> tag_validator("<A></A><B></B>")
    False
    """
''', solution=r'''    stack = []; i = 0; n = len(code)
    while i < n:
        if i > 0 and not stack:
            return False
        if code.startswith("<![CDATA[", i):
            if not stack:
                return False
            j = code.find("]]>", i + 9)
            if j == -1:
                return False
            i = j + 3
        elif code.startswith("</", i):
            j = code.find(">", i + 2)
            if j == -1:
                return False
            name = code[i + 2:j]
            if not stack or stack[-1] != name:
                return False
            stack.pop(); i = j + 1
        elif code[i] == "<":
            j = code.find(">", i + 1)
            if j == -1:
                return False
            name = code[i + 1:j]
            if not (1 <= len(name) <= 9 and all("A" <= ch <= "Z" for ch in name)):
                return False
            stack.append(name); i = j + 1
        else:
            if not stack:
                return False
            i += 1
    return n > 0 and not stack
''', tests=["('<DIV>This is the first line <![CDATA[<div>]]></DIV>',)", "('<A></A><B></B>',)", "('',)", "('<A></A>',)", "('<A>abc</A> ',)", "(' <A>abc</A>',)",
            "('<DIV>  unmatched <  </DIV>',)", "('<DIV> closed tags with invalid tag name  <b>123</b> </DIV>',)", "('<A><B></A></B>',)", "('<ABCDEFGHI></ABCDEFGHI>',)",
            "('<ABCDEFGHIJ></ABCDEFGHIJ>',)", "('<A><![CDATA[</A>]]></A>',)", "('<![CDATA[x]]><A></A>',)", "('<A><![CDATA[unclosed</A>',)", "('<A><B><C>x</C>y<D></D></B></A>',)",
            "('<A>></A>',)", "('<A><></A>',)", "('<A></A></A>',)", "('<AbC></AbC>',)", "('<![CDATA[x]]>',)"],
mutants=[("if not (1 <= len(name) <= 9 and all(\"A\" <= ch <= \"Z\" for ch in name)):", "if not (1 <= len(name) <= 10 and all(\"A\" <= ch <= \"Z\" for ch in name)):"),
         ("        if i > 0 and not stack:\n            return False\n", ""), ("all(\"A\" <= ch <= \"Z\" for ch in name)", "name.isalpha()"),
         ("            if not stack:\n                return False\n            j = code.find(\"]]>\", i + 9)", "            j = code.find(\"]]>\", i + 9)")]))

P.append(dict(id="vhard_024", entry="run_assembly", prompt=r'''from typing import Dict


def run_assembly(program: str) -> Dict[str, int]:
    r"""Run a small assembly program and return {register: value} for every register that was written. Lines are
    stripped; empty lines and lines starting with ';' are ignored; "name:" defines a label at the next instruction.
    Registers are lower-case names that read as 0 before being written; v below is an integer or a register.
        mov r v | add r v | sub r v | mul r v | div r v (truncating toward zero) | inc r | dec r
        jmp label | jnz v label (jump if v != 0) | call label (push the return position) | ret | halt
    The program stops at halt, at ret with an empty call stack, or when execution moves past the last instruction.
    >>> run_assembly("mov n 5\nmov acc 1\nloop:\nmul acc n\ndec n\njnz n loop\nhalt")
    {'n': 0, 'acc': 120}
    """
''', solution=r'''    instrs = []; labels = {}
    for line in program.splitlines():
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        if line.endswith(":"):
            labels[line[:-1]] = len(instrs)
            continue
        instrs.append(line.split())
    regs = {}
    def val(x):
        return int(x) if x.lstrip("-").isdigit() else regs.get(x, 0)
    pc = 0; calls = []
    while 0 <= pc < len(instrs):
        op, *a = instrs[pc]; pc += 1
        if op == "mov":
            regs[a[0]] = val(a[1])
        elif op == "add":
            regs[a[0]] = val(a[0]) + val(a[1])
        elif op == "sub":
            regs[a[0]] = val(a[0]) - val(a[1])
        elif op == "mul":
            regs[a[0]] = val(a[0]) * val(a[1])
        elif op == "div":
            x, y = val(a[0]), val(a[1]); q = abs(x) // abs(y); regs[a[0]] = q if (x >= 0) == (y > 0) else -q
        elif op == "inc":
            regs[a[0]] = val(a[0]) + 1
        elif op == "dec":
            regs[a[0]] = val(a[0]) - 1
        elif op == "jmp":
            pc = labels[a[0]]
        elif op == "jnz":
            if val(a[0]) != 0:
                pc = labels[a[1]]
        elif op == "call":
            calls.append(pc); pc = labels[a[0]]
        elif op == "ret":
            if not calls:
                break
            pc = calls.pop()
        elif op == "halt":
            break
    return regs
''', tests=["('mov n 5\\nmov acc 1\\nloop:\\nmul acc n\\ndec n\\njnz n loop\\nhalt',)", "('',)", "('; only a comment\\n\\n',)", "('mov a -7\\nmov b 2\\ndiv a b\\nmov c 7\\ndiv c -2',)",
            "('  mov x 1  \\n  jmp skip\\n  mov x 99\\nskip:\\n  inc x\\n  inc y',)", "('mov a 3\\ncall double\\ncall double\\nhalt\\ndouble:\\nadd a a\\nret',)",
            "('call f\\nmov after 1\\nret\\nf:\\nmov inf 1\\nret\\nmov never 1',)", "('mov i 10\\nmov s 0\\ntop:\\nadd s i\\nsub i 1\\njnz i top\\nmov t s\\nmul t -1',)",
            "('mov a 0\\njnz a end\\nmov b 5\\nend:',)", "('mov n 6\\nmov r 0\\ncall fib\\nhalt\\nfib:\\nmov a 0\\nmov b 1\\nlp:\\njnz n step\\nmov r a\\nret\\nstep:\\nmov t b\\nadd b a\\nmov a t\\ndec n\\njmp lp',)"],
mutants=[("calls.append(pc); pc = labels[a[0]]", "calls.append(pc - 1); pc = labels[a[0]]"), ("            if not calls:\n                break", "            if not calls:\n                continue"),
         ("labels[line[:-1]] = len(instrs)", "labels[line[:-1]] = max(len(instrs) - 1, 0)"), ("x, y = val(a[0]), val(a[1]); q = abs(x) // abs(y); regs[a[0]] = q if (x >= 0) == (y > 0) else -q", "regs[a[0]] = val(a[0]) // val(a[1])")]))

P.append(dict(id="vhard_025", entry="poker_compare", prompt=r'''def poker_compare(hand1: str, hand2: str) -> int:
    """Compare two five-card poker hands such as "2H 3D 5S 9C KD" (ranks 2-9, T, J, Q, K, A; suits C, D, H, S). Categories
    from low to high: high card, one pair, two pairs, three of a kind, straight, flush, full house, four of a kind,
    straight flush. An ace may also be low in the straight A-2-3-4-5 (then the straight's top card is the 5). Within a
    category hands compare by their ranks in order of importance: groups by size first (e.g. the pair, then kickers),
    larger rank first within the same group size; straights compare by top card. Suits never break ties. Return 1 if
    hand1 wins, -1 if hand2 wins, 0 for a tie.
    >>> poker_compare("5H 5C 6S 7S KD", "2C 3S 8S 8D TD")
    -1
    >>> poker_compare("AH 2D 3C 4S 5H", "2S 3H 4D 5C 6S")
    -1
    """
''', solution=r'''    from collections import Counter
    def key(h):
        cards = h.split()
        ranks = sorted(("23456789TJQKA".index(c[0]) + 2 for c in cards), reverse=True)
        flush = len({c[1] for c in cards}) == 1
        groups = sorted(Counter(ranks).items(), key=lambda kv: (-kv[1], -kv[0]))
        ordered = [r for r, _ in groups]; counts = [c for _, c in groups]
        top = None
        if len(counts) == 5:
            if ranks[0] - ranks[4] == 4:
                top = ranks[0]
            elif ranks == [14, 5, 4, 3, 2]:
                top = 5
        if top and flush:
            return (8, [top])
        if counts == [4, 1]:
            return (7, ordered)
        if counts == [3, 2]:
            return (6, ordered)
        if flush:
            return (5, ranks)
        if top:
            return (4, [top])
        if counts == [3, 1, 1]:
            return (3, ordered)
        if counts == [2, 2, 1]:
            return (2, ordered)
        if counts == [2, 1, 1, 1]:
            return (1, ordered)
        return (0, ranks)
    a, b = key(hand1), key(hand2)
    return (a > b) - (a < b)
''', tests=["('5H 5C 6S 7S KD', '2C 3S 8S 8D TD')", "('AH 2D 3C 4S 5H', '2S 3H 4D 5C 6S')", "('5D 8C 9S JS AC', '2C 5C 7D 8S QH')", "('2D 9C AS AH AC', '3D 6D 7D TD QD')",
            "('4D 6S 9H QH QC', '3D 6D 7H QD QS')", "('2H 2D 4C 4D 4S', '3C 3D 3S 9S 9D')", "('TH JH QH KH AH', '9S 9D 9C 9H 2S')", "('2H 3H 4H 5H 6H', 'AS 2S 3S 4S 5S')",
            "('KH KD 2C 2D 9S', 'KS KC 2H 2S 9D')", "('KH KD 3C 3D 2S', 'KS KC 2H 2S AD')", "('AH KH QH JH 9H', 'AS KS QS JS 8S')", "('7C 7D 7H 2S 3S', '7S 7H 7D 8S 2D')",
            "('2C 3D 4H 5S 7C', '2D 3H 4S 5C 7D')", "('TC JD QH KS AC', '9C TD JH QS KC')", "('3H 3D 9C 9D 5S', '3C 3S 8C 8H AS')", "('KH KD 2C 2D 9S', 'QS QC 3H 3S 9D')", "('2H 4H 6H 8H TH', '5C 6D 7S 8H 9C')"],
mutants=[("elif ranks == [14, 5, 4, 3, 2]:\n                top = 5", "elif ranks == [14, 5, 4, 3, 2]:\n                top = 14"),
         ("groups = sorted(Counter(ranks).items(), key=lambda kv: (-kv[1], -kv[0]))", "groups = sorted(Counter(ranks).items(), key=lambda kv: (-kv[1], kv[0]))"),
         ("        if flush:\n            return (5, ranks)\n        if top:\n            return (4, [top])", "        if top:\n            return (5, [top])\n        if flush:\n            return (4, ranks)")]))
