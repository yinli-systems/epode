# EpodeCode hard 001-025 (2026-12-05). Original problems (classic ideas with their own specification); format: see build_codegen.py.
P = []

P.append(dict(id="hard_001", entry="cheapest_route_limited_stops", prompt='''from typing import List, Tuple


def cheapest_route_limited_stops(n: int, flights: List[Tuple[int, int, int]], src: int, dst: int, k: int) -> int:
    """Cities are 0..n-1 and flights are directed (from, to, price). Return the cheapest total price from src to dst using
    at most k intermediate cities (k + 1 flights), or -1 if no such route exists. src == dst costs 0.
    >>> cheapest_route_limited_stops(4, [(0, 1, 100), (1, 2, 100), (2, 0, 100), (1, 3, 600), (2, 3, 200)], 0, 3, 1)
    700
    >>> cheapest_route_limited_stops(4, [(0, 1, 100), (1, 2, 100), (2, 0, 100), (1, 3, 600), (2, 3, 200)], 0, 3, 2)
    400
    """
''', solution='''    INF = float("inf"); dist = [INF] * n; dist[src] = 0
    for _ in range(k + 1):
        nd = dist[:]
        for u, v, w in flights:
            if dist[u] + w < nd[v]:
                nd[v] = dist[u] + w
        dist = nd
    return -1 if dist[dst] == INF else dist[dst]
''', tests=["(4, [(0, 1, 100), (1, 2, 100), (2, 0, 100), (1, 3, 600), (2, 3, 200)], 0, 3, 1)", "(4, [(0, 1, 100), (1, 2, 100), (2, 0, 100), (1, 3, 600), (2, 3, 200)], 0, 3, 2)",
            "(3, [(0, 1, 5)], 0, 2, 3)", "(3, [(0, 1, 5), (1, 2, 5), (0, 2, 20)], 0, 2, 0)", "(3, [(0, 1, 5), (1, 2, 5), (0, 2, 20)], 0, 2, 1)", "(2, [], 1, 1, 0)",
            "(5, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (0, 4, 10), (0, 2, 5)], 0, 4, 2)", "(4, [(0, 1, 1), (0, 1, 3), (1, 3, 2), (0, 2, 1), (2, 3, 1)], 0, 3, 1)"],
mutants=[("nd = dist[:]", "nd = dist"), ("for _ in range(k + 1):", "for _ in range(k):")]))

P.append(dict(id="hard_002", entry="max_weight_schedule", prompt='''from typing import List, Tuple


def max_weight_schedule(jobs: List[Tuple[int, int, int]]) -> int:
    """jobs are (start, end, weight) with start < end. Choose jobs that do not overlap (a job may start exactly when another
    ends) to maximise the total weight; return that maximum.
    >>> max_weight_schedule([(1, 3, 5), (2, 5, 6), (4, 6, 5), (6, 7, 4), (5, 8, 11), (7, 9, 2)])
    17
    """
''', solution='''    from bisect import bisect_right
    jobs = sorted(jobs, key=lambda j: j[1]); ends = [j[1] for j in jobs]; best = [0] * (len(jobs) + 1)
    for i, (s, e, w) in enumerate(jobs):
        p = bisect_right(ends, s, 0, i)
        best[i + 1] = max(best[i], best[p] + w)
    return best[-1]
''', tests=["([(1, 3, 5), (2, 5, 6), (4, 6, 5), (6, 7, 4), (5, 8, 11), (7, 9, 2)],)", "([],)", "([(0, 10, 7)],)", "([(0, 5, 3), (5, 10, 3), (0, 10, 5)],)",
            "([(0, 5, 3), (4, 10, 3), (0, 10, 5)],)", "([(3, 9, 1), (1, 2, 1), (2, 3, 1), (9, 12, 1), (1, 12, 3)],)", "([(i, i + 3, (i * 7) % 5 + 1) for i in range(30)],)"],
mutants=[("p = bisect_right(ends, s, 0, i)", "p = bisect_right(ends, s - 1, 0, i)"), ("best[i + 1] = max(best[i], best[p] + w)", "best[i + 1] = best[p] + w"),
         ("jobs = sorted(jobs, key=lambda j: j[1])", "jobs = sorted(jobs, key=lambda j: j[0])")]))

P.append(dict(id="hard_003", entry="eval_arith", prompt='''def eval_arith(expr: str) -> int:
    """Evaluate an integer expression with + - * /, parentheses, unary + and -, and spaces. * and / bind tighter than + and -,
    operators of equal precedence group left to right, and / truncates toward zero (7 / -2 is -3). No division by zero
    occurs.
    >>> eval_arith("2 + 3 * (4 - 6) / 4")
    1
    >>> eval_arith("-(7)/2")
    -3
    """
''', solution='''    s = expr.replace(" ", ""); pos = 0
    def peek():
        return s[pos] if pos < len(s) else ""
    def expression():
        nonlocal pos
        v = term()
        while peek() in ("+", "-"):
            op = s[pos]; pos += 1; r = term()
            v = v + r if op == "+" else v - r
        return v
    def term():
        nonlocal pos
        v = factor()
        while peek() in ("*", "/"):
            op = s[pos]; pos += 1; r = factor()
            if op == "*":
                v *= r
            else:
                q = abs(v) // abs(r); v = q if (v >= 0) == (r > 0) else -q
        return v
    def factor():
        nonlocal pos
        c = peek()
        if c in ("+", "-"):
            pos += 1; v = factor()
            return v if c == "+" else -v
        if c == "(":
            pos += 1; v = expression(); pos += 1
            return v
        st = pos
        while peek().isdigit():
            pos += 1
        return int(s[st:pos])
    return expression()
''', tests=["('2 + 3 * (4 - 6) / 4',)", "('-(7)/2',)", "('1+2*3',)", "('(1+2)*3',)", "('10 - 3 - 2',)", "('100 / 7 / 2',)", "('-3*-3',)", "('7/-2',)", "('((((5))))',)",
            "('2*(3+(4-1)*2)-8/3',)", "('0 - 12 / 5 * 5',)", "('+4 - -4',)", "(' 42 ',)", "('-(-(-1))',)"],
mutants=[("q = abs(v) // abs(r); v = q if (v >= 0) == (r > 0) else -q", "v //= r"), ("v = v + r if op == \"+\" else v - r", "v = v + r if op == \"+\" else r - v"),
         ("        v = factor()\n        while peek() in (\"*\", \"/\"):", "        v = factor()\n        while peek() in (\"*\",):")]))

P.append(dict(id="hard_004", entry="alien_order", prompt='''from typing import List


def alien_order(words: List[str]) -> str:
    """words are sorted in an unknown alphabet over lower-case letters. Return an ordering of every letter that appears
    which is consistent with the list; when several letters could come next, take the one that is smallest in the usual
    a-z order. Return "" if no ordering is consistent (a cycle, or a word placed before its own proper prefix).
    >>> alien_order(["wrt", "wrf", "er", "ett", "rftt"])
    'wertf'
    >>> alien_order(["abc", "ab"])
    ''
    """
''', solution='''    import heapq
    letters = sorted({c for w in words for c in w}); nxt = {c: set() for c in letters}; indeg = {c: 0 for c in letters}
    for a, b in zip(words, words[1:]):
        for x, y in zip(a, b):
            if x != y:
                if y not in nxt[x]:
                    nxt[x].add(y); indeg[y] += 1
                break
        else:
            if len(a) > len(b):
                return ""
    heap = [c for c in letters if indeg[c] == 0]; heapq.heapify(heap); order = []
    while heap:
        c = heapq.heappop(heap); order.append(c)
        for d in sorted(nxt[c]):
            indeg[d] -= 1
            if indeg[d] == 0:
                heapq.heappush(heap, d)
    return "".join(order) if len(order) == len(letters) else ""
''', tests=["(['wrt', 'wrf', 'er', 'ett', 'rftt'],)", "(['abc', 'ab'],)", "(['z'],)", "(['z', 'x', 'z'],)", "([],)", "(['ca', 'cb', 'da', 'db'],)", "(['abc', 'abd', 'abe'],)",
            "(['b', 'a'],)", "(['ba', 'bc', 'ac', 'cab'],)", "(['zy', 'zx'],)", "(['ab', 'ab'],)"],
mutants=[("if len(a) > len(b):\n                return \"\"", "if False:\n                return \"\""), ("if y not in nxt[x]:", "if True:"),
         ("heap = [c for c in letters if indeg[c] == 0]; heapq.heapify(heap); order = []\n    while heap:\n        c = heapq.heappop(heap)",
          "heap = [c for c in letters if indeg[c] == 0]; order = []\n    while heap:\n        c = heap.pop()")]))

P.append(dict(id="hard_005", entry="lfu_trace", prompt='''from typing import List, Tuple


def lfu_trace(capacity: int, ops: List[tuple]) -> List[int]:
    """Simulate a cache holding at most `capacity` keys. ops are ("put", key, value) or ("get", key). A get returns the
    value (or -1 if absent) and counts as a use of the key; a put stores the value and also counts as a use. When a new key
    is put while the cache is full, first evict the key with the fewest uses, breaking ties by the least recent use. An
    evicted key loses its use count. With capacity 0 nothing is stored. Return the results of the gets in order.
    >>> lfu_trace(2, [("put", 1, 1), ("put", 2, 2), ("get", 1), ("put", 3, 3), ("get", 2), ("get", 3), ("put", 4, 4), ("get", 1), ("get", 3), ("get", 4)])
    [1, -1, 3, -1, 3, 4]
    """
''', solution='''    store = {}; uses = {}; last = {}; t = 0; out = []
    for op in ops:
        t += 1
        if op[0] == "get":
            k = op[1]
            if k in store:
                uses[k] += 1; last[k] = t; out.append(store[k])
            else:
                out.append(-1)
        else:
            _, k, v = op
            if capacity == 0:
                continue
            if k not in store and len(store) >= capacity:
                victim = min(store, key=lambda x: (uses[x], last[x]))
                del store[victim], uses[victim], last[victim]
            store[k] = v; uses[k] = uses.get(k, 0) + 1; last[k] = t
    return out
''', tests=["(2, [('put', 1, 1), ('put', 2, 2), ('get', 1), ('put', 3, 3), ('get', 2), ('get', 3), ('put', 4, 4), ('get', 1), ('get', 3), ('get', 4)])",
            "(0, [('put', 1, 1), ('get', 1)])", "(1, [('put', 1, 1), ('put', 2, 2), ('get', 1), ('get', 2)])", "(2, [('put', 1, 1), ('put', 1, 5), ('put', 2, 2), ('put', 3, 3), ('get', 1), ('get', 2), ('get', 3)])",
            "(2, [('put', 'a', 1), ('get', 'a'), ('get', 'a'), ('put', 'b', 2), ('put', 'c', 3), ('get', 'b'), ('get', 'c'), ('put', 'd', 4), ('get', 'a'), ('get', 'c'), ('get', 'd')])",
            "(3, [('put', 1, 10), ('put', 2, 20), ('put', 3, 30), ('get', 1), ('get', 2), ('get', 3), ('put', 4, 40), ('get', 1), ('get', 4), ('put', 5, 50), ('get', 2), ('get', 3), ('get', 4), ('get', 5)])",
            "(2, [('get', 9), ('put', 1, 1), ('put', 2, 2), ('put', 3, 3), ('put', 1, 7), ('get', 1), ('get', 2), ('get', 3)])", "(2, [('put', 1, 1), ('put', 2, 2), ('get', 1), ('put', 1, 9), ('get', 2), ('get', 1)])"],
mutants=[("victim = min(store, key=lambda x: (uses[x], last[x]))", "victim = min(store, key=lambda x: (last[x], uses[x]))"),
         ("uses[k] = uses.get(k, 0) + 1", "uses[k] = 1"), ("if k not in store and len(store) >= capacity:", "if len(store) >= capacity:")]))

P.append(dict(id="hard_006", entry="shortest_common_supersequence", prompt='''def shortest_common_supersequence(a: str, b: str) -> str:
    """Return the shortest string that has both a and b as subsequences; if several shortest strings exist, return the
    lexicographically smallest of them.
    >>> shortest_common_supersequence("abac", "cab")
    'cabac'
    >>> shortest_common_supersequence("ba", "ab")
    'aba'
    """
''', solution='''    n, m = len(a), len(b)
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n, -1, -1):
        for j in range(m, -1, -1):
            if i == n or j == m:
                L[i][j] = (n - i) + (m - j)
            elif a[i] == b[j]:
                L[i][j] = 1 + L[i + 1][j + 1]
            else:
                L[i][j] = 1 + min(L[i + 1][j], L[i][j + 1])
    states = {(0, 0)}; out = []
    while L[next(iter(states))[0]][next(iter(states))[1]] > 0:
        moves = {}
        for i, j in states:
            for c in {a[i] if i < n else None, b[j] if j < m else None} - {None}:
                ni = i + (i < n and a[i] == c); nj = j + (j < m and b[j] == c)
                if L[ni][nj] == L[i][j] - 1:
                    moves.setdefault(c, set()).add((ni, nj))
        c = min(moves); out.append(c); states = moves[c]
    return "".join(out)
''', tests=["('abac', 'cab')", "('ba', 'ab')", "('', '')", "('', 'xyz')", "('abc', '')", "('abc', 'abc')", "('geek', 'eke')", "('aggtab', 'gxtxayb')", "('cba', 'abc')",
            "('zzza', 'azzz')", "('bcab', 'cbab')"],
mutants=[("c = min(moves); out.append(c); states = moves[c]", "c = max(moves); out.append(c); states = moves[c]"), ("if L[ni][nj] == L[i][j] - 1:", "if L[ni][nj] <= L[i][j] - 1 or True:"),
         ("ni = i + (i < n and a[i] == c); nj = j + (j < m and b[j] == c)", "ni = i + (i < n and a[i] == c); nj = j + (j < m and b[j] == c and ni == i)")]))

P.append(dict(id="hard_007", entry="longest_increasing_path", prompt='''from typing import List


def longest_increasing_path(grid: List[List[int]]) -> int:
    """Number of cells on the longest path through the grid that moves up, down, left or right and visits strictly
    increasing values. An empty grid gives 0.
    >>> longest_increasing_path([[9, 9, 4], [6, 6, 8], [2, 1, 1]])
    4
    """
''', solution='''    from functools import lru_cache
    if not grid or not grid[0]:
        return 0
    R, C = len(grid), len(grid[0])
    @lru_cache(maxsize=None)
    def go(r, c):
        best = 1
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] > grid[r][c]:
                best = max(best, 1 + go(nr, nc))
        return best
    return max(go(r, c) for r in range(R) for c in range(C))
''', tests=["([[9, 9, 4], [6, 6, 8], [2, 1, 1]],)", "([],)", "([[]],)", "([[7]],)", "([[3, 4, 5], [3, 2, 6], [2, 2, 1]],)", "([[1, 2, 3, 4]],)", "([[5], [4], [3], [9]],)",
            "([[1, 2], [4, 3]],)", "([[(r * 7 + c * 3) % 10 for c in range(12)] for r in range(12)],)", "([[1, 1], [1, 1]],)", "([[9, 1, 0], [0, 2, 0], [0, 3, 4]],)"],
mutants=[("for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):", "for dr, dc in ((1, 0), (0, 1)):"), ("best = max(best, 1 + go(nr, nc))", "best = 1 + go(nr, nc)")]))

P.append(dict(id="hard_008", entry="regex_full_match", prompt='''def regex_full_match(text: str, pattern: str) -> bool:
    """Whole-string match where '.' matches any single character and 'x*' matches zero or more copies of the preceding
    element x (a letter or '.'). The pattern never starts with '*' and never has two '*' in a row.
    >>> regex_full_match("aab", "c*a*b")
    True
    >>> regex_full_match("ab", ".*c")
    False
    """
''', solution='''    m, n = len(text), len(pattern)
    dp = [[False] * (n + 1) for _ in range(m + 1)]
    dp[m][n] = True
    for i in range(m, -1, -1):
        for j in range(n - 1, -1, -1):
            first = i < m and pattern[j] in (text[i], ".")
            if j + 1 < n and pattern[j + 1] == "*":
                dp[i][j] = dp[i][j + 2] or (first and dp[i + 1][j])
            else:
                dp[i][j] = first and dp[i + 1][j + 1]
    return dp[0][0]
''', tests=["('aab', 'c*a*b')", "('ab', '.*c')", "('', '')", "('', 'a*b*')", "('', '.')", "('aa', 'a')", "('aa', 'a*')", "('ab', '.*')", "('mississippi', 'mis*is*p*.')",
            "('mississippi', 'mis*is*ip*.')", "('aaa', 'ab*a*c*a')", "('abcd', 'd*')", "('a', '.*..a*')", "('bbbba', '.*a*a')"],
mutants=[("dp[i][j] = dp[i][j + 2] or (first and dp[i + 1][j])", "dp[i][j] = dp[i][j + 2] or (first and dp[i + 1][j + 2])"),
         ("first = i < m and pattern[j] in (text[i], \".\")", "first = i < m and pattern[j] == text[i]"), ("dp[i][j] = dp[i][j + 2] or (first and dp[i + 1][j])", "dp[i][j] = first and dp[i + 1][j]")]))

P.append(dict(id="hard_009", entry="queens_with_blocks", prompt='''from typing import List, Tuple


def queens_with_blocks(n: int, blocked: List[Tuple[int, int]]) -> int:
    """Count the ways to place n queens on an n x n board, one per row, no two attacking each other (same column or
    diagonal), with no queen on a blocked (row, col) cell. Blocked cells do not stop attacks. n = 0 has one way.
    >>> queens_with_blocks(4, [])
    2
    >>> queens_with_blocks(4, [(0, 1)])
    1
    """
''', solution='''    bad = set(blocked); cols = set(); d1 = set(); d2 = set()
    def place(r):
        if r == n:
            return 1
        total = 0
        for c in range(n):
            if (r, c) in bad or c in cols or r - c in d1 or r + c in d2:
                continue
            cols.add(c); d1.add(r - c); d2.add(r + c)
            total += place(r + 1)
            cols.discard(c); d1.discard(r - c); d2.discard(r + c)
        return total
    return place(0)
''', tests=["(4, [])", "(4, [(0, 1)])", "(0, [])", "(1, [])", "(1, [(0, 0)])", "(2, [])", "(6, [])", "(8, [])", "(8, [(0, 0), (1, 4), (3, 3)])", "(6, [(r, r) for r in range(6)])",
            "(7, [(3, c) for c in range(0, 7, 2)])"],
mutants=[("if (r, c) in bad or c in cols or r - c in d1 or r + c in d2:", "if (r, c) in bad or c in cols or r - c in d1:"),
         ("if (r, c) in bad or c in cols or r - c in d1 or r + c in d2:", "if c in cols or r - c in d1 or r + c in d2:")]))

P.append(dict(id="hard_010", entry="solve_sudoku", prompt='''from typing import List


def solve_sudoku(rows: List[str]) -> List[str]:
    """rows are 9 strings of 9 characters, digits 1-9 or '.' for an empty cell, describing a sudoku with exactly one
    solution. Return the solved grid in the same format (every row, column and 3x3 box holds 1-9 once).
    >>> solve_sudoku(["53..7....", "6..195...", ".98....6.", "8...6...3", "4..8.3..1", "7...2...6", ".6....28.", "...419..5", "....8..79"])[0]
    '534678912'
    """
''', solution='''    g = [list(r) for r in rows]
    empties = [(r, c) for r in range(9) for c in range(9) if g[r][c] == "."]
    def options(r, c):
        used = set(g[r]) | {g[i][c] for i in range(9)} | {g[i][j] for i in range(r // 3 * 3, r // 3 * 3 + 3) for j in range(c // 3 * 3, c // 3 * 3 + 3)}
        return [d for d in "123456789" if d not in used]
    def solve():
        best = None
        for r, c in empties:
            if g[r][c] == ".":
                opts = options(r, c)
                if best is None or len(opts) < len(best[2]):
                    best = (r, c, opts)
                    if not opts:
                        return False
        if best is None:
            return True
        r, c, opts = best
        for d in opts:
            g[r][c] = d
            if solve():
                return True
        g[r][c] = "."
        return False
    solve()
    return ["".join(r) for r in g]
''', tests=["(['53..7....', '6..195...', '.98....6.', '8...6...3', '4..8.3..1', '7...2...6', '.6....28.', '...419..5', '....8..79'],)",
            "(['534678912', '672195348', '198342567', '859761423', '426853791', '713924856', '961537284', '287419635', '34528617.'],)",
            "(['..9748...', '7........', '.2.1.9...', '..7...24.', '.64.1.59.', '.98...3..', '...8.3.2.', '........6', '...2759..'],)",
            "(['.2.6.8...', '58...97..', '....4....', '37....5..', '6.......4', '..8....13', '....2....', '..98...36', '...3.6.9.'],)"],
time_mult=4,
mutants=[("used = set(g[r]) | {g[i][c] for i in range(9)} | {g[i][j] for i in range(r // 3 * 3, r // 3 * 3 + 3) for j in range(c // 3 * 3, c // 3 * 3 + 3)}",
          "used = set(g[r]) | {g[i][c] for i in range(9)}"),
         ("        g[r][c] = \".\"\n        return False", "        return False")]))

P.append(dict(id="hard_011", entry="mst_weight", prompt='''from typing import List, Tuple


def mst_weight(n: int, edges: List[Tuple[int, int, int]]) -> int:
    """Nodes are 0..n-1 and edges are undirected (u, v, weight); weights may be negative and parallel edges may exist.
    Return the total weight of a minimum spanning tree, or -1 if the graph is not connected. n <= 1 gives 0.
    >>> mst_weight(4, [(0, 1, 1), (1, 2, 2), (0, 2, 2), (2, 3, 5), (1, 3, 4)])
    7
    """
''', solution='''    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    total = 0; used = 0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv; total += w; used += 1
    return total if used == max(n - 1, 0) else -1
''', tests=["(4, [(0, 1, 1), (1, 2, 2), (0, 2, 2), (2, 3, 5), (1, 3, 4)])", "(0, [])", "(1, [])", "(2, [])", "(3, [(0, 1, 5), (0, 1, 2), (1, 2, -3)])", "(4, [(0, 1, 1), (2, 3, 1)])",
            "(5, [(i, j, (i * 3 + j * 5) % 7 - 2) for i in range(5) for j in range(i + 1, 5)])", "(3, [(0, 0, -9), (0, 1, 4), (1, 2, 4), (0, 2, 3)])"],
mutants=[("for u, v, w in sorted(edges, key=lambda e: e[2]):", "for u, v, w in edges:"), ("if ru != rv:", "if u != v:"),
         ("return total if used == max(n - 1, 0) else -1", "return total")]))

P.append(dict(id="hard_012", entry="shortest_with_negative", prompt='''from typing import List, Optional, Tuple


def shortest_with_negative(n: int, edges: List[Tuple[int, int, int]], src: int) -> Optional[list]:
    """Directed weighted edges (u, v, w) on nodes 0..n-1, weights may be negative. Return the list of shortest distances
    from src (None for unreachable nodes). If a negative-weight cycle can be reached from src, return None instead.
    >>> shortest_with_negative(4, [(0, 1, 4), (0, 2, 1), (2, 1, -2), (1, 3, 1)], 0)
    [0, -1, 1, 0]
    >>> shortest_with_negative(3, [(0, 1, 1), (1, 2, -1), (2, 1, -1)], 0) is None
    True
    """
''', solution='''    INF = float("inf"); d = [INF] * n; d[src] = 0
    for _ in range(n - 1):
        changed = False
        for u, v, w in edges:
            if d[u] + w < d[v]:
                d[v] = d[u] + w; changed = True
        if not changed:
            break
    for u, v, w in edges:
        if d[u] + w < d[v]:
            return None
    return [None if x == INF else x for x in d]
''', tests=["(4, [(0, 1, 4), (0, 2, 1), (2, 1, -2), (1, 3, 1)], 0)", "(3, [(0, 1, 1), (1, 2, -1), (2, 1, -1)], 0)", "(1, [], 0)", "(3, [(1, 2, -5), (2, 1, -5)], 0)",
            "(3, [(0, 1, 2)], 0)", "(5, [(3, 4, 1), (2, 3, 1), (1, 2, 1), (0, 1, 1)], 0)", "(4, [(0, 1, 5), (1, 2, -10), (2, 3, 3), (0, 3, 1), (3, 1, 2)], 0)",
            "(4, [(1, 0, -3), (2, 1, 2), (0, 3, 7)], 2)"],
mutants=[("    for u, v, w in edges:\n        if d[u] + w < d[v]:\n            return None", "    pass"), ("for _ in range(n - 1):", "for _ in range(1):"),
         ("return [None if x == INF else x for x in d]", "return [None if x == INF else x for x in d[:1]] + d[1:]")]))

P.append(dict(id="hard_013", entry="huffman_cost", prompt='''from typing import List


def huffman_cost(freqs: List[int]) -> int:
    """Total number of bits needed to encode a message whose symbols occur with the given positive frequencies using an
    optimal prefix code. A single symbol still needs one bit per occurrence; no symbols cost 0.
    >>> huffman_cost([5, 9, 12, 13, 16, 45])
    224
    """
''', solution='''    import heapq
    if not freqs:
        return 0
    if len(freqs) == 1:
        return freqs[0]
    h = list(freqs); heapq.heapify(h); total = 0
    while len(h) > 1:
        a = heapq.heappop(h); b = heapq.heappop(h)
        total += a + b; heapq.heappush(h, a + b)
    return total
''', tests=["([5, 9, 12, 13, 16, 45],)", "([],)", "([7],)", "([1, 1],)", "([1, 1, 1, 1],)", "([1, 2, 4, 8, 16],)", "([10, 10, 10],)", "([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5],)"],
mutants=[("if len(freqs) == 1:\n        return freqs[0]", "if len(freqs) == 1:\n        return 0"), ("a = heapq.heappop(h); b = heapq.heappop(h)", "a = h.pop(); b = heapq.heappop(h)")]))

P.append(dict(id="hard_014", entry="fraction_expression", prompt='''def fraction_expression(expr: str) -> str:
    """expr is a sum of fractions such as "-1/2+1/3-5/6": each term is an optional sign, a non-negative numerator, '/' and
    a positive denominator. Return the exact result in lowest terms as "p/q" with q > 0 (zero is "0/1").
    >>> fraction_expression("-1/2+1/3-5/6")
    '-1/1'
    >>> fraction_expression("1/3+1/6")
    '1/2'
    """
''', solution='''    from math import gcd
    import re
    num, den = 0, 1
    for sign, a, b in re.findall(r"([+-]?)(\\d+)/(\\d+)", expr):
        a, b = int(a), int(b)
        if sign == "-":
            a = -a
        num, den = num * b + a * den, den * b
        g = gcd(num, den); num, den = num // g, den // g
    return f"{num}/{den}"
''', tests=["('-1/2+1/3-5/6',)", "('1/3+1/6',)", "('1/3-1/3',)", "('0/5',)", "('7/1',)", "('-3/9',)", "('1/2+1/2+1/2',)", "('10/4-1/6+2/12',)", "('+1/1000000-1/999999',)"],
mutants=[("if sign == \"-\":\n            a = -a", "pass"), ("g = gcd(num, den); num, den = num // g, den // g", "pass"),
         ("num, den = num * b + a * den, den * b", "num, den = num + a, den * b")]))

P.append(dict(id="hard_015", entry="range_tracker", prompt='''from typing import List, Tuple


def range_tracker(ops: List[Tuple[str, int, int]]) -> List[bool]:
    """Track a set of real numbers through operations on half-open ranges [left, right): ("add", l, r) adds the range,
    ("remove", l, r) removes it, ("query", l, r) asks whether every number in [l, r) is currently tracked. Return the
    query answers in order.
    >>> range_tracker([("add", 10, 20), ("remove", 14, 16), ("query", 10, 14), ("query", 13, 15), ("query", 16, 17)])
    [True, False, True]
    """
''', solution='''    iv = []
    def add(l, r):
        nonlocal iv
        out = []
        for a, b in iv:
            if b < l or a > r:
                out.append((a, b))
            else:
                l, r = min(l, a), max(r, b)
        out.append((l, r)); iv = sorted(out)
    def remove(l, r):
        nonlocal iv
        out = []
        for a, b in iv:
            if b <= l or a >= r:
                out.append((a, b))
            else:
                if a < l:
                    out.append((a, l))
                if b > r:
                    out.append((r, b))
        iv = sorted(out)
    res = []
    for op, l, r in ops:
        if op == "add":
            add(l, r)
        elif op == "remove":
            remove(l, r)
        else:
            res.append(any(a <= l and r <= b for a, b in iv))
    return res
''', tests=["([('add', 10, 20), ('remove', 14, 16), ('query', 10, 14), ('query', 13, 15), ('query', 16, 17)],)", "([('query', 1, 2)],)",
            "([('add', 1, 3), ('add', 3, 5), ('query', 1, 5)],)", "([('add', 1, 3), ('add', 4, 5), ('query', 1, 5), ('add', 2, 4), ('query', 1, 5)],)",
            "([('add', 0, 100), ('remove', 0, 100), ('query', 50, 51)],)", "([('add', 5, 10), ('remove', 1, 6), ('query', 6, 10), ('query', 5, 6)],)",
            "([('add', 1, 10), ('remove', 3, 4), ('remove', 6, 7), ('query', 1, 3), ('query', 4, 6), ('query', 7, 10), ('query', 2, 5), ('add', 3, 7), ('query', 1, 10)],)"],
mutants=[("if b < l or a > r:", "if b <= l or a >= r:"), ("                if b > r:\n                    out.append((r, b))", "                pass"),
         ("res.append(any(a <= l and r <= b for a, b in iv))", "res.append(any(a <= l < b for a, b in iv))")]))

P.append(dict(id="hard_016", entry="max_profit_k", prompt='''from typing import List


def max_profit_k(prices: List[int], k: int) -> int:
    """prices[i] is a stock price on day i. With at most k transactions (each a buy followed by a later sell, holding at
    most one share at a time; selling and buying again on the same day is allowed), return the largest total profit.
    >>> max_profit_k([3, 2, 6, 5, 0, 3], 2)
    7
    """
''', solution='''    if not prices or k == 0:
        return 0
    hold = [-prices[0]] * (k + 1); free = [0] * (k + 1)
    for p in prices[1:]:
        for t in range(k, 0, -1):
            free[t] = max(free[t], hold[t] + p)
            hold[t] = max(hold[t], free[t - 1] - p)
    return max(free)
''', tests=["([3, 2, 6, 5, 0, 3], 2)", "([], 3)", "([5], 1)", "([1, 2, 3, 4, 5], 0)", "([1, 2, 3, 4, 5], 1)", "([7, 6, 4, 3, 1], 2)", "([3, 3, 5, 0, 0, 3, 1, 4], 2)",
            "([3, 3, 5, 0, 0, 3, 1, 4], 1)", "([1, 5, 2, 8, 3, 9, 4, 10], 3)", "([1, 5, 2, 8, 3, 9, 4, 10], 10)", "([2, 1, 4, 5, 2, 9, 7], 2)"],
mutants=[("hold[t] = max(hold[t], free[t - 1] - p)", "hold[t] = max(hold[t], free[t] - p)"), ("for t in range(k, 0, -1):", "for t in range(1, 2):")]))

P.append(dict(id="hard_017", entry="matrix_chain_cost", prompt='''from typing import List


def matrix_chain_cost(dims: List[int]) -> int:
    """Matrix i has shape dims[i] x dims[i + 1]. Return the fewest scalar multiplications needed to multiply the whole
    chain in order (choosing the best parenthesisation). Fewer than two matrices cost 0.
    >>> matrix_chain_cost([10, 30, 5, 60])
    4500
    """
''', solution='''    n = len(dims) - 1
    if n < 2:
        return 0
    cost = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            cost[i][j] = min(cost[i][k] + cost[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1] for k in range(i, j))
    return cost[0][n - 1]
''', tests=["([10, 30, 5, 60],)", "([],)", "([5],)", "([5, 7],)", "([2, 3, 4],)", "([40, 20, 30, 10, 30],)", "([1, 2, 3, 4, 3],)", "([30, 35, 15, 5, 10, 20, 25],)"],
mutants=[("dims[i] * dims[k + 1] * dims[j + 1]", "dims[i] * dims[k] * dims[j + 1]"), ("for k in range(i, j))", "for k in range(i, i + 1))")]))

P.append(dict(id="hard_018", entry="justify_text", prompt='''from typing import List


def justify_text(words: List[str], width: int) -> List[str]:
    """Lay the words out in lines of exactly `width` characters (every word is at most width long). Fill each line
    greedily with as many words as fit with single spaces. Every line except the last is fully justified: extra spaces
    are spread between words as evenly as possible, with the left gaps getting one more when they do not divide evenly;
    a line with a single word is padded on the right. The last line is left-justified with single spaces and padded on
    the right.
    >>> justify_text(["This", "is", "an", "example", "of", "text", "justification."], 16)
    ['This    is    an', 'example  of text', 'justification.  ']
    """
''', solution='''    lines = []; cur = []; length = 0
    for w in words:
        if cur and length + len(cur) + len(w) > width:
            lines.append(cur); cur = []; length = 0
        cur.append(w); length += len(w)
    if cur:
        lines.append(cur)
    out = []
    for idx, line in enumerate(lines):
        if idx == len(lines) - 1 or len(line) == 1:
            s = " ".join(line); out.append(s + " " * (width - len(s)))
        else:
            gaps = len(line) - 1; spaces = width - sum(len(w) for w in line)
            q, r = divmod(spaces, gaps)
            s = ""
            for i, w in enumerate(line[:-1]):
                s += w + " " * (q + (1 if i < r else 0))
            out.append(s + line[-1])
    return out
''', tests=["(['This', 'is', 'an', 'example', 'of', 'text', 'justification.'], 16)", "(['What', 'must', 'be', 'acknowledgment', 'shall', 'be'], 16)", "([], 5)", "(['a'], 1)",
            "(['a', 'b', 'c', 'd', 'e'], 3)", "(['Science', 'is', 'what', 'we', 'understand', 'well', 'enough', 'to', 'explain', 'to', 'a', 'computer.', 'Art', 'is', 'everything', 'else', 'we', 'do'], 20)",
            "(['ab', 'cd', 'ef', 'gh'], 9)"],
mutants=[("s += w + \" \" * (q + (1 if i < r else 0))", "s += w + \" \" * (q + (1 if i >= gaps - r else 0))"), ("if cur and length + len(cur) + len(w) > width:", "if cur and length + len(cur) + len(w) >= width:"),
         ("if idx == len(lines) - 1 or len(line) == 1:", "if len(line) == 1:")]))

P.append(dict(id="hard_019", entry="eval_bool", prompt='''def eval_bool(expr: str) -> bool:
    """Evaluate a boolean expression over the constants T and F with '!' (not), '&' (and), '|' (or) and parentheses;
    spaces are ignored. '!' binds tightest, then '&', then '|'.
    >>> eval_bool("T | F & F")
    True
    >>> eval_bool("!(T | F) | !F & F")
    False
    """
''', solution='''    s = expr.replace(" ", ""); pos = 0
    def peek():
        return s[pos] if pos < len(s) else ""
    def disj():
        nonlocal pos
        v = conj()
        while peek() == "|":
            pos += 1; r = conj(); v = v or r
        return v
    def conj():
        nonlocal pos
        v = unary()
        while peek() == "&":
            pos += 1; r = unary(); v = v and r
        return v
    def unary():
        nonlocal pos
        c = peek(); pos += 1
        if c == "!":
            return not unary()
        if c == "(":
            v = disj(); pos += 1
            return v
        return c == "T"
    return disj()
''', tests=["('T | F & F',)", "('!(T | F) | !F & F',)", "('T',)", "('F',)", "('!!T',)", "('F | F | T',)", "('T & T & F',)", "('(T | F) & F',)", "('!T | !F',)", "('!(T & !(F | T))',)",
            "('F & F | T & T',)", "('F & (F | T) & T',)", "('((((F))))',)"],
mutants=[("pos += 1; r = conj(); v = v or r", "pos += 1; r = conj(); v = v and r"), ("    def conj():\n        nonlocal pos\n        v = unary()\n        while peek() == \"&\":\n            pos += 1; r = unary(); v = v and r",
          "    def conj():\n        nonlocal pos\n        v = unary()\n        while peek() == \"&\":\n            pos += 1; r = disj(); v = v and r"),
         ("            return not unary()", "            return not disj()")]))

P.append(dict(id="hard_020", entry="autocomplete_trace", prompt='''from typing import Dict, List


def autocomplete_trace(history: Dict[str, int], typed: str) -> List[List[str]]:
    """history maps previously entered sentences to how often they were entered. After each character of `typed`, list up
    to three history sentences that start with the text typed so far, most frequent first, ties in alphabetical order.
    Return one list per typed character.
    >>> autocomplete_trace({"i love you": 5, "island": 3, "ironman": 2, "i love coding": 2}, "i ")
    [['i love you', 'island', 'i love coding'], ['i love you', 'i love coding']]
    """
''', solution='''    out = []
    for i in range(1, len(typed) + 1):
        pre = typed[:i]
        hits = sorted((s for s in history if s.startswith(pre)), key=lambda s: (-history[s], s))
        out.append(hits[:3])
    return out
''', tests=["({'i love you': 5, 'island': 3, 'ironman': 2, 'i love coding': 2}, 'i ')", "({}, 'abc')", "({'a': 1}, '')", "({'ab': 1, 'aa': 1, 'ac': 1, 'ad': 1}, 'a')",
            "({'car': 3, 'cart': 3, 'cat': 9, 'dog': 9}, 'cart!')", "({'x': 2, 'xy': 1, 'xyz': 3}, 'xyz')"],
mutants=[("key=lambda s: (-history[s], s)", "key=lambda s: (history[s], s)"), ("out.append(hits[:3])", "out.append(hits[:2])"), ("key=lambda s: (-history[s], s)", "key=lambda s: -history[s]")]))

P.append(dict(id="hard_021", entry="skyline", prompt='''from typing import List, Tuple


def skyline(buildings: List[Tuple[int, int, int]]) -> List[Tuple[int, int]]:
    """buildings are (left, right, height) rectangles standing on the ground (left < right, height > 0). Return the outline
    as the list of (x, h) points where the outline's height changes to h at x, sorted by x, with no two consecutive points
    of equal height; the outline ends with a point of height 0.
    >>> skyline([(2, 9, 10), (3, 7, 15), (5, 12, 12), (15, 20, 10), (19, 24, 8)])
    [(2, 10), (3, 15), (7, 12), (12, 0), (15, 10), (20, 8), (24, 0)]
    """
''', solution='''    import heapq
    xs = sorted({x for l, r, _ in buildings for x in (l, r)})
    bs = sorted(buildings); i = 0; heap = []; out = []
    for x in xs:
        while i < len(bs) and bs[i][0] <= x:
            heapq.heappush(heap, (-bs[i][2], bs[i][1])); i += 1
        while heap and heap[0][1] <= x:
            heapq.heappop(heap)
        h = -heap[0][0] if heap else 0
        if not out or out[-1][1] != h:
            out.append((x, h))
    return out
''', tests=["([(2, 9, 10), (3, 7, 15), (5, 12, 12), (15, 20, 10), (19, 24, 8)],)", "([],)", "([(0, 2, 3)],)", "([(0, 2, 3), (2, 5, 3)],)", "([(0, 2, 3), (2, 5, 4)],)",
            "([(1, 10, 5), (2, 3, 2), (4, 6, 9)],)", "([(0, 5, 7), (0, 5, 7), (0, 3, 9)],)", "([(1, 2, 1), (1, 2, 2), (1, 2, 3)],)", "([(0, 10, 1), (5, 6, 3), (5, 6, 2), (9, 12, 4)],)"],
mutants=[("while heap and heap[0][1] <= x:", "while heap and heap[0][1] < x:"), ("if not out or out[-1][1] != h:", "if True:"), ("while i < len(bs) and bs[i][0] <= x:", "while i < len(bs) and bs[i][0] < x:")]))

P.append(dict(id="hard_022", entry="longest_valid_parens", prompt='''def longest_valid_parens(s: str) -> int:
    """Length of the longest substring of s that is a well-formed sequence of '(' and ')' (other characters break a
    substring).
    >>> longest_valid_parens(")()())")
    4
    >>> longest_valid_parens("(()(")
    2
    """
''', solution='''    best = 0; stack = [-1]
    for i, ch in enumerate(s):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            stack.pop()
            if stack:
                best = max(best, i - stack[-1])
            else:
                stack.append(i)
        else:
            stack = [i]
    return best
''', tests=["(')()())',)", "('(()(',)", "('',)", "('((((',)", "('()(())',)", "('()x()',)", "('(()x)()()',)", "(')(((((()())()()))()(()))(',)", "('())(())',)", "('()(()',)"],
mutants=[("            else:\n                stack.append(i)\n        else:", "            else:\n                stack.append(i - 1)\n        else:"), ("best = max(best, i - stack[-1])", "best = max(best, i - stack[-1] + 1)"),
         ("        else:\n            stack = [i]", "        else:\n            pass")]))

P.append(dict(id="hard_023", entry="count_scc", prompt='''from typing import List, Tuple


def count_scc(n: int, edges: List[Tuple[int, int]]) -> int:
    """Number of strongly connected components of the directed graph with nodes 0..n-1 and the given edges (a node that
    reaches no cycle is a component by itself).
    >>> count_scc(5, [(0, 1), (1, 2), (2, 0), (1, 3), (3, 4)])
    3
    """
''', solution='''    adj = [[] for _ in range(n)]; radj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v); radj[v].append(u)
    seen = [False] * n; order = []
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = True; stack = [(s, 0)]
        while stack:
            u, i = stack.pop()
            if i < len(adj[u]):
                stack.append((u, i + 1)); v = adj[u][i]
                if not seen[v]:
                    seen[v] = True; stack.append((v, 0))
            else:
                order.append(u)
    comp = [False] * n; count = 0
    for s in reversed(order):
        if comp[s]:
            continue
        count += 1; comp[s] = True; stack = [s]
        while stack:
            u = stack.pop()
            for v in radj[u]:
                if not comp[v]:
                    comp[v] = True; stack.append(v)
    return count
''', tests=["(5, [(0, 1), (1, 2), (2, 0), (1, 3), (3, 4)])", "(0, [])", "(3, [])", "(3, [(0, 1), (1, 2)])", "(3, [(0, 1), (1, 2), (2, 0)])", "(4, [(0, 1), (1, 0), (2, 3), (3, 2), (1, 2)])",
            "(6, [(0, 1), (1, 2), (2, 3), (3, 1), (4, 5), (5, 4), (3, 4)])", "(5, [(i, (i * 2 + 1) % 5) for i in range(5)])", "(4, [(0, 0), (1, 1), (2, 3)])"],
mutants=[("for s in reversed(order):", "for s in order:"), ("for v in radj[u]:", "for v in adj[u]:")]))

P.append(dict(id="hard_024", entry="find_bridges", prompt='''from typing import List, Tuple


def find_bridges(n: int, edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Undirected simple graph on nodes 0..n-1 (no self-loops or repeated edges). Return every bridge (an edge whose removal
    disconnects its endpoints) as (smaller, larger), sorted.
    >>> find_bridges(5, [(0, 1), (1, 2), (2, 0), (1, 3), (3, 4)])
    [(1, 3), (3, 4)]
    """
''', solution='''    adj = [[] for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        adj[u].append((v, i)); adj[v].append((u, i))
    disc = [-1] * n; low = [0] * n; t = 0; out = []
    for s in range(n):
        if disc[s] != -1:
            continue
        disc[s] = low[s] = t; t += 1; stack = [(s, -1, 0)]
        while stack:
            u, pe, i = stack.pop()
            if i < len(adj[u]):
                stack.append((u, pe, i + 1)); v, e = adj[u][i]
                if e == pe:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = t; t += 1; stack.append((v, e, 0))
                else:
                    low[u] = min(low[u], disc[v])
            elif pe != -1:
                a, b = edges[pe]; p = a if b == u else b
                low[p] = min(low[p], low[u])
                if low[u] > disc[p]:
                    out.append((min(a, b), max(a, b)))
    return sorted(out)
''', tests=["(5, [(0, 1), (1, 2), (2, 0), (1, 3), (3, 4)])", "(1, [])", "(2, [(0, 1)])", "(4, [(0, 1), (1, 2), (2, 3), (3, 0)])", "(4, [(0, 1), (1, 2), (2, 3)])",
            "(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)])", "(7, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (5, 6), (6, 4)])", "(5, [(4, 3), (3, 2)])"],
mutants=[("if low[u] > disc[p]:", "if low[u] >= disc[p]:"), ("low[u] = min(low[u], disc[v])", "pass"), ("if e == pe:\n                    continue", "if False:\n                    continue")]))

P.append(dict(id="hard_025", entry="max_flow", prompt='''from typing import List, Tuple


def max_flow(n: int, edges: List[Tuple[int, int, int]], s: int, t: int) -> int:
    """Directed edges (u, v, capacity) on nodes 0..n-1, parallel edges allowed. Return the maximum flow from s to t
    (0 if s == t).
    >>> max_flow(4, [(0, 1, 3), (0, 2, 2), (1, 2, 5), (1, 3, 2), (2, 3, 3)], 0, 3)
    5
    """
''', solution='''    from collections import deque
    if s == t:
        return 0
    cap = [[0] * n for _ in range(n)]
    for u, v, c in edges:
        cap[u][v] += c
    flow = 0
    while True:
        par = [-1] * n; par[s] = s; q = deque([s])
        while q and par[t] == -1:
            u = q.popleft()
            for v in range(n):
                if par[v] == -1 and cap[u][v] > 0:
                    par[v] = u; q.append(v)
        if par[t] == -1:
            return flow
        f = float("inf"); v = t
        while v != s:
            f = min(f, cap[par[v]][v]); v = par[v]
        v = t
        while v != s:
            cap[par[v]][v] -= f; cap[v][par[v]] += f; v = par[v]
        flow += f
''', tests=["(4, [(0, 1, 3), (0, 2, 2), (1, 2, 5), (1, 3, 2), (2, 3, 3)], 0, 3)", "(2, [], 0, 1)", "(2, [(0, 1, 4), (0, 1, 6)], 0, 1)", "(3, [(0, 1, 5)], 0, 0)",
            "(6, [(0, 1, 16), (0, 2, 13), (1, 2, 10), (2, 1, 4), (1, 3, 12), (3, 2, 9), (2, 4, 14), (4, 3, 7), (3, 5, 20), (4, 5, 4)], 0, 5)",
            "(4, [(0, 1, 1), (0, 2, 1), (1, 2, 1), (1, 3, 1), (2, 3, 1)], 0, 3)", "(4, [(0, 1, 10), (1, 2, 1), (2, 3, 10)], 0, 3)", "(5, [(0, 1, 3), (1, 0, 3), (1, 4, 2), (0, 2, 1), (2, 4, 7), (3, 4, 9)], 0, 4)", "(8, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 7, 1), (0, 4, 1), (4, 5, 1), (5, 6, 1), (6, 7, 1), (1, 6, 1)], 0, 7)"],
mutants=[("cap[par[v]][v] -= f; cap[v][par[v]] += f; v = par[v]", "cap[par[v]][v] -= f; v = par[v]"), ("cap[u][v] += c", "cap[u][v] = c"),
         ("f = min(f, cap[par[v]][v]); v = par[v]", "f = cap[par[v]][v]; v = par[v]")]))
