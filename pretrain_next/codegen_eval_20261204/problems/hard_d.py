# EpodeCode hard 076-100 (2026-12-05). Original problems (classic ideas with their own specification); format: see build_codegen.py.
P = []

P.append(dict(id="hard_076", entry="ttl_cache_trace", prompt='''from typing import List


def ttl_cache_trace(capacity: int, ttl: int, ops: List[tuple]) -> List[object]:
    """Simulate a cache with at most `capacity` (>= 1) live entries. ops are ("put", t, key, value) or ("get", t, key) with
    non-decreasing times t. An entry put at time t expires at time t + ttl: a get at a time >= t + ttl misses. A get of a
    live entry returns its value and marks it most recently used (its expiry does not change); a miss returns -1. A put
    replaces any old entry for the key (new expiry, most recently used). Expired entries never count toward capacity;
    if a put of a new key finds `capacity` live entries, the least recently used live entry is evicted first. Return the
    results of the gets in order.
    >>> ttl_cache_trace(2, 10, [("put", 0, "a", 1), ("put", 1, "b", 2), ("get", 5, "a"), ("put", 6, "c", 3), ("get", 7, "b"), ("get", 9, "a"), ("get", 10, "a"), ("get", 12, "c")])
    [1, -1, 1, -1, 3]
    """
''', solution='''    store = {}; out = []; tick = 0
    for op in ops:
        tick += 1
        if op[0] == "get":
            _, t, k = op
            e = store.get(k)
            if e and e[1] > t:
                e[2] = tick; out.append(e[0])
            else:
                out.append(-1)
        else:
            _, t, k, v = op
            for key in [key for key, e in store.items() if e[1] <= t]:
                del store[key]
            if k not in store and len(store) >= capacity:
                victim = min(store, key=lambda x: store[x][2]); del store[victim]
            store[k] = [v, t + ttl, tick]
    return out
''', tests=["(2, 10, [('put', 0, 'a', 1), ('put', 1, 'b', 2), ('get', 5, 'a'), ('put', 6, 'c', 3), ('get', 7, 'b'), ('get', 9, 'a'), ('get', 10, 'a'), ('get', 12, 'c')])",
            "(2, 5, [('put', 0, 'a', 1), ('put', 1, 'b', 2), ('get', 2, 'a'), ('put', 5, 'c', 3), ('get', 5, 'b'), ('get', 5, 'c'), ('get', 5, 'a')])",
            "(1, 3, [('get', 0, 'x'), ('put', 0, 'x', 9), ('get', 2, 'x'), ('get', 3, 'x'), ('put', 3, 'x', 8), ('put', 4, 'y', 7), ('get', 4, 'x'), ('get', 4, 'y')])",
            "(3, 100, [('put', 1, 'a', 1), ('put', 2, 'b', 2), ('put', 3, 'c', 3), ('get', 4, 'a'), ('put', 5, 'd', 4), ('get', 6, 'b'), ('put', 7, 'a', 10), ('put', 8, 'e', 5), ('get', 9, 'c'), ('get', 9, 'a'), ('get', 9, 'd'), ('get', 9, 'e')])",
            "(2, 2, [('put', 0, 1, 'p'), ('put', 0, 2, 'q'), ('put', 1, 3, 'r'), ('get', 1, 1), ('get', 1, 2), ('get', 1, 3), ('get', 3, 3)])"],
mutants=[("if e and e[1] > t:", "if e and e[1] >= t:"), ("            for key in [key for key, e in store.items() if e[1] <= t]:\n                del store[key]\n", ""),
         ("e[2] = tick; out.append(e[0])", "out.append(e[0])")]))

P.append(dict(id="hard_077", entry="merge_accounts", prompt='''from typing import List


def merge_accounts(accounts: List[List[str]]) -> List[List[str]]:
    """Each account is [name, email, ...] with at least one email. Two accounts belong to the same person if they share an
    email (directly or through a chain of accounts); such accounts always have the same name. Return one entry per
    person: [name] followed by that person's distinct emails sorted, the entries sorted by name and then first email.
    >>> merge_accounts([["John", "js@m.com", "jn@m.com"], ["John", "jb@m.com", "js@m.com"], ["Mary", "mary@m.com"], ["John", "jd@m.com"]])
    [['John', 'jb@m.com', 'jn@m.com', 'js@m.com'], ['John', 'jd@m.com'], ['Mary', 'mary@m.com']]
    """
''', solution='''    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    owner = {}
    for acc in accounts:
        name, emails = acc[0], acc[1:]
        for e in emails:
            owner[e] = name
            parent[find(e)] = find(emails[0])
    groups = {}
    for e in owner:
        groups.setdefault(find(e), []).append(e)
    return sorted([[owner[r]] + sorted(es) for r, es in groups.items()], key=lambda a: (a[0], a[1]))
''', tests=["([['John', 'js@m.com', 'jn@m.com'], ['John', 'jb@m.com', 'js@m.com'], ['Mary', 'mary@m.com'], ['John', 'jd@m.com']],)", "([],)", "([['A', 'x'], ['A', 'x']],)",
            "([['A', 'a1', 'a2'], ['A', 'a3', 'a4'], ['A', 'a2', 'a3'], ['B', 'b1']],)", "([['K', 'k5', 'k1'], ['K', 'k3'], ['K', 'k4', 'k3'], ['K', 'k1', 'k4']],)",
            "([['Z', 'z@x'], ['Y', 'y@x'], ['Y', 'w@x']],)"],
mutants=[("parent[find(e)] = find(emails[0])", "parent[e] = emails[0]"), ("[[owner[r]] + sorted(es) for r, es in groups.items()]", "[[owner[r]] + es for r, es in groups.items()]")]))

P.append(dict(id="hard_078", entry="count_range_sums", prompt='''from typing import List


def count_range_sums(nums: List[int], lower: int, upper: int) -> int:
    """Number of index pairs i <= j with lower <= nums[i] + ... + nums[j] <= upper. len(nums) can be up to 50_000, so
    checking every pair is too slow.
    >>> count_range_sums([-2, 5, -1], -2, 2)
    3
    """
''', solution='''    pre = [0]
    for x in nums:
        pre.append(pre[-1] + x)
    def go(a):
        if len(a) <= 1:
            return a, 0
        m = len(a) // 2
        l, cl = go(a[:m]); r, cr = go(a[m:])
        cnt = cl + cr; lo = hi = 0
        for x in l:
            while lo < len(r) and r[lo] - x < lower:
                lo += 1
            while hi < len(r) and r[hi] - x <= upper:
                hi += 1
            cnt += hi - lo
        return sorted(l + r), cnt
    return go(pre)[1]
''', tests=["([-2, 5, -1], -2, 2)", "([], 0, 0)", "([0], 0, 0)", "([1, 1, 1], 2, 2)", "([-3, 1, 2, -2, 2, -1], -3, -1)", "([2147483647, -2147483648, -1, 0], -1, 0)",
            "import random\nrandom.seed(21)\nargs = ([random.randint(-10 ** 4, 10 ** 4) for _ in range(50000)], -5000, 7000)",
            "import random\nrandom.seed(22)\nargs = ([random.randint(-3, 3) for _ in range(40000)], 0, 0)"],
time_mult=2,
mutants=[("while hi < len(r) and r[hi] - x <= upper:", "while hi < len(r) and r[hi] - x < upper:"), ("cnt = cl + cr; lo = hi = 0", "cnt = cl; lo = hi = 0")]))

TREE_BUILD = '''    from collections import deque
    root = [values[0], None, None]; q = deque([root]); i = 1
    while q and i < len(values):
        node = q.popleft()
        if i < len(values) and values[i] is not None:
            node[1] = [values[i], None, None]; q.append(node[1])
        i += 1
        if i < len(values) and values[i] is not None:
            node[2] = [values[i], None, None]; q.append(node[2])
        i += 1
'''

P.append(dict(id="hard_079", entry="tree_max_path_sum", prompt='''from typing import List, Optional


def tree_max_path_sum(values: List[Optional[int]]) -> int:
    """values describes a non-empty binary tree in level order: the root first, then for each existing node in turn its
    left and right child, None meaning no child (trailing entries may be omitted). A path is a sequence of nodes joined by
    parent-child edges with no node used twice; it need not pass the root. Return the largest sum of a non-empty path.
    >>> tree_max_path_sum([1, 2, 3])
    6
    >>> tree_max_path_sum([-10, 9, 20, None, None, 15, 7])
    42
    """
''', solution=TREE_BUILD + '''    best = [values[0]]
    def gain(n):
        if n is None:
            return 0
        l = max(0, gain(n[1])); r = max(0, gain(n[2]))
        best[0] = max(best[0], n[0] + l + r)
        return n[0] + max(l, r)
    gain(root)
    return best[0]
''', tests=["([1, 2, 3],)", "([-10, 9, 20, None, None, 15, 7],)", "([-3],)", "([2, -1],)", "([-2, -1],)", "([5, 4, 8, 11, None, 13, 4, 7, 2, None, None, None, 1],)",
            "([1, -2, -3, 1, 3, -2, None, -1],)", "([9, 6, -3, None, None, -6, 2, None, None, 2, None, -6, -6, -6],)", "([10, 2, 10, 20, 1, None, -25, None, None, None, None, 3, 4],)"],
mutants=[("l = max(0, gain(n[1])); r = max(0, gain(n[2]))", "l = gain(n[1]); r = gain(n[2])"), ("return n[0] + max(l, r)", "return n[0] + l + r")]))

P.append(dict(id="hard_080", entry="vertical_order_tree", prompt='''from typing import List, Optional


def vertical_order_tree(values: List[Optional[int]]) -> List[List[int]]:
    """values describes a binary tree in level order (the root first, then for each existing node in turn its left and
    right child, None meaning no child; an empty list or [None] is an empty tree). The root is at row 0, column 0; a left
    child is one row down and one column left, a right child one row down and one column right. Return the node values
    column by column from left to right; within a column order them by row, and by value within the same row.
    >>> vertical_order_tree([3, 9, 20, None, None, 15, 7])
    [[9], [3, 15], [20], [7]]
    >>> vertical_order_tree([1, 2, 3, 4, 6, 5, 7])
    [[4], [2], [1, 5, 6], [3], [7]]
    """
''', solution='''    if not values or values[0] is None:
        return []
''' + TREE_BUILD + '''    cells = []
    def walk(n, r, c):
        if n is None:
            return
        cells.append((c, r, n[0])); walk(n[1], r + 1, c - 1); walk(n[2], r + 1, c + 1)
    walk(root, 0, 0)
    cells.sort(); out = []; prev = None
    for c, r, v in cells:
        if c != prev:
            out.append([]); prev = c
        out[-1].append(v)
    return out
''', tests=["([3, 9, 20, None, None, 15, 7],)", "([1, 2, 3, 4, 6, 5, 7],)", "([],)", "([None],)", "([8],)", "([1, 2, 3, 4, 5, 6, 7],)", "([3, 1, 4, 0, 2, 2],)",
            "([0, 8, 1, None, None, 3, 2, None, 4, 5, None, None, 7, 6],)", "([5, 1, 2, None, 4, 3, None, 9, None, None, 0],)"],
mutants=[("cells.append((c, r, n[0]))", "cells.append((c, 0, n[0]))"), ("cells.sort(); out = []; prev = None", "cells.sort(key=lambda x: (x[0], x[1])); out = []; prev = None")]))

P.append(dict(id="hard_081", entry="iso_duration_seconds", prompt='''from typing import Optional


def iso_duration_seconds(s: str) -> Optional[int]:
    """Parse a duration of the form "P[nW][nD][T[nH][nM][nS]]" (upper case, non-negative integers, the parts in this order,
    at least one part present, and a 'T' only when at least one of H, M, S follows) and return it in seconds (a day is
    86400 seconds). Return None for anything else, including months ("P1M") and fractions.
    >>> iso_duration_seconds("P1DT2H3M4S")
    93784
    >>> iso_duration_seconds("PT90M")
    5400
    >>> iso_duration_seconds("P1DT") is None
    True
    """
''', solution='''    import re
    m = re.fullmatch(r"P(?:(\\d+)W)?(?:(\\d+)D)?(?:T(?=\\d)(?:(\\d+)H)?(?:(\\d+)M)?(?:(\\d+)S)?)?", s)
    if not m or all(g is None for g in m.groups()):
        return None
    w, d, h, mi, se = (int(g) if g else 0 for g in m.groups())
    return (((w * 7 + d) * 24 + h) * 60 + mi) * 60 + se
''', tests=["('P1DT2H3M4S',)", "('PT90M',)", "('P1DT',)", "('P',)", "('PT',)", "('P1M',)", "('P2W',)", "('P1W1D',)", "('PT0S',)", "('PT1.5S',)", "('P1DT1S',)", "('pt1h',)",
            "('PT1S1M',)", "('PT36H',)", "('',)", "('P10W3DT23H59M59S',)", "('1D',)"],
mutants=[("(?:T(?=\\d)(?:", "(?:T(?:"), ("return (((w * 7 + d) * 24 + h) * 60 + mi) * 60 + se", "return (((w * 5 + d) * 24 + h) * 60 + mi) * 60 + se"),
         ("if not m or all(g is None for g in m.groups()):", "if not m:")]))

P.append(dict(id="hard_082", entry="semver_sort", prompt='''from typing import List


def semver_sort(versions: List[str]) -> List[str]:
    """Sort semantic versions "MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]" by precedence: compare MAJOR, MINOR, PATCH
    numerically; a version with a pre-release is lower than the same version without one; pre-releases compare their
    dot-separated identifiers left to right (numeric identifiers numerically and below alphanumeric ones, alphanumeric
    ones in ASCII order; if all shared identifiers are equal the shorter list is lower). Build metadata is ignored, and
    versions of equal precedence keep their input order.
    >>> semver_sort(["1.0.0", "1.0.0-rc.1", "1.0.0-alpha", "1.0.0-beta.11", "1.0.0-beta.2", "1.0.0-alpha.1"])
    ['1.0.0-alpha', '1.0.0-alpha.1', '1.0.0-beta.2', '1.0.0-beta.11', '1.0.0-rc.1', '1.0.0']
    """
''', solution='''    def key(v):
        v = v.split("+", 1)[0]
        core, _, pre = v.partition("-")
        nums = tuple(int(x) for x in core.split("."))
        if not pre:
            return (nums, 1, ())
        ids = tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in pre.split("."))
        return (nums, 0, ids)
    return sorted(versions, key=key)
''', tests=["(['1.0.0', '1.0.0-rc.1', '1.0.0-alpha', '1.0.0-beta.11', '1.0.0-beta.2', '1.0.0-alpha.1'],)", "([],)", "(['10.0.0', '9.0.0', '1.10.0', '1.9.0'],)",
            "(['1.0.0+b2', '1.0.0+b1', '1.0.0'],)", "(['1.0.0-alpha.beta', '1.0.0-alpha.1', '1.0.0-alpha', '1.0.0-beta'],)", "(['2.0.0-1', '2.0.0-a', '2.0.0-10', '2.0.0-2'],)",
            "(['1.2.3-x-y', '1.2.3-x', '1.2.3-x.1', '1.2.3'],)", "(['0.0.1', '0.0.1-0', '0.0.0'],)", "(['3.1.4-rc.1+exp.sha', '3.1.4-rc.1', '3.1.4-RC.1'],)"],
mutants=[("ids = tuple((0, int(p), \"\") if p.isdigit() else (1, 0, p) for p in pre.split(\".\"))", "ids = tuple((1, 0, p) for p in pre.split(\".\"))"),
         ("return (nums, 1, ())", "return (nums, -1, ())"), ("v = v.split(\"+\", 1)[0]", "v = v.replace(\"+\", \"-\") if \"-\" not in v else v.split(\"+\", 1)[0]")]))

P.append(dict(id="hard_083", entry="flatten_json", prompt='''def flatten_json(obj) -> dict:
    """obj is built from dicts (string keys), lists and scalars. Return a flat dict mapping paths to the scalar leaves:
    dict keys are joined with '.', list positions are written as "[i]" right after the parent path (so "a.b[0].c", and
    "[0]" for a top-level list). Empty dicts and empty lists are kept as leaf values; a scalar at the top level gets the
    path "".
    >>> flatten_json({"a": {"b": [1, {"c": None}]}, "d": []})
    {'a.b[0]': 1, 'a.b[1].c': None, 'd': []}
    """
''', solution='''    out = {}
    def walk(x, path):
        if isinstance(x, dict) and x:
            for k, v in x.items():
                walk(v, f"{path}.{k}" if path else k)
        elif isinstance(x, list) and x:
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")
        else:
            out[path] = x
    walk(obj, "")
    return out
''', tests=["({'a': {'b': [1, {'c': None}]}, 'd': []},)", "(5,)", "({},)", "([],)", "([1, [2, [3]]],)", "({'x': {'y': {'z': 'deep'}}, 'w': {}},)", "([{'a': 1}, {'b': [True, False]}],)",
            "({'k': [[], {}, [[]]]},)"],
mutants=[("if isinstance(x, dict) and x:", "if isinstance(x, dict):"), ("walk(v, f\"{path}[{i}]\")", "walk(v, f\"{path}.[{i}]\" if path else f\"[{i}]\")"), ("walk(v, f\"{path}.{k}\" if path else k)", "walk(v, f\"{path}.{k}\")")]))

P.append(dict(id="hard_084", entry="line_diff", prompt='''from typing import List


def line_diff(a: List[str], b: List[str]) -> List[str]:
    """Produce a line diff turning a into b with as many unchanged lines as possible. Walk both lists from the start:
    when the current lines are equal, output "  " + line and advance both; otherwise output "- " + a's line if removing it
    still allows a longest common subsequence of the remaining lines (removals are preferred), else "+ " + b's line.
    >>> line_diff(["a", "b", "c"], ["a", "c", "d"])
    ['  a', '- b', '  c', '+ d']
    """
''', solution='''    n, m = len(a), len(b)
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i][j] = L[i + 1][j + 1] + 1 if a[i] == b[j] else max(L[i + 1][j], L[i][j + 1])
    out = []; i = j = 0
    while i < n or j < m:
        if i < n and j < m and a[i] == b[j]:
            out.append("  " + a[i]); i += 1; j += 1
        elif j == m or (i < n and L[i + 1][j] >= L[i][j + 1]):
            out.append("- " + a[i]); i += 1
        else:
            out.append("+ " + b[j]); j += 1
    return out
''', tests=["(['a', 'b', 'c'], ['a', 'c', 'd'])", "([], [])", "(['x'], [])", "([], ['y'])", "(['a', 'b'], ['b', 'a'])", "(['a', 'b', 'c', 'a', 'b', 'b', 'a'], ['c', 'b', 'a', 'b', 'a', 'c'])",
            "(['same', 'lines'], ['same', 'lines'])", "(['x', 'y', 'z'], ['p', 'q'])", "(['h', 'e', 'l', 'l', 'o'], ['y', 'e', 'l', 'l', 'o', 'w'])"],
mutants=[("elif j == m or (i < n and L[i + 1][j] >= L[i][j + 1]):", "elif j == m or (i < n and L[i + 1][j] > L[i][j + 1]):"),
         ("L[i][j] = L[i + 1][j + 1] + 1 if a[i] == b[j] else max(L[i + 1][j], L[i][j + 1])", "L[i][j] = L[i + 1][j + 1] if a[i] == b[j] else max(L[i + 1][j], L[i][j + 1])")]))

P.append(dict(id="hard_085", entry="user_rate_limiter", prompt='''from typing import List, Tuple


def user_rate_limiter(requests: List[Tuple[int, str]], limit: int, window: int) -> List[bool]:
    """requests are (time, user) in non-decreasing time order. A request is accepted if that user has fewer than `limit`
    accepted requests with times in (time - window, time]; rejected requests do not count. Return the decisions.
    >>> user_rate_limiter([(1, "a"), (2, "a"), (3, "a"), (11, "a"), (12, "b")], 2, 10)
    [True, True, False, True, True]
    """
''', solution='''    from collections import defaultdict, deque
    log = defaultdict(deque); out = []
    for t, u in requests:
        q = log[u]
        while q and q[0] <= t - window:
            q.popleft()
        if len(q) < limit:
            q.append(t); out.append(True)
        else:
            out.append(False)
    return out
''', tests=["([(1, 'a'), (2, 'a'), (3, 'a'), (11, 'a'), (12, 'b')], 2, 10)", "([], 1, 1)", "([(5, 'x'), (5, 'x')], 1, 1)", "([(0, 'x'), (1, 'x'), (2, 'x')], 1, 1)",
            "([(0, 'u'), (1, 'v'), (2, 'u'), (3, 'u'), (4, 'v'), (5, 'u'), (9, 'u'), (10, 'u')], 2, 5)", "([(t, 'z') for t in range(0, 30, 2)], 3, 7)", "([(10, 'k'), (12, 'k'), (19, 'k'), (20, 'k'), (21, 'k')], 2, 10)"],
mutants=[("while q and q[0] <= t - window:", "while q and q[0] < t - window:"), ("        else:\n            out.append(False)", "        else:\n            q.append(t); out.append(False)")]))

P.append(dict(id="hard_086", entry="lexi_shortest_path", prompt='''from typing import List, Tuple


def lexi_shortest_path(n: int, edges: List[Tuple[int, int, int]], s: int, t: int) -> List[int]:
    """Directed edges (u, v, w) with w >= 0 (zero allowed) on nodes 0..n-1. Return a minimum-weight path from s to t as
    the list of its nodes; among all minimum-weight paths return the lexicographically smallest list. Return [] if t is
    unreachable and [s] if s == t.
    >>> lexi_shortest_path(4, [(0, 1, 1), (0, 2, 1), (1, 3, 1), (2, 3, 1)], 0, 3)
    [0, 1, 3]
    >>> lexi_shortest_path(4, [(0, 2, 1), (2, 3, 1), (0, 1, 2), (1, 3, 0)], 0, 3)
    [0, 1, 3]
    """
''', solution='''    import heapq
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    done = set(); heap = [(0, [s])]
    while heap:
        d, path = heapq.heappop(heap); u = path[-1]
        if u in done:
            continue
        done.add(u)
        if u == t:
            return path
        for v, w in adj[u]:
            if v not in done:
                heapq.heappush(heap, (d + w, path + [v]))
    return []
''', tests=["(4, [(0, 1, 1), (0, 2, 1), (1, 3, 1), (2, 3, 1)], 0, 3)", "(4, [(0, 2, 1), (2, 3, 1), (0, 1, 2), (1, 3, 0)], 0, 3)", "(3, [(0, 1, 1)], 0, 2)", "(2, [], 1, 1)",
            "(5, [(0, 4, 0), (4, 1, 0), (0, 2, 0), (2, 1, 0), (1, 3, 5)], 0, 3)", "(5, [(0, 3, 1), (3, 4, 1), (0, 1, 1), (1, 2, 0), (2, 4, 1)], 0, 4)",
            "(6, [(0, 5, 2), (0, 1, 1), (1, 5, 1), (5, 2, 0), (0, 4, 2), (4, 2, 0), (2, 3, 1)], 0, 3)", "(4, [(0, 3, 0), (0, 1, 0), (1, 2, 0), (2, 3, 0)], 0, 3)"],
mutants=[("heapq.heappush(heap, (d + w, path + [v]))", "heapq.heappush(heap, (d + max(w, 1), path + [v]))"),
         ("    done = set(); heap = [(0, [s])]\n    while heap:\n        d, path = heapq.heappop(heap); u = path[-1]",
          "    done = set(); heap = [(0, s, [s])]\n    while heap:\n        d, _, path = heapq.heappop(heap); u = path[-1]"),
         ("heapq.heappush(heap, (d + w, path + [v]))", "heapq.heappush(heap, (d + w, v, path + [v]))")]))

P.append(dict(id="hard_087", entry="calendar_k_booking", prompt='''from typing import List, Tuple


def calendar_k_booking(ops: List[Tuple[int, int]], k: int) -> List[bool]:
    """Bookings are half-open intervals [start, end). Process them in order: a booking is accepted unless accepting it
    would make some moment covered by more than k accepted bookings (k >= 1). Return the decisions.
    >>> calendar_k_booking([(10, 20), (50, 60), (10, 40), (5, 15), (5, 10), (25, 55)], 2)
    [True, True, True, False, True, True]
    """
''', solution='''    accepted = []; out = []
    for s, e in ops:
        pts = sorted({s} | {a for a, b in accepted if s < a < e})
        ok = True
        for p in pts:
            cnt = sum(1 for a, b in accepted if a <= p < b)
            if cnt + 1 > k:
                ok = False
                break
        if ok:
            accepted.append((s, e))
        out.append(ok)
    return out
''', tests=["([(10, 20), (50, 60), (10, 40), (5, 15), (5, 10), (25, 55)], 2)", "([], 1)", "([(1, 2), (1, 2)], 1)", "([(1, 2), (2, 3)], 1)", "([(0, 10), (5, 6), (1, 9), (7, 8)], 3)",
            "([(0, 10), (2, 4), (3, 6), (5, 8), (3, 4)], 2)", "([(5, 10), (0, 6), (9, 12), (4, 11), (0, 20)], 2)", "([(i, i + 5) for i in range(10)], 3)"],
mutants=[("if cnt + 1 > k:", "if cnt + 1 >= k:"), ("pts = sorted({s} | {a for a, b in accepted if s < a < e})", "pts = sorted({s})")]))

P.append(dict(id="hard_088", entry="burst_balloons_max", prompt='''from typing import List


def burst_balloons_max(nums: List[int]) -> int:
    """Balloons in a row carry the numbers nums. Bursting balloon i earns left * nums[i] * right, where left and right are
    the numbers of its current neighbours (1 beyond either end); it then disappears. Return the most coins obtainable by
    bursting all balloons in the best order.
    >>> burst_balloons_max([3, 1, 5, 8])
    167
    """
''', solution='''    a = [1] + list(nums) + [1]; n = len(a)
    dp = [[0] * n for _ in range(n)]
    for gap in range(2, n):
        for i in range(n - gap):
            j = i + gap
            dp[i][j] = max(dp[i][k] + dp[k][j] + a[i] * a[k] * a[j] for k in range(i + 1, j))
    return dp[0][n - 1]
''', tests=["([3, 1, 5, 8],)", "([],)", "([7],)", "([1, 5],)", "([0, 0, 0],)", "([9, 76, 64, 21],)", "([2, 4, 8, 4, 0, 7, 8, 9, 1, 2, 4, 7, 1, 7, 3, 6],)"],
mutants=[("a[i] * a[k] * a[j]", "a[k - 1] * a[k] * a[k + 1]"), ("dp[i][j] = max(dp[i][k]", "dp[i][j] = min(dp[i][k]")]))

P.append(dict(id="hard_089", entry="palindrome_partition_changes", prompt='''def palindrome_partition_changes(s: str, k: int) -> int:
    """Change as few characters of s as possible so that s can then be split into exactly k (1 <= k <= len(s)) non-empty
    contiguous pieces that are all palindromes. Return the number of changes.
    >>> palindrome_partition_changes("abc", 2)
    1
    >>> palindrome_partition_changes("aabbc", 3)
    0
    """
''', solution='''    n = len(s)
    cost = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            cost[i][j] = (cost[i + 1][j - 1] if length > 2 else 0) + (s[i] != s[j])
    INF = float("inf")
    dp = [[INF] * (k + 1) for _ in range(n + 1)]; dp[0][0] = 0
    for i in range(1, n + 1):
        for p in range(1, min(i, k) + 1):
            dp[i][p] = min(dp[j][p - 1] + cost[j][i - 1] for j in range(p - 1, i))
    return dp[n][k]
''', tests=["('abc', 2)", "('aabbc', 3)", "('leetcode', 8)", "('a', 1)", "('ab', 1)", "('abcdef', 1)", "('abcdef', 2)", "('racecarxyz', 2)", "('faaglagedtwnejzpuarkgwgoefwra', 4)"],
mutants=[("cost[i][j] = (cost[i + 1][j - 1] if length > 2 else 0) + (s[i] != s[j])", "cost[i][j] = (cost[i + 1][j - 1] if length > 2 else 0)"),
         ("dp[i][p] = min(dp[j][p - 1] + cost[j][i - 1] for j in range(p - 1, i))", "dp[i][p] = min(dp[j][p - 1] + cost[j][i - 1] for j in range(p - 1, p))")]))

P.append(dict(id="hard_090", entry="longest_common_substring_all", prompt='''from typing import List


def longest_common_substring_all(strings: List[str]) -> str:
    """Longest string that is a contiguous substring of every string in the non-empty list; if several are equally long
    return the lexicographically smallest; "" if they share no character.
    >>> longest_common_substring_all(["interstellar", "internet", "interval"])
    'inter'
    >>> longest_common_substring_all(["abc", "def"])
    ''
    """
''', solution='''    base = min(strings, key=len)
    def common(L):
        subs = {base[i:i + L] for i in range(len(base) - L + 1)}
        for s in strings:
            subs &= {s[i:i + L] for i in range(len(s) - L + 1)}
            if not subs:
                break
        return subs
    lo, hi, best = 1, len(base), ""
    while lo <= hi:
        mid = (lo + hi) // 2; c = common(mid)
        if c:
            best = min(c); lo = mid + 1
        else:
            hi = mid - 1
    return best
''', tests=["(['interstellar', 'internet', 'interval'],)", "(['abc', 'def'],)", "(['same'],)", "(['', 'abc'],)", "(['xabcy', 'zbcaw', 'qcabr'],)", "(['banana', 'ananas', 'canal'],)",
            "(['zzab', 'abzz'],)", "(['mississippi', 'missouri', 'misspell'],)"],
mutants=[("best = min(c); lo = mid + 1", "best = max(c); lo = mid + 1"), ("subs &= {s[i:i + L] for i in range(len(s) - L + 1)}", "subs |= {s[i:i + L] for i in range(len(s) - L + 1)}")]))

P.append(dict(id="hard_091", entry="rle_min_length", prompt='''def rle_min_length(s: str, k: int) -> int:
    """Run-length encoding writes each maximal run of a repeated character as the character followed by the run length,
    omitting a length of 1 ("aabccc" -> "a2bc3"). Delete at most k characters of s (len(s) <= 100) to make the encoding
    as short as possible; return that length.
    >>> rle_min_length("aaabcccd", 2)
    4
    >>> rle_min_length("aabbaa", 2)
    2
    """
''', solution='''    from functools import lru_cache
    def enc(cnt):
        return 1 if cnt == 1 else 2 if cnt < 10 else 3 if cnt < 100 else 4
    @lru_cache(maxsize=None)
    def dp(i, k):
        if k < 0:
            return float("inf")
        if len(s) - i <= k:
            return 0
        best = dp(i + 1, k - 1)
        same = diff = 0
        for j in range(i, len(s)):
            if s[j] == s[i]:
                same += 1
            else:
                diff += 1
                if diff > k:
                    break
            best = min(best, enc(same) + dp(j + 1, k - diff))
        return best
    return dp(0, k)
''', tests=["('aaabcccd', 2)", "('aabbaa', 2)", "('aaaaaaaaaaa', 0)", "('', 0)", "('abc', 3)", "('baaa', 1)", "('aaaaaaaaaab', 1)", "('abcdefghijklmnopqrstuvwxyz', 0)", "('a' * 100, 0)",
            "('a' * 100, 1)", "('abbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbba', 2)"],
mutants=[("return 1 if cnt == 1 else 2 if cnt < 10 else 3 if cnt < 100 else 4", "return 1 if cnt == 1 else 2 if cnt <= 10 else 3 if cnt < 100 else 4"), ("best = dp(i + 1, k - 1)", "best = float(\"inf\")")]))

P.append(dict(id="hard_092", entry="max_events_attended", prompt='''from typing import List, Tuple


def max_events_attended(events: List[Tuple[int, int]]) -> int:
    """Event i can be attended on any one day d with start <= d <= end; you can attend at most one event per day. Return
    the largest number of events you can attend.
    >>> max_events_attended([(1, 2), (2, 3), (3, 4)])
    3
    >>> max_events_attended([(1, 2), (2, 3), (3, 4), (1, 2)])
    4
    """
''', solution='''    import heapq
    events = sorted(events); heap = []; i = 0; n = len(events); day = 0; count = 0
    while i < n or heap:
        if not heap:
            day = max(day, events[i][0])
        while i < n and events[i][0] <= day:
            heapq.heappush(heap, events[i][1]); i += 1
        while heap and heap[0] < day:
            heapq.heappop(heap)
        if heap:
            heapq.heappop(heap); count += 1; day += 1
    return count
''', tests=["([(1, 2), (2, 3), (3, 4)],)", "([(1, 2), (2, 3), (3, 4), (1, 2)],)", "([],)", "([(5, 5), (5, 5), (5, 5)],)", "([(1, 5), (1, 5), (1, 5), (2, 3), (2, 3)],)",
            "([(1, 4), (4, 4), (2, 2), (3, 4), (1, 1)],)", "([(1, 100000)] * 3 + [(1, 1), (2, 2)],)", "([(1, 10), (2, 2), (2, 2), (2, 2), (2, 2)],)", "([(7, 9), (1, 2), (8, 8), (8, 8), (3, 3)],)"],
mutants=[("while heap and heap[0] < day:", "while heap and heap[0] <= day:"), ("heapq.heappush(heap, events[i][1]); i += 1", "heapq.heappush(heap, events[i][0]); i += 1")]))

P.append(dict(id="hard_093", entry="min_taps_to_water", prompt='''from typing import List


def min_taps_to_water(n: int, ranges: List[int]) -> int:
    """A garden covers the interval [0, n]. There are n + 1 taps at positions 0..n; tap i waters [i - ranges[i],
    i + ranges[i]] (ranges[i] >= 0). Return the fewest taps to open so that the whole interval [0, n] is watered, or -1.
    >>> min_taps_to_water(5, [3, 4, 1, 1, 0, 0])
    1
    >>> min_taps_to_water(3, [0, 0, 0, 0])
    -1
    """
''', solution='''    reach = [0] * (n + 1)
    for i, r in enumerate(ranges):
        lo = max(0, i - r); hi = min(n, i + r)
        reach[lo] = max(reach[lo], hi)
    taps = 0; cur_end = 0; far = 0
    for i in range(n):
        far = max(far, reach[i])
        if i == cur_end:
            if far <= i:
                return -1
            taps += 1; cur_end = far
    return taps
''', tests=["(5, [3, 4, 1, 1, 0, 0])", "(3, [0, 0, 0, 0])", "(0, [0])", "(1, [1, 0])", "(7, [1, 2, 1, 0, 2, 1, 0, 1])", "(8, [4, 0, 0, 0, 0, 0, 0, 0, 4])", "(8, [4, 0, 0, 0, 4, 0, 0, 0, 4])",
            "(9, [0, 5, 0, 3, 3, 3, 1, 4, 0, 4])", "(6, [1, 0, 0, 2, 0, 0, 1])", "(3, [3, 1, 0, 0])"],
mutants=[("if far <= i:", "if far < i:"), ("reach[lo] = max(reach[lo], hi)", "reach[lo] = hi")]))

P.append(dict(id="hard_094", entry="subarrays_exactly_k_distinct", prompt='''from typing import List


def subarrays_exactly_k_distinct(nums: List[int], k: int) -> int:
    """Number of non-empty contiguous subarrays containing exactly k (>= 1) distinct values. len(nums) can be up to
    50_000, so checking every subarray is too slow.
    >>> subarrays_exactly_k_distinct([1, 2, 1, 2, 3], 2)
    7
    >>> subarrays_exactly_k_distinct([1, 2, 1, 3, 4], 3)
    3
    """
''', solution='''    def at_most(k):
        cnt = {}; lo = 0; total = 0
        for hi, x in enumerate(nums):
            cnt[x] = cnt.get(x, 0) + 1
            while len(cnt) > k:
                y = nums[lo]; cnt[y] -= 1
                if cnt[y] == 0:
                    del cnt[y]
                lo += 1
            total += hi - lo + 1
        return total
    return at_most(k) - at_most(k - 1)
''', tests=["([1, 2, 1, 2, 3], 2)", "([1, 2, 1, 3, 4], 3)", "([], 1)", "([5], 1)", "([5], 2)", "([1, 1, 1], 1)", "([1, 2, 3, 4], 4)",
            "import random\nrandom.seed(31)\nargs = ([random.randint(1, 50) for _ in range(50000)], 20)", "import random\nrandom.seed(32)\nargs = ([random.randint(1, 3) for _ in range(50000)], 2)"],
time_mult=2,
mutants=[("return at_most(k) - at_most(k - 1)", "return at_most(k) - at_most(max(k - 2, 0))"), ("return at_most(k) - at_most(k - 1)", "return at_most(k)")]))

P.append(dict(id="hard_095", entry="sum_subarray_minimums", prompt='''from typing import List


def sum_subarray_minimums(arr: List[int]) -> int:
    """Sum of min(sub) over all non-empty contiguous subarrays sub of the positive integers arr, modulo 1_000_000_007.
    len(arr) can be up to 50_000, so enumerating subarrays is too slow.
    >>> sum_subarray_minimums([3, 1, 2, 4])
    17
    >>> sum_subarray_minimums([11, 81, 94, 43, 3])
    444
    """
''', solution='''    MOD = 10 ** 9 + 7; n = len(arr)
    left = [0] * n; right = [0] * n; st = []
    for i in range(n):
        while st and arr[st[-1]] > arr[i]:
            st.pop()
        left[i] = i - st[-1] if st else i + 1
        st.append(i)
    st = []
    for i in range(n - 1, -1, -1):
        while st and arr[st[-1]] >= arr[i]:
            st.pop()
        right[i] = st[-1] - i if st else n - i
        st.append(i)
    return sum(arr[i] * left[i] * right[i] for i in range(n)) % MOD
''', tests=["([3, 1, 2, 4],)", "([11, 81, 94, 43, 3],)", "([],)", "([7],)", "([2, 2, 2],)", "([1, 2, 3, 4, 5],)", "([5, 4, 3, 2, 1],)", "([3, 1, 3, 1, 3],)",
            "import random\nrandom.seed(41)\nargs = ([random.randint(1, 30000) for _ in range(50000)],)", "import random\nrandom.seed(42)\nargs = ([random.randint(1, 3) for _ in range(30000)],)"],
time_mult=2,
mutants=[("while st and arr[st[-1]] >= arr[i]:", "while st and arr[st[-1]] > arr[i]:"), ("return sum(arr[i] * left[i] * right[i] for i in range(n)) % MOD", "return sum(arr[i] * left[i] * right[i] for i in range(n))")]))

P.append(dict(id="hard_096", entry="count_lis", prompt='''from typing import List


def count_lis(nums: List[int]) -> int:
    """Number of longest strictly increasing subsequences of nums (subsequences are counted by their positions, so equal
    values at different positions give different subsequences). An empty list gives 0.
    >>> count_lis([1, 3, 5, 4, 7])
    2
    >>> count_lis([2, 2, 2, 2, 2])
    5
    """
''', solution='''    n = len(nums)
    if n == 0:
        return 0
    length = [1] * n; count = [1] * n
    for i in range(n):
        for j in range(i):
            if nums[j] < nums[i]:
                if length[j] + 1 > length[i]:
                    length[i] = length[j] + 1; count[i] = count[j]
                elif length[j] + 1 == length[i]:
                    count[i] += count[j]
    best = max(length)
    return sum(c for l, c in zip(length, count) if l == best)
''', tests=["([1, 3, 5, 4, 7],)", "([2, 2, 2, 2, 2],)", "([],)", "([1, 2, 4, 3, 5, 4, 7, 2],)", "([1, 1, 2, 2, 3, 3],)", "([5, 4, 3, 2, 1],)", "([3, 1, 2],)",
            "([(i * 37) % 23 for i in range(60)],)", "([1, 2, 3, 1, 2, 3, 1, 2, 3],)"],
mutants=[("length[i] = length[j] + 1; count[i] = count[j]", "length[i] = length[j] + 1; count[i] = 1"), ("if nums[j] < nums[i]:", "if nums[j] <= nums[i]:")]))

P.append(dict(id="hard_097", entry="parse_query_string", prompt='''from typing import Dict, List


def parse_query_string(qs: str) -> Dict[str, List[str]]:
    """Parse a URL query string (an optional leading '?'; pairs separated by '&'; empty pairs ignored). Each pair splits
    at its first '=' into key and value (no '=' means an empty value). In keys and values '+' means a space and %XX
    escapes are decoded as UTF-8 (malformed escapes are kept as written). Return {key: [values in order]}.
    >>> parse_query_string("?a=1&b=x+y&a=%41%42&c")
    {'a': ['1', 'AB'], 'b': ['x y'], 'c': ['']}
    """
''', solution='''    from urllib.parse import unquote_plus
    out = {}
    if qs.startswith("?"):
        qs = qs[1:]
    for part in qs.split("&"):
        if not part:
            continue
        k, _, v = part.partition("=")
        out.setdefault(unquote_plus(k), []).append(unquote_plus(v))
    return out
''', tests=["('?a=1&b=x+y&a=%41%42&c',)", "('',)", "('?',)", "('&&x=1&&',)", "('k=a=b',)", "('q=caf%C3%A9+au+lait&q=%zz&n%20m=%2B',)", "('=v&k=',)", "('a+b=c%26d&a b=e',)"],
mutants=[("k, _, v = part.partition(\"=\")", "k, _, v = part.rpartition(\"=\")"), ("out.setdefault(unquote_plus(k), []).append(unquote_plus(v))", "out.setdefault(unquote_plus(k), []).append(v.replace(\"+\", \" \"))"),
         ("        if not part:\n            continue\n", "")]))

P.append(dict(id="hard_098", entry="word_squares", prompt='''from typing import List


def word_squares(words: List[str]) -> List[List[str]]:
    """words are distinct and all of the same length n. A word square is a list of n words (repeats allowed) whose k-th
    row reads the same as its k-th column for every k. Return all word squares that can be built, sorted.
    >>> word_squares(["area", "lead", "wall", "lady", "ball"])
    [['ball', 'area', 'lead', 'lady'], ['wall', 'area', 'lead', 'lady']]
    """
''', solution='''    n = len(words[0]) if words else 0
    pref = {}
    for w in words:
        for i in range(n + 1):
            pref.setdefault(w[:i], []).append(w)
    out = []
    def build(sq):
        if len(sq) == n:
            out.append(list(sq))
            return
        p = "".join(w[len(sq)] for w in sq)
        for w in pref.get(p, []):
            sq.append(w); build(sq); sq.pop()
    if n:
        build([])
    return sorted(out)
''', tests=["(['area', 'lead', 'wall', 'lady', 'ball'],)", "([],)", "(['aa'],)", "(['ab', 'ba'],)", "(['abat', 'baba', 'atan', 'atal'],)", "(['xyz', 'yzx', 'zxy'],)", "(['a', 'b'],)"],
mutants=[("p = \"\".join(w[len(sq)] for w in sq)", "p = \"\".join(w[0] for w in sq)"), ("for w in pref.get(p, []):", "for w in [x for x in pref.get(p, []) if x not in sq]:")]))

P.append(dict(id="hard_099", entry="shortest_tour_all_nodes", prompt='''from typing import List


def shortest_tour_all_nodes(graph: List[List[int]]) -> int:
    """graph is the adjacency list of a connected undirected graph with at most 12 nodes. Return the number of edges in
    the shortest walk that visits every node at least once; it may start and end anywhere and reuse nodes and edges.
    >>> shortest_tour_all_nodes([[1, 2, 3], [0], [0], [0]])
    4
    >>> shortest_tour_all_nodes([[1], [0, 2, 4], [1, 3, 4], [2], [1, 2]])
    4
    """
''', solution='''    from collections import deque
    n = len(graph)
    if n <= 1:
        return 0
    full = (1 << n) - 1
    q = deque((i, 1 << i, 0) for i in range(n)); seen = {(i, 1 << i) for i in range(n)}
    while q:
        u, mask, d = q.popleft()
        for v in graph[u]:
            nm = mask | (1 << v)
            if nm == full:
                return d + 1
            if (v, nm) not in seen:
                seen.add((v, nm)); q.append((v, nm, d + 1))
    return -1
''', tests=["([[1, 2, 3], [0], [0], [0]],)", "([[1], [0, 2, 4], [1, 3, 4], [2], [1, 2]],)", "([[]],)", "([[1], [0]],)", "([[1], [0, 2], [1, 3], [2]],)", "([[1, 2], [0, 2], [0, 1]],)",
            "([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0]],)", "([[2, 3], [7], [0, 6], [0, 4, 7], [3, 8], [7], [2], [5, 3, 1], [4]],)"],
time_mult=2,
mutants=[("q = deque((i, 1 << i, 0) for i in range(n)); seen = {(i, 1 << i) for i in range(n)}", "q = deque([(0, 1, 0)]); seen = {(0, 1)}"),
         ("if (v, nm) not in seen:", "if all(x[0] != v for x in seen):")]))

P.append(dict(id="hard_100", entry="reaching_points", prompt='''def reaching_points(sx: int, sy: int, tx: int, ty: int) -> bool:
    """From a point (x, y) of positive integers you may move to (x + y, y) or to (x, x + y). Return True if (tx, ty) can be
    reached from (sx, sy) in zero or more moves. Coordinates go up to 10**9.
    >>> reaching_points(1, 1, 3, 5)
    True
    >>> reaching_points(1, 1, 2, 2)
    False
    """
''', solution='''    while tx >= sx and ty >= sy:
        if tx == sx and ty == sy:
            return True
        if tx > ty:
            if ty == sy:
                return (tx - sx) % ty == 0
            tx %= ty
        else:
            if tx == sx:
                return (ty - sy) % tx == 0
            ty %= tx
    return False
''', tests=["(1, 1, 3, 5)", "(1, 1, 2, 2)", "(1, 1, 1, 1)", "(3, 7, 3, 4)", "(9, 5, 12, 8)", "(1, 1, 1000000000, 1)", "(35, 13, 455955547, 420098884)", "(3, 3, 12, 9)", "(2, 5, 27, 5)",
            "(2, 5, 28, 5)", "(4, 9, 4, 1000000000)", "(2, 1, 999999999, 2)"],
time_mult=2,
mutants=[("return (tx - sx) % ty == 0", "return True"), ("            tx %= ty\n", "            tx -= ty\n")]))
