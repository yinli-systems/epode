# EpodeCode very hard 051-075 (2026-12-05). Original problems (classic ideas or real-world tasks with their own specification);
# format: see build_codegen.py. Prompts and solutions are raw strings (backslashes kept as written).
P = []

P.append(dict(id="vhard_051", entry="text_editor_trace", prompt=r'''from typing import List, Tuple


def text_editor_trace(ops: List[tuple]) -> Tuple[str, int]:
    """Simulate a text editor holding text and a cursor (0..len(text)), both starting empty/0. Operations:
      ("type", s): insert s at the cursor; the cursor ends after the inserted text.
      ("left", n) / ("right", n): move the cursor n places, stopping at the ends.
      ("backspace", n): delete up to n characters before the cursor. ("delete", n): delete up to n characters after it.
      ("undo",): revert the most recent not-yet-undone text change, restoring text and cursor exactly as they were just
          before that change. ("redo",): re-apply the most recently undone change, restoring text and cursor as they were
          just after it. Both do nothing when there is nothing to undo or redo.
    A text change is a type, backspace or delete that actually changed the text; only those are recorded, and recording
    a new one discards everything that could be redone. Cursor moves are never recorded. Return (text, cursor).
    >>> text_editor_trace([("type", "hello"), ("left", 2), ("type", "XY"), ("undo",), ("right", 9), ("type", "!"), ("undo",), ("redo",)])
    ('hello!', 6)
    """
''', solution=r'''    text = ""; cur = 0; undo = []; redo = []
    def record(before):
        undo.append((before, (text, cur))); redo.clear()
    for op in ops:
        k = op[0]
        if k == "type":
            if op[1]:
                before = (text, cur); text = text[:cur] + op[1] + text[cur:]; cur += len(op[1]); record(before)
        elif k == "left":
            cur = max(0, cur - op[1])
        elif k == "right":
            cur = min(len(text), cur + op[1])
        elif k == "backspace":
            d = min(op[1], cur)
            if d:
                before = (text, cur); text = text[:cur - d] + text[cur:]; cur -= d; record(before)
        elif k == "delete":
            d = min(op[1], len(text) - cur)
            if d:
                before = (text, cur); text = text[:cur] + text[cur + d:]; record(before)
        elif k == "undo":
            if undo:
                b, a = undo.pop(); redo.append((b, a)); text, cur = b
        elif k == "redo":
            if redo:
                b, a = redo.pop(); undo.append((b, a)); text, cur = a
    return (text, cur)
''', tests=["([('type', 'hello'), ('left', 2), ('type', 'XY'), ('undo',), ('right', 9), ('type', '!'), ('undo',), ('redo',)],)", "([],)", "([('undo',), ('redo',), ('left', 3)],)",
            "([('type', 'abc'), ('backspace', 5), ('undo',), ('left', 1), ('delete', 9), ('undo',), ('undo',), ('redo',), ('redo',), ('redo',)],)",
            "([('type', 'one'), ('type', ' two'), ('undo',), ('type', ' three'), ('redo',), ('undo',), ('undo',)],)", "([('type', 'xy'), ('left', 1), ('backspace', 0), ('delete', 0), ('type', ''), ('undo',)],)",
            "([('type', 'abcdef'), ('left', 3), ('delete', 1), ('backspace', 1), ('right', 1), ('undo',), ('undo',), ('right', 1), ('redo',)],)",
            "([('type', 'a'), ('type', 'b'), ('type', 'c'), ('undo',), ('undo',), ('left', 5), ('type', 'Z'), ('redo',), ('undo',), ('undo',), ('undo',)],)", "([('type', 'abc'), ('left', 1), ('backspace', 9)],)"],
mutants=[("undo.append((before, (text, cur))); redo.clear()", "undo.append((before, (text, cur)))"), ("b, a = undo.pop(); redo.append((b, a)); text, cur = b", "b, a = undo.pop(); redo.append((b, a)); text = b[0]"),
         ("            if op[1]:\n                before = (text, cur)", "            if True:\n                before = (text, cur)"), ("d = min(op[1], cur)", "d = op[1]")]))

P.append(dict(id="vhard_052", entry="next_cron_datetime", prompt=r'''def next_cron_datetime(expr: str, start: str) -> str:
    """expr has five cron fields "minute hour day-of-month month day-of-week" (ranges 0-59, 0-23, 1-31, 1-12, 0-7 where both
    0 and 7 mean Sunday). Each field is a comma-separated list of items: "*", "a", "a-b", "*/k", "a-b/k" or "a/k" (from a
    to the field maximum in steps of k). A day qualifies if its month matches and: when both day fields are restricted
    (neither is exactly "*"), the day-of-month OR the day-of-week matches; otherwise both must match (an exact "*"
    matches everything). start is "YYYY-MM-DD HH:MM"; return the first matching minute strictly after start in the same
    format (a match always exists within ten years).
    >>> next_cron_datetime("30 9 * * 1-5", "2026-12-05 10:00")
    '2026-12-07 09:30'
    >>> next_cron_datetime("0 0 29 2 *", "2026-03-01 00:00")
    '2028-02-29 00:00'
    """
''', solution=r'''    from datetime import datetime, timedelta
    def parse(field, lo, hi):
        vals = set()
        for part in field.split(","):
            step = 1
            if "/" in part:
                part, st = part.split("/"); step = int(st)
            if part == "*":
                a, b = lo, hi
            elif "-" in part:
                a, b = map(int, part.split("-"))
            else:
                a = int(part); b = a if step == 1 else hi
            vals.update(range(a, b + 1, step))
        return vals
    mi, ho, dom, mon, dow = expr.split()
    M = sorted(parse(mi, 0, 59)); H = sorted(parse(ho, 0, 23)); D = parse(dom, 1, 31); MO = parse(mon, 1, 12)
    W = {d % 7 for d in parse(dow, 0, 7)}
    either = dom != "*" and dow != "*"
    t = datetime.strptime(start, "%Y-%m-%d %H:%M") + timedelta(minutes=1)
    day = t.date()
    for _ in range(366 * 10 + 1):
        if day.month in MO:
            dm = day.day in D; wm = day.isoweekday() % 7 in W
            if (dm or wm) if either else (dm and wm):
                for h in H:
                    for m in M:
                        cand = datetime(day.year, day.month, day.day, h, m)
                        if cand >= t:
                            return cand.strftime("%Y-%m-%d %H:%M")
        day += timedelta(days=1)
    return ""
''', tests=["('30 9 * * 1-5', '2026-12-05 10:00')", "('0 0 29 2 *', '2026-03-01 00:00')", "('* * * * *', '2026-12-31 23:59')", "('*/15 * * * *', '2026-01-01 00:00')",
            "('0 12 1,15 * 0', '2026-12-02 00:00')", "('0 12 1,15 * *', '2026-12-02 00:00')", "('5/20 8-10 * * 7', '2026-12-06 10:45')", "('0 0 31 4,6,9,11 *', '2026-01-01 00:00')",
            "('59 23 31 12 *', '2026-12-31 23:59')", "('0 9-17/4 * * 1-5/2', '2026-12-04 16:00')", "('30 2 */10 3 *', '2027-03-21 02:30')", "('0 0 13 * 5', '2026-11-27 00:00')", "('5/20 * * * *', '2026-01-01 00:06')"],
mutants=[("if (dm or wm) if either else (dm and wm):", "if dm and wm:"), ("W = {d % 7 for d in parse(dow, 0, 7)}", "W = parse(dow, 0, 7)"), ("if cand >= t:", "if cand > t:"),
         ("a = int(part); b = a if step == 1 else hi", "a = int(part); b = a")]))

P.append(dict(id="vhard_053", entry="count_good_strings", prompt=r'''def count_good_strings(n: int, s1: str, s2: str, evil: str) -> int:
    """Count lower-case strings x of length n with s1 <= x <= s2 (alphabetical order; s1 and s2 have length n) that do
    not contain evil as a substring, modulo 1_000_000_007. n <= 500 and len(evil) <= 50.
    >>> count_good_strings(2, "aa", "da", "b")
    51
    >>> count_good_strings(8, "leetcode", "leetgoes", "leet")
    0
    """
''', solution=r'''    MOD = 10 ** 9 + 7; m = len(evil)
    fail = [0] * m; k = 0
    for i in range(1, m):
        while k and evil[i] != evil[k]:
            k = fail[k - 1]
        if evil[i] == evil[k]:
            k += 1
        fail[i] = k
    trans = [[0] * 26 for _ in range(m)]
    for st in range(m):
        for c in range(26):
            ch = chr(97 + c); s = st
            while s and evil[s] != ch:
                s = fail[s - 1]
            trans[st][c] = s + 1 if evil[s] == ch else 0
    cur = {(0, True, True): 1}
    for i in range(n):
        nxt = {}
        for (st, lo, hi), cnt in cur.items():
            a = ord(s1[i]) if lo else 97; b = ord(s2[i]) if hi else 122
            for o in range(a, b + 1):
                ns = trans[st][o - 97]
                if ns == m:
                    continue
                key = (ns, lo and o == a, hi and o == b)
                nxt[key] = (nxt.get(key, 0) + cnt) % MOD
        cur = nxt
    return sum(cur.values()) % MOD
''', tests=["(2, 'aa', 'da', 'b')", "(8, 'leetcode', 'leetgoes', 'leet')", "(2, 'gx', 'gz', 'x')", "(1, 'z', 'a', 'q')", "(3, 'aaa', 'zzz', 'abab')", "(5, 'aaaaa', 'zzzzz', 'aab')",
            "(6, 'abcdef', 'xyzxyz', 'aa')", "(40, 'a' * 40, 'z' * 40, 'ababc')", "(500, 'pzdanyao' * 62 + 'pzda', 'wgpmtywi' * 62 + 'wgpm', 'dmcyfqwxtpbbqqabhnhdhdbsfnzb')"],
time_mult=3,
mutants=[("        while k and evil[i] != evil[k]:\n            k = fail[k - 1]\n", ""), ("key = (ns, lo and o == a, hi and o == b)", "key = (ns, lo and o == b, hi and o == b)"),
         ("trans[st][c] = s + 1 if evil[s] == ch else 0", "trans[st][c] = st + 1 if evil[st] == ch else 0")]))

P.append(dict(id="vhard_054", entry="music_playlists", prompt=r'''def music_playlists(n: int, goal: int, k: int) -> int:
    """Count playlists of goal songs drawn from n different songs (0 <= k < n <= goal <= 100) in which every song is played
    at least once and a song can be played again only after k other songs have been played since its previous play.
    Return the count modulo 1_000_000_007.
    >>> music_playlists(3, 3, 1)
    6
    >>> music_playlists(2, 3, 0)
    6
    >>> music_playlists(2, 3, 1)
    2
    """
''', solution=r'''    MOD = 10 ** 9 + 7
    dp = [[0] * (n + 1) for _ in range(goal + 1)]; dp[0][0] = 1
    for i in range(1, goal + 1):
        for j in range(1, n + 1):
            dp[i][j] = (dp[i - 1][j - 1] * (n - j + 1) + dp[i - 1][j] * max(j - k, 0)) % MOD
    return dp[goal][n]
''', tests=["(3, 3, 1)", "(2, 3, 0)", "(2, 3, 1)", "(1, 1, 0)", "(1, 5, 0)", "(4, 6, 2)", "(10, 25, 3)", "(16, 50, 10)", "(100, 100, 99)", "(50, 100, 7)"],
mutants=[("dp[i - 1][j] * max(j - k, 0)", "dp[i - 1][j] * (j - k)"), ("dp[i - 1][j - 1] * (n - j + 1)", "dp[i - 1][j - 1] * (n - j)")]))

P.append(dict(id="vhard_055", entry="min_ops_increasing", prompt=r'''from typing import List


def min_ops_increasing(arr1: List[int], arr2: List[int]) -> int:
    """In one operation you may replace any element of arr1 by any element of arr2 (elements of arr2 can be used any number
    of times). Return the fewest operations that make arr1 strictly increasing, or -1 if impossible.
    >>> min_ops_increasing([1, 5, 3, 6, 7], [1, 3, 2, 4])
    1
    >>> min_ops_increasing([1, 5, 3, 6, 7], [4, 3, 1])
    2
    >>> min_ops_increasing([1, 5, 3, 6, 7], [1, 6, 3, 3])
    -1
    """
''', solution=r'''    from bisect import bisect_right
    b = sorted(set(arr2)); dp = {float("-inf"): 0}
    for x in arr1:
        nd = {}
        for prev, ops in dp.items():
            if x > prev and ops < nd.get(x, float("inf")):
                nd[x] = ops
            j = bisect_right(b, prev)
            if j < len(b) and ops + 1 < nd.get(b[j], float("inf")):
                nd[b[j]] = ops + 1
        if not nd:
            return -1
        dp = nd
    return min(dp.values())
''', tests=["([1, 5, 3, 6, 7], [1, 3, 2, 4])", "([1, 5, 3, 6, 7], [4, 3, 1])", "([1, 5, 3, 6, 7], [1, 6, 3, 3])", "([5], [])", "([3, 3], [])", "([3, 3], [3])", "([3, 3], [4])",
            "([0, 11, 6, 1, 4, 3], [5, 4, 11, 10, 1, 0])", "([7, 6, 3, 0, 3], [9])", "([(i * 37) % 23 for i in range(40)], [(i * 13) % 50 for i in range(40)])"],
mutants=[("j = bisect_right(b, prev)", "j = __import__('bisect').bisect_left(b, prev)"), ("if x > prev and ops < nd.get(x, float(\"inf\")):", "if x >= prev and ops < nd.get(x, float(\"inf\")):"),
         ("            if j < len(b) and ops + 1 < nd.get(b[j], float(\"inf\")):", "            if x <= prev and j < len(b) and ops + 1 < nd.get(b[j], float(\"inf\")):")]))

P.append(dict(id="vhard_056", entry="largest_factor_component", prompt=r'''from typing import List


def largest_factor_component(nums: List[int]) -> int:
    """nums holds distinct integers between 1 and 100_000 (up to 20_000 of them). Join two numbers when they share a
    common factor greater than 1; return the size of the largest connected group (a lone number is a group of 1).
    Comparing every pair is too slow.
    >>> largest_factor_component([4, 6, 15, 35])
    4
    >>> largest_factor_component([20, 50, 9, 63])
    2
    """
''', solution=r'''    from collections import Counter
    M = max(nums); spf = list(range(M + 1))
    for i in range(2, int(M ** 0.5) + 1):
        if spf[i] == i:
            for j in range(i * i, M + 1, i):
                if spf[j] == j:
                    spf[j] = i
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for x in nums:
        y = x; find(x)
        while y > 1:
            p = spf[y]; parent[find(x)] = find(-p)
            while y % p == 0:
                y //= p
    return max(Counter(find(x) for x in nums).values())
''', tests=["([4, 6, 15, 35],)", "([20, 50, 9, 63],)", "([2, 3, 6, 7, 4, 12, 21, 39],)", "([1],)", "([1, 2, 3, 5, 7],)", "([49, 14, 9, 25, 15],)", "([99991, 2 * 99991 // 2, 7, 49],)",
            "([97 * 89, 97 * 83, 89 * 2, 83 * 3, 5],)", "import random\nrandom.seed(141)\nargs = (random.sample(range(1, 100001), 20000),)",
            "args = ([p for p in range(2, 30000) if all(p % q for q in range(2, int(p ** 0.5) + 1))][:3000] + [2 * 3 * 5 * 7 * 11],)"],
time_mult=2,
mutants=[("for i in range(2, int(M ** 0.5) + 1):", "for i in range(2, int(M ** 0.5)):"), ("            while y % p == 0:\n                y //= p", "            y = 1"),
         ("p = spf[y]; parent[find(x)] = find(-p)", "p = spf[y]; parent[find(-p)] = find(-p)")]))

P.append(dict(id="vhard_057", entry="super_egg_drop", prompt=r'''def super_egg_drop(k: int, n: int) -> int:
    """With k identical eggs (1 <= k <= 100) and a building of n floors (0 <= n <= 10**9), there is an unknown floor f
    (0 <= f <= n) such that an egg dropped from above f breaks and from f or below survives; a surviving egg can be
    reused. Return the minimum number of drops that determines f with certainty in the worst case.
    >>> super_egg_drop(1, 2)
    2
    >>> super_egg_drop(2, 6)
    3
    >>> super_egg_drop(3, 14)
    4
    """
''', solution=r'''    f = [0] * (k + 1); moves = 0
    while f[k] < n:
        moves += 1
        for e in range(k, 0, -1):
            f[e] = f[e] + f[e - 1] + 1
    return moves
''', tests=["(1, 2)", "(2, 6)", "(3, 14)", "(1, 0)", "(5, 1)", "(1, 1000)", "(2, 100)", "(2, 10000)", "(3, 10000)", "(100, 10 ** 9)", "(4, 5000)", "(7, 123456789)"],
mutants=[("for e in range(k, 0, -1):", "for e in range(1, k + 1):"), ("f[e] = f[e] + f[e - 1] + 1", "f[e] = f[e] + f[e - 1]"), ("while f[k] < n:", "while f[k] <= n:")]))

P.append(dict(id="vhard_058", entry="merge_stones_cost", prompt=r'''from typing import List


def merge_stones_cost(stones: List[int], k: int) -> int:
    """Piles of stones stand in a row. A move merges exactly k (>= 2) consecutive piles into one, costing the total number
    of stones in them. Return the minimum total cost to end with a single pile, or -1 if that is impossible (one pile
    costs 0).
    >>> merge_stones_cost([3, 2, 4, 1], 2)
    20
    >>> merge_stones_cost([3, 2, 4, 1], 3)
    -1
    >>> merge_stones_cost([3, 5, 1, 2, 6], 3)
    25
    """
''', solution=r'''    n = len(stones)
    if (n - 1) % (k - 1):
        return -1
    pre = [0]
    for x in stones:
        pre.append(pre[-1] + x)
    dp = [[0] * n for _ in range(n)]
    for length in range(k, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            dp[i][j] = min(dp[i][m] + dp[m + 1][j] for m in range(i, j, k - 1))
            if (length - 1) % (k - 1) == 0:
                dp[i][j] += pre[j + 1] - pre[i]
    return dp[0][n - 1]
''', tests=["([3, 2, 4, 1], 2)", "([3, 2, 4, 1], 3)", "([3, 5, 1, 2, 6], 3)", "([7], 3)", "([1, 1], 2)", "([1, 2, 3, 4, 5, 6, 7], 4)", "([6, 4, 4, 6], 2)",
            "([(i * 7) % 11 + 1 for i in range(25)], 3)", "([(i * 13) % 17 + 1 for i in range(30)], 2)", "([95, 54, 31, 48, 44, 96, 99, 20, 51, 54, 18, 85, 25, 84, 91, 48, 40, 72, 22], 2)"],
time_mult=2,
mutants=[("            if (length - 1) % (k - 1) == 0:\n                dp[i][j] += pre[j + 1] - pre[i]", "            dp[i][j] += pre[j + 1] - pre[i]"),
         ("    if (n - 1) % (k - 1):\n        return -1\n", "")]))

P.append(dict(id="vhard_059", entry="odd_even_jumps", prompt=r'''from typing import List


def odd_even_jumps(arr: List[int]) -> int:
    """From index i you make jumps 1, 2, 3, ...: on odd-numbered jumps go to the index j > i with the smallest arr[j] >=
    arr[i] (the smallest such j on ties); on even-numbered jumps go to the index j > i with the largest arr[j] <= arr[i]
    (smallest j on ties). If no such j exists you are stuck. A start index is good if you can reach the last index (the
    last index itself is good). Return the number of good start indices of the non-empty arr (len up to 20_000;
    quadratic scans are too slow).
    >>> odd_even_jumps([10, 13, 12, 14, 15])
    2
    >>> odd_even_jumps([2, 3, 1, 1, 4])
    3
    """
''', solution=r'''    n = len(arr)
    def next_idx(order):
        res = [None] * n; st = []
        for i in order:
            while st and st[-1] < i:
                res[st.pop()] = i
            st.append(i)
        return res
    up = next_idx(sorted(range(n), key=lambda i: (arr[i], i)))
    down = next_idx(sorted(range(n), key=lambda i: (-arr[i], i)))
    odd = [False] * n; even = [False] * n; odd[n - 1] = even[n - 1] = True
    for i in range(n - 2, -1, -1):
        if up[i] is not None:
            odd[i] = even[up[i]]
        if down[i] is not None:
            even[i] = odd[down[i]]
    return sum(odd)
''', tests=["([10, 13, 12, 14, 15],)", "([2, 3, 1, 1, 4],)", "([5, 1, 3, 4, 2],)", "([7],)", "([1, 1, 1, 1],)", "([5, 4, 3, 2, 1],)", "([1, 2, 3, 2, 1, 4, 4, 5],)",
            "import random\nrandom.seed(151)\nargs = ([random.randint(0, 100) for _ in range(20000)],)", "import random\nrandom.seed(152)\nargs = ([random.randint(0, 10 ** 6) for _ in range(20000)],)"],
time_mult=2,
mutants=[("down = next_idx(sorted(range(n), key=lambda i: (-arr[i], i)))", "down = next_idx(sorted(range(n), key=lambda i: (-arr[i], -i)))"), ("odd[i] = even[up[i]]", "odd[i] = odd[up[i]]"),
         ("up = next_idx(sorted(range(n), key=lambda i: (arr[i], i)))", "up = next_idx(sorted(range(n), key=lambda i: (arr[i], -i)))")]))

P.append(dict(id="vhard_060", entry="tallest_billboard", prompt=r'''from typing import List


def tallest_billboard(rods: List[int]) -> int:
    """Weld some of the rods (at most 20, total length at most 5000) into two supports of equal total length (each rod used
    at most once, unused rods allowed). Return the largest possible support length, or 0 if only empty supports work.
    >>> tallest_billboard([1, 2, 3, 6])
    6
    >>> tallest_billboard([1, 2])
    0
    """
''', solution=r'''    dp = {0: 0}
    for r in rods:
        nd = dict(dp)
        for d, t in dp.items():
            nd[d + r] = max(nd.get(d + r, 0), t + r)
            nd[abs(d - r)] = max(nd.get(abs(d - r), 0), max(t, t - d + r))
        dp = nd
    return dp[0]
''', tests=["([1, 2, 3, 6],)", "([1, 2],)", "([],)", "([1, 2, 3, 4, 5, 6],)", "([5, 5],)", "([1, 1, 1, 1, 1, 1, 1, 1],)", "([102, 101, 100, 99, 98, 97, 3, 2, 1],)",
            "([61, 45, 43, 54, 40, 53, 55, 47, 51, 59, 42],)", "([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 1000, 999, 1, 2, 3],)"],
mutants=[("nd[abs(d - r)] = max(nd.get(abs(d - r), 0), max(t, t - d + r))", "nd[abs(d - r)] = max(nd.get(abs(d - r), 0), t + r)"), ("nd = dict(dp)", "nd = {}")]))

P.append(dict(id="vhard_061", entry="profitable_schemes", prompt=r'''from typing import List


def profitable_schemes(n: int, min_profit: int, group: List[int], profit: List[int]) -> int:
    """Crime i needs group[i] members and yields profit[i]; a member can take part in at most one crime. Count the subsets
    of crimes (the empty set included) that use at most n members in total and yield at least min_profit, modulo
    1_000_000_007 (n, min_profit <= 100; at most 100 crimes).
    >>> profitable_schemes(5, 3, [2, 2], [2, 3])
    2
    >>> profitable_schemes(10, 5, [2, 3, 5], [6, 7, 8])
    7
    """
''', solution=r'''    MOD = 10 ** 9 + 7; P_ = min_profit
    dp = [[0] * (P_ + 1) for _ in range(n + 1)]
    for m in range(n + 1):
        dp[m][0] = 1
    for g, p in zip(group, profit):
        for m in range(n, g - 1, -1):
            for q in range(P_, -1, -1):
                dp[m][q] = (dp[m][q] + dp[m - g][max(0, q - p)]) % MOD
    return dp[n][P_]
''', tests=["(5, 3, [2, 2], [2, 3])", "(10, 5, [2, 3, 5], [6, 7, 8])", "(1, 0, [], [])", "(1, 1, [], [])", "(1, 1, [2], [5])", "(64, 0, [80, 40], [88, 88])",
            "(100, 100, [(i % 10) + 1 for i in range(100)], [(i * 7) % 11 for i in range(100)])", "(30, 20, [(i * 3) % 7 + 1 for i in range(40)], [(i * 5) % 9 for i in range(40)])"],
time_mult=3,
mutants=[("for m in range(n, g - 1, -1):", "for m in range(g, n + 1):"), ("dp[m][q] = (dp[m][q] + dp[m - g][max(0, q - p)]) % MOD", "dp[m][q] = (dp[m][q] + dp[m - g][q - p if q >= p else q]) % MOD")]))

P.append(dict(id="vhard_062", entry="distinct_subsequences_count", prompt=r'''def distinct_subsequences_count(s: str) -> int:
    """Number of different non-empty strings that are subsequences of s, modulo 1_000_000_007 (len(s) up to 200_000).
    >>> distinct_subsequences_count("abc")
    7
    >>> distinct_subsequences_count("aba")
    6
    >>> distinct_subsequences_count("aaa")
    3
    """
''', solution=r'''    MOD = 10 ** 9 + 7; total = 1; last = {}
    for ch in s:
        new_total = (total * 2 - last.get(ch, 0)) % MOD
        last[ch] = total
        total = new_total
    return (total - 1) % MOD
''', tests=["('abc',)", "('aba',)", "('aaa',)", "('',)", "('z',)", "('abab',)", "('leetcode',)", "('abcdefghijklmnopqrstuvwxyz' * 3,)",
            "import random\nrandom.seed(161)\nargs = (''.join(random.choice('abc') for _ in range(200000)),)"],
mutants=[("last[ch] = total", "last[ch] = new_total"), ("return (total - 1) % MOD", "return total % MOD"), ("new_total = (total * 2 - last.get(ch, 0)) % MOD", "new_total = (total * 2 - last.get(ch, 0) - 1) % MOD")]))

P.append(dict(id="vhard_063", entry="cherry_pickup", prompt=r'''from typing import List


def cherry_pickup(grid: List[List[int]]) -> int:
    """grid is n x n (n <= 50) with 1 for a cherry, 0 for empty and -1 for a thorn; the top-left cell is not a thorn. Walk
    from the top-left to the bottom-right moving only right or down, then back to the top-left moving only left or up,
    never entering a thorn, and pick up every cherry you pass (each cherry once). Return the most cherries you can
    collect, or 0 if the bottom-right cannot be reached.
    >>> cherry_pickup([[0, 1, -1], [1, 0, -1], [1, 1, 1]])
    5
    >>> cherry_pickup([[1, 1, -1], [1, -1, 1], [-1, 1, 1]])
    0
    """
''', solution=r'''    n = len(grid); NEG = float("-inf")
    dp = [[NEG] * n for _ in range(n)]; dp[0][0] = grid[0][0]
    for t in range(1, 2 * n - 1):
        nd = [[NEG] * n for _ in range(n)]
        for r1 in range(max(0, t - n + 1), min(n - 1, t) + 1):
            c1 = t - r1
            if grid[r1][c1] == -1:
                continue
            for r2 in range(max(0, t - n + 1), min(n - 1, t) + 1):
                c2 = t - r2
                if grid[r2][c2] == -1:
                    continue
                best = max(dp[r1][r2], dp[r1 - 1][r2] if r1 else NEG, dp[r1][r2 - 1] if r2 else NEG, dp[r1 - 1][r2 - 1] if r1 and r2 else NEG)
                if best == NEG:
                    continue
                nd[r1][r2] = best + grid[r1][c1] + (grid[r2][c2] if r1 != r2 else 0)
        dp = nd
    return max(0, dp[n - 1][n - 1])
''', tests=["([[0, 1, -1], [1, 0, -1], [1, 1, 1]],)", "([[1, 1, -1], [1, -1, 1], [-1, 1, 1]],)", "([[1]],)", "([[0]],)", "([[1, 1], [1, 1]],)",
            "([[1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 1], [1, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1, 1]],)",
            "([[(r * 3 + c * 5) % 7 % 2 if (r * c) % 11 != 5 else -1 for c in range(12)] for r in range(12)],)", "([[0, -1], [-1, 0]],)"],
mutants=[("nd[r1][r2] = best + grid[r1][c1] + (grid[r2][c2] if r1 != r2 else 0)", "nd[r1][r2] = best + grid[r1][c1] + grid[r2][c2]"), ("return max(0, dp[n - 1][n - 1])", "return dp[n - 1][n - 1]"),
         ("best = max(dp[r1][r2], dp[r1 - 1][r2] if r1 else NEG, dp[r1][r2 - 1] if r2 else NEG, dp[r1 - 1][r2 - 1] if r1 and r2 else NEG)", "best = max(dp[r1][r2], dp[r1 - 1][r2 - 1] if r1 and r2 else NEG)")]))

P.append(dict(id="vhard_064", entry="min_difficulty_schedule", prompt=r'''from typing import List


def min_difficulty_schedule(jobs: List[int], d: int) -> int:
    """Jobs must be done in the given order over exactly d days, at least one job per day. A day's difficulty is the
    largest difficulty among its jobs; the schedule's difficulty is the sum over days. Return the minimum, or -1 if
    there are fewer jobs than days.
    >>> min_difficulty_schedule([6, 5, 4, 3, 2, 1], 2)
    7
    >>> min_difficulty_schedule([9, 9, 9], 4)
    -1
    """
''', solution=r'''    n = len(jobs)
    if n < d:
        return -1
    INF = float("inf"); dp = [INF] * (n + 1); dp[0] = 0
    for day in range(1, d + 1):
        nd = [INF] * (n + 1)
        for i in range(day, n + 1):
            mx = 0
            for j in range(i, day - 1, -1):
                mx = max(mx, jobs[j - 1])
                if dp[j - 1] + mx < nd[i]:
                    nd[i] = dp[j - 1] + mx
        dp = nd
    return dp[n]
''', tests=["([6, 5, 4, 3, 2, 1], 2)", "([9, 9, 9], 4)", "([1, 1, 1], 3)", "([7, 1, 7, 1, 7, 1], 3)", "([11, 111, 22, 222, 33, 333, 44, 444], 6)", "([5], 1)",
            "([(i * 37) % 101 for i in range(120)], 9)", "([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9], 5)"],
time_mult=2,
mutants=[("for j in range(i, day - 1, -1):", "for j in range(i, max(day - 1, i - 2), -1):"), ("    if n < d:\n        return -1\n", ""), ("mx = max(mx, jobs[j - 1])", "mx = jobs[j - 1]")]))

P.append(dict(id="vhard_065", entry="matrix_rank_transform", prompt=r'''from typing import List


def matrix_rank_transform(matrix: List[List[int]]) -> List[List[int]]:
    """Replace every element by its rank: ranks are positive integers; within any single row or column, smaller elements
    get smaller ranks, larger get larger, and equal elements get equal ranks; subject to that, every rank is as small as
    possible. Return the matrix of ranks.
    >>> matrix_rank_transform([[1, 2], [3, 4]])
    [[1, 2], [2, 3]]
    >>> matrix_rank_transform([[20, -21, 14], [-19, 4, 19], [22, -47, 24], [-19, 4, 19]])
    [[4, 2, 3], [1, 3, 4], [5, 1, 6], [1, 3, 4]]
    """
''', solution=r'''    from collections import defaultdict
    R, C = len(matrix), len(matrix[0])
    groups = defaultdict(list)
    for r in range(R):
        for c in range(C):
            groups[matrix[r][c]].append((r, c))
    row_max = [0] * R; col_max = [0] * C; ans = [[0] * C for _ in range(R)]
    for v in sorted(groups):
        cells = groups[v]; parent = {}
        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for r, c in cells:
            parent[find(("r", r))] = find(("c", c))
        best = {}
        for r, c in cells:
            root = find(("r", r)); best[root] = max(best.get(root, 0), row_max[r], col_max[c])
        for r, c in cells:
            ans[r][c] = best[find(("r", r))] + 1
        for r, c in cells:
            row_max[r] = max(row_max[r], ans[r][c]); col_max[c] = max(col_max[c], ans[r][c])
    return ans
''', tests=["([[1, 2], [3, 4]],)", "([[20, -21, 14], [-19, 4, 19], [22, -47, 24], [-19, 4, 19]],)", "([[7, 7], [7, 7]],)", "([[5]],)", "([[7, 3, 6], [1, 4, 5], [9, 8, 2]],)",
            "([[1, 1, 2], [2, 1, 1], [1, 2, 1]],)", "([[(r * 7 + c * 3) % 5 for c in range(6)] for r in range(5)],)", "([[-37, -50, -3, 44], [-37, 46, 13, -32], [47, -42, -3, -40], [-17, -22, -39, 24]],)"],
mutants=[("            parent[find((\"r\", r))] = find((\"c\", c))", "            find((\"r\", r)); find((\"c\", c))"), ("best[root] = max(best.get(root, 0), row_max[r], col_max[c])", "best[root] = max(best.get(root, 0), row_max[r])"),
         ("ans[r][c] = best[find((\"r\", r))] + 1", "ans[r][c] = max(row_max[r], col_max[c]) + 1")]))

P.append(dict(id="vhard_066", entry="paths_divisible_by_k", prompt=r'''from typing import List


def paths_divisible_by_k(grid: List[List[int]], k: int) -> int:
    """Count the paths from the top-left to the bottom-right cell moving only right or down whose sum of cell values
    (non-negative) is divisible by k (1 <= k <= 50), modulo 1_000_000_007. The grid has at most 50_000 cells.
    >>> paths_divisible_by_k([[5, 2, 4], [3, 0, 5], [0, 7, 2]], 3)
    2
    >>> paths_divisible_by_k([[7, 3, 4, 9], [2, 3, 6, 2], [2, 3, 7, 0]], 1)
    10
    """
''', solution=r'''    R, C = len(grid), len(grid[0]); MOD = 10 ** 9 + 7
    prev = None
    for r in range(R):
        cur = [[0] * k for _ in range(C)]
        for c in range(C):
            v = grid[r][c] % k; row = cur[c]
            if r == 0 and c == 0:
                row[v] = 1
                continue
            up = prev[c] if r else None; left = cur[c - 1] if c else None
            for s in range(k):
                t = (up[s] if up else 0) + (left[s] if left else 0)
                if t:
                    row[(s + v) % k] = t % MOD
        prev = cur
    return prev[C - 1][0]
''', tests=["([[5, 2, 4], [3, 0, 5], [0, 7, 2]], 3)", "([[7, 3, 4, 9], [2, 3, 6, 2], [2, 3, 7, 0]], 1)", "([[0, 0]], 5)", "([[4]], 2)", "([[3]], 2)",
            "([[1] * 100 for _ in range(100)], 1)", "([[(r * 31 + c * 17) % 100 for c in range(40)] for r in range(30)], 7)", "([[(r + c) % 3 for c in range(200)] for r in range(250)], 50)"],
time_mult=3,
mutants=[("row[(s + v) % k] = t % MOD", "row[(s + v) % k] = t"), ("t = (up[s] if up else 0) + (left[s] if left else 0)", "t = (up[s] if up else 0) or (left[s] if left else 0)"), ("return prev[C - 1][0]", "return sum(prev[C - 1]) % MOD")]))

P.append(dict(id="vhard_067", entry="max_students_exam", prompt=r'''from typing import List


def max_students_exam(seats: List[str]) -> int:
    """seats rows (at most 8 rows of at most 8 seats) use '.' for a usable seat and '#' for a broken one. A student can
    copy from students sitting directly left or right, or diagonally in front-left or front-right (the row above). Place
    the most students on usable seats so that nobody can copy from anybody; return that number.
    >>> max_students_exam(["#.##.#", ".####.", "#.##.#"])
    4
    """
''', solution=r'''    R, C = len(seats), len(seats[0])
    valid = [sum(1 << c for c in range(C) if seats[r][c] == ".") for r in range(R)]
    dp = {0: 0}
    for r in range(R):
        nd = {}
        for mask in range(1 << C):
            if mask & ~valid[r] or mask & (mask >> 1):
                continue
            cnt = bin(mask).count("1")
            for pm, v in dp.items():
                if mask & (pm >> 1) or mask & (pm << 1):
                    continue
                if v + cnt > nd.get(mask, -1):
                    nd[mask] = v + cnt
        dp = nd
    return max(dp.values())
''', tests=["(['#.##.#', '.####.', '#.##.#'],)", "(['.#', '##', '#.', '##', '.#'],)", "(['#...#', '.#.#.', '..#..', '.#.#.', '#...#'],)", "(['#'],)", "(['.'],)", "(['........'] * 8,)",
            "(['.#.#.#.#', '#.#.#.#.', '........', '##....##', '.#....#.', '........'],)"],
time_mult=3,
mutants=[("if mask & ~valid[r] or mask & (mask >> 1):", "if mask & ~valid[r]:"), ("if mask & (pm >> 1) or mask & (pm << 1):", "if mask & (pm >> 1):")]))

P.append(dict(id="vhard_068", entry="min_insertions_subsequence", prompt=r'''from typing import List


def min_insertions_subsequence(target: List[int], arr: List[int]) -> int:
    """target holds distinct integers; arr may repeat values. Return the fewest insertions of integers (anywhere in arr)
    needed so that target becomes a subsequence of arr. Both lists can have 100_000 elements, so quadratic methods are
    too slow.
    >>> min_insertions_subsequence([5, 1, 3], [9, 4, 2, 3, 4])
    2
    >>> min_insertions_subsequence([6, 4, 8, 1, 3, 2], [4, 7, 6, 2, 3, 8, 6, 1])
    3
    """
''', solution=r'''    from bisect import bisect_left
    pos = {v: i for i, v in enumerate(target)}; tails = []
    for x in arr:
        if x in pos:
            i = bisect_left(tails, pos[x])
            if i == len(tails):
                tails.append(pos[x])
            else:
                tails[i] = pos[x]
    return len(target) - len(tails)
''', tests=["([5, 1, 3], [9, 4, 2, 3, 4])", "([6, 4, 8, 1, 3, 2], [4, 7, 6, 2, 3, 8, 6, 1])", "([1], [])", "([1, 2], [2, 2, 2])", "([1, 2, 3], [1, 1, 2, 2, 3, 3])",
            "([1, 2, 3], [3, 2, 1])", "import random\nrandom.seed(171)\nt = random.sample(range(10 ** 6), 100000)\nargs = (t, [random.choice(t) for _ in range(100000)])"],
time_mult=2,
mutants=[("i = bisect_left(tails, pos[x])", "i = __import__('bisect').bisect_right(tails, pos[x])"), ("return len(target) - len(tails)", "return len(arr) - len(tails)")]))

P.append(dict(id="vhard_069", entry="min_time_finish_jobs", prompt=r'''from typing import List


def min_time_finish_jobs(jobs: List[int], k: int) -> int:
    """Assign each job (at most 12, positive durations) to one of k workers (1 <= k <= 12); a worker's time is the sum of
    its jobs. Return the smallest possible maximum worker time.
    >>> min_time_finish_jobs([3, 2, 3], 3)
    3
    >>> min_time_finish_jobs([1, 2, 4, 7, 8], 2)
    11
    """
''', solution=r'''    jobs = sorted(jobs, reverse=True); best = [sum(jobs)]; loads = [0] * k
    def dfs(i, cur_max):
        if cur_max >= best[0]:
            return
        if i == len(jobs):
            best[0] = cur_max
            return
        seen = set()
        for w in range(k):
            if loads[w] in seen:
                continue
            seen.add(loads[w])
            loads[w] += jobs[i]; dfs(i + 1, max(cur_max, loads[w])); loads[w] -= jobs[i]
    dfs(0, 0)
    return best[0]
''', tests=["([3, 2, 3], 3)", "([1, 2, 4, 7, 8], 2)", "([], 2)", "([5], 3)", "([5, 5, 5, 5], 1)", "([5, 5, 5, 5], 4)", "([6, 5, 4, 3, 2, 1], 3)",
            "([254, 256, 256, 254, 251, 256, 254, 253, 255, 251, 251, 255], 10)", "([46, 13, 54, 51, 38, 49, 54, 67, 26, 78, 33, 20], 4)", "([12, 13, 14, 17, 25, 33, 7, 9, 11, 16, 22, 2], 5)"],
time_mult=3,
mutants=[("loads[w] += jobs[i]; dfs(i + 1, max(cur_max, loads[w])); loads[w] -= jobs[i]", "loads[w] += jobs[i]; dfs(i + 1, loads[w]); loads[w] -= jobs[i]"),
         ("        if i == len(jobs):\n            best[0] = cur_max\n            return", "        if i == len(jobs):\n            best[0] = cur_max + 1\n            return")]))

P.append(dict(id="vhard_070", entry="max_value_events_k", prompt=r'''from typing import List, Tuple


def max_value_events_k(events: List[Tuple[int, int, int]], k: int) -> int:
    """Event i runs from day start to day end inclusive and is worth value if attended in full. You can attend at most k
    events and never two that share a day. Return the largest total value (k * len(events) <= 1_000_000).
    >>> max_value_events_k([(1, 2, 4), (3, 4, 3), (2, 3, 1)], 2)
    7
    >>> max_value_events_k([(1, 2, 4), (3, 4, 3), (2, 3, 10)], 2)
    10
    """
''', solution=r'''    from bisect import bisect_right
    ev = sorted(events, key=lambda e: e[1]); ends = [e[1] for e in ev]; n = len(ev)
    dp = [[0] * (n + 1) for _ in range(k + 1)]
    for j in range(1, k + 1):
        for i in range(1, n + 1):
            s, e, v = ev[i - 1]
            p = bisect_right(ends, s - 1, 0, i - 1)
            dp[j][i] = max(dp[j][i - 1], dp[j - 1][p] + v)
    return dp[k][n]
''', tests=["([(1, 2, 4), (3, 4, 3), (2, 3, 1)], 2)", "([(1, 2, 4), (3, 4, 3), (2, 3, 10)], 2)", "([(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4)], 3)", "([], 3)", "([(1, 5, 7)], 1)",
            "([(1, 3, 4), (3, 5, 4), (5, 7, 4)], 3)", "([(1, 1, 1), (1, 1, 5), (1, 1, 3)], 2)", "([(i, i + (i * 7) % 5, (i * 13) % 17 + 1) for i in range(1, 200)], 15)",
            "import random\nrandom.seed(181)\nev = []\nfor _ in range(5000):\n    s = random.randint(1, 10 ** 9 - 1000)\n    ev.append((s, s + random.randint(0, 999), random.randint(1, 10 ** 6)))\nargs = (ev, 200)"],
time_mult=4,
mutants=[("p = bisect_right(ends, s - 1, 0, i - 1)", "p = bisect_right(ends, s, 0, i - 1)"), ("dp[j][i] = max(dp[j][i - 1], dp[j - 1][p] + v)", "dp[j][i] = max(dp[j][i - 1], dp[j][p] + v)")]))

P.append(dict(id="vhard_071", entry="subtree_diameter_counts", prompt=r'''from typing import List, Tuple


def subtree_diameter_counts(n: int, edges: List[Tuple[int, int]]) -> List[int]:
    """edges form a tree on nodes 0..n-1 (2 <= n <= 12). For each d = 1..n-1, count the subtrees (connected sets of at
    least two nodes) whose largest distance between two of their nodes, in edges, is exactly d. Return the n-1 counts.
    >>> subtree_diameter_counts(4, [(0, 1), (1, 2), (1, 3)])
    [3, 4, 0]
    >>> subtree_diameter_counts(2, [(0, 1)])
    [1]
    """
''', solution=r'''    INF = 99; dist = [[INF] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0
    for u, v in edges:
        dist[u][v] = dist[v][u] = 1
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]
    res = [0] * (n - 1)
    for mask in range(1, 1 << n):
        nodes = [i for i in range(n) if mask >> i & 1]
        if len(nodes) < 2:
            continue
        e = sum(1 for u, v in edges if mask >> u & 1 and mask >> v & 1)
        if e != len(nodes) - 1:
            continue
        res[max(dist[a][b] for a in nodes for b in nodes) - 1] += 1
    return res
''', tests=["(4, [(0, 1), (1, 2), (1, 3)])", "(2, [(0, 1)])", "(3, [(0, 1), (1, 2)])", "(5, [(0, 1), (0, 2), (0, 3), (0, 4)])", "(6, [(i, i + 1) for i in range(5)])",
            "(8, [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5), (5, 6), (0, 7)])", "(12, [(i, (i - 1) // 2) for i in range(1, 12)])", "(12, [(0, i) for i in range(1, 6)] + [(5, i) for i in range(6, 12)])"],
time_mult=3,
mutants=[("if e != len(nodes) - 1:", "if e < 1:"), ("res[max(dist[a][b] for a in nodes for b in nodes) - 1] += 1", "res[max(dist[nodes[0]][b] for b in nodes) - 1] += 1")]))

P.append(dict(id="vhard_072", entry="paint_grid_ways", prompt=r'''def paint_grid_ways(m: int, n: int) -> int:
    """Count the ways to colour an m x n grid (1 <= m <= 5, 1 <= n <= 1000) with three colours so that no two cells sharing
    an edge have the same colour, modulo 1_000_000_007.
    >>> paint_grid_ways(1, 2)
    6
    >>> paint_grid_ways(5, 5)
    580986
    """
''', solution=r'''    from itertools import product
    MOD = 10 ** 9 + 7
    cols = [c for c in product(range(3), repeat=m) if all(c[i] != c[i + 1] for i in range(m - 1))]
    comp = [[j for j, d in enumerate(cols) if all(a != b for a, b in zip(c, d))] for c in cols]
    dp = [1] * len(cols)
    for _ in range(n - 1):
        nd = [0] * len(cols)
        for i, v in enumerate(dp):
            if v:
                for j in comp[i]:
                    nd[j] = (nd[j] + v) % MOD
        dp = nd
    return sum(dp) % MOD
''', tests=["(1, 1)", "(1, 2)", "(5, 5)", "(2, 1)", "(2, 2)", "(3, 7)", "(4, 100)", "(5, 1000)", "(1, 1000)"],
mutants=[("comp = [[j for j, d in enumerate(cols) if all(a != b for a, b in zip(c, d))] for c in cols]", "comp = [[j for j, d in enumerate(cols) if c[0] != d[0]] for c in cols]"),
         ("cols = [c for c in product(range(3), repeat=m) if all(c[i] != c[i + 1] for i in range(m - 1))]", "cols = [c for c in product(range(3), repeat=m)]")]))

P.append(dict(id="vhard_073", entry="min_obstacle_removal", prompt=r'''from typing import List


def min_obstacle_removal(grid: List[List[int]]) -> int:
    """grid cells are 0 (empty) or 1 (obstacle); the top-left and bottom-right cells are empty. Moving up, down, left or
    right, return the fewest obstacles that must be removed to walk from the top-left to the bottom-right cell (grids
    up to 300 x 300).
    >>> min_obstacle_removal([[0, 1, 1], [1, 1, 0], [1, 1, 0]])
    2
    >>> min_obstacle_removal([[0, 1, 0, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 1, 0]])
    0
    """
''', solution=r'''    from collections import deque
    R, C = len(grid), len(grid[0]); INF = float("inf")
    dist = [[INF] * C for _ in range(R)]; dist[0][0] = 0; dq = deque([(0, 0, 0)])
    while dq:
        d, r, c = dq.popleft()
        if d > dist[r][c]:
            continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                nd = d + grid[nr][nc]
                if nd < dist[nr][nc]:
                    dist[nr][nc] = nd
                    if grid[nr][nc]:
                        dq.append((nd, nr, nc))
                    else:
                        dq.appendleft((nd, nr, nc))
    return dist[R - 1][C - 1]
''', tests=["([[0, 1, 1], [1, 1, 0], [1, 1, 0]],)", "([[0, 1, 0, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 1, 0]],)", "([[0]],)", "([[0, 0]],)", "([[0, 1, 0]],)",
            "([[0, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 0]],)", "([[0, 1, 0, 0], [0, 1, 0, 1], [0, 1, 0, 1], [0, 0, 0, 1], [1, 1, 1, 0]],)", "([[0, 0, 0, 0, 0], [1, 1, 1, 1, 0], [0, 0, 0, 1, 0], [0, 1, 0, 1, 0], [0, 1, 0, 0, 0], [0, 1, 1, 1, 1], [0, 0, 0, 0, 0]],)",
            "import random\nrandom.seed(191)\ng = [[1 if random.random() < 0.45 else 0 for _ in range(300)] for _ in range(300)]\ng[0][0] = g[299][299] = 0\nargs = (g,)"],
time_mult=3,
mutants=[("nd = d + grid[nr][nc]", "nd = d + 1"), ("        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):\n            nr, nc = r + dr, c + dc\n            if 0 <= nr < R and 0 <= nc < C:\n                nd = d + grid[nr][nc]", "        for dr, dc in ((1, 0), (0, 1)):\n            nr, nc = r + dr, c + dc\n            if 0 <= nr < R and 0 <= nc < C:\n                nd = d + grid[nr][nc]")]))

P.append(dict(id="vhard_074", entry="count_pairs_xor_range", prompt=r'''from typing import List


def count_pairs_xor_range(nums: List[int], low: int, high: int) -> int:
    """Count index pairs i < j with low <= nums[i] XOR nums[j] <= high. nums has up to 20_000 values between 1 and
    20_000, and 1 <= low <= high <= 20_000; checking every pair is too slow.
    >>> count_pairs_xor_range([1, 4, 2, 7], 2, 6)
    6
    >>> count_pairs_xor_range([9, 8, 4, 2, 1], 5, 14)
    8
    """
''', solution=r'''    B = 15
    def count_less(limit):
        trie = [[0, 0, 0]]; total = 0
        for x in nums:
            node = 0
            for b in range(B, -1, -1):
                if node == -1:
                    break
                xb = x >> b & 1; ch = trie[node]
                if limit >> b & 1:
                    if ch[xb]:
                        total += trie[ch[xb]][2]
                    node = ch[xb ^ 1] or -1
                else:
                    node = ch[xb] or -1
            node = 0
            for b in range(B, -1, -1):
                xb = x >> b & 1
                if not trie[node][xb]:
                    trie.append([0, 0, 0]); trie[node][xb] = len(trie) - 1
                node = trie[node][xb]; trie[node][2] += 1
        return total
    return count_less(high + 1) - count_less(low)
''', tests=["([1, 4, 2, 7], 2, 6)", "([9, 8, 4, 2, 1], 5, 14)", "([5], 1, 20000)", "([3, 3, 3], 1, 1)", "([1, 2, 3], 1, 20000)", "([7, 7, 1], 6, 6)",
            "import random\nrandom.seed(201)\nargs = ([random.randint(1, 20000) for _ in range(20000)], 5000, 9000)", "import random\nrandom.seed(202)\nargs = ([random.randint(1, 50) for _ in range(20000)], 1, 3)"],
time_mult=3,
mutants=[("return count_less(high + 1) - count_less(low)", "return count_less(high) - count_less(low)"), ("total += trie[ch[xb]][2]", "total += trie[ch[xb ^ 1] or ch[xb]][2]"), ("node = ch[xb ^ 1] or -1", "node = ch[xb] or -1")]))

P.append(dict(id="vhard_075", entry="max_xor_with_limit", prompt=r'''from typing import List, Tuple


def max_xor_with_limit(nums: List[int], queries: List[Tuple[int, int]]) -> List[int]:
    """For each query (x, m) return the largest x XOR v over the values v in nums with v <= m, or -1 if there is none.
    Values are below 2**30; nums can have 50_000 values and there can be thousands of queries.
    >>> max_xor_with_limit([0, 1, 2, 3, 4], [(3, 1), (1, 3), (5, 6)])
    [3, 3, 7]
    >>> max_xor_with_limit([5, 2, 4, 6, 6, 3], [(12, 4), (8, 1), (6, 3)])
    [15, -1, 5]
    """
''', solution=r'''    vals = sorted(nums); order = sorted(range(len(queries)), key=lambda i: queries[i][1])
    trie = [[0, 0]]; res = [-1] * len(queries); j = 0
    for qi in order:
        x, m = queries[qi]
        while j < len(vals) and vals[j] <= m:
            node = 0
            for b in range(29, -1, -1):
                bit = vals[j] >> b & 1
                if not trie[node][bit]:
                    trie.append([0, 0]); trie[node][bit] = len(trie) - 1
                node = trie[node][bit]
            j += 1
        if j == 0:
            continue
        node = 0; v = 0
        for b in range(29, -1, -1):
            want = (x >> b & 1) ^ 1
            if trie[node][want]:
                v |= 1 << b; node = trie[node][want]
            else:
                node = trie[node][want ^ 1]
        res[qi] = v
    return res
''', tests=["([0, 1, 2, 3, 4], [(3, 1), (1, 3), (5, 6)])", "([5, 2, 4, 6, 6, 3], [(12, 4), (8, 1), (6, 3)])", "([], [(1, 5)])", "([7], [(7, 7), (7, 6), (0, 100)])",
            "([536870912, 0, 534710168, 330218644, 142254206], [(558240772, 1000000000), (307628050, 1000000000), (3319300, 1000000000), (2751604, 683297522), (214004, 404207941)])",
            "import random\nrandom.seed(211)\nnums = [random.randint(0, 2 ** 30 - 1) for _ in range(50000)]\nargs = (nums, [(random.randint(0, 2 ** 30 - 1), random.randint(0, 2 ** 30 - 1)) for _ in range(3000)])"],
time_mult=3,
mutants=[("while j < len(vals) and vals[j] <= m:", "while j < len(vals) and vals[j] < m:"), ("want = (x >> b & 1) ^ 1", "want = x >> b & 1"), ("order = sorted(range(len(queries)), key=lambda i: queries[i][1])", "order = list(range(len(queries)))")]))
