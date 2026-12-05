# EpodeCode hard 026-050 (2026-12-05). Original problems (classic ideas with their own specification); format: see build_codegen.py.
P = []

P.append(dict(id="hard_026", entry="decode_ways_star", prompt='''def decode_ways_star(s: str) -> int:
    """Letters A-Z are encoded as "1".."26". s is an encoded message where '*' stands for any digit 1-9. Return the number
    of ways to decode s (over all replacements of the stars) modulo 1_000_000_007. Codes may not have leading zeros
    ("06" is not a letter). The empty string has one decoding.
    >>> decode_ways_star("1*")
    18
    >>> decode_ways_star("2*")
    15
    """
''', solution='''    MOD = 10 ** 9 + 7
    def one(c):
        if c == "*":
            return 9
        return 0 if c == "0" else 1
    def two(a, b):
        if a == "*" and b == "*":
            return 15
        if a == "*":
            return 2 if b <= "6" else 1
        if b == "*":
            return 9 if a == "1" else 6 if a == "2" else 0
        return 1 if 10 <= int(a + b) <= 26 else 0
    p2, p1 = 1, 1
    for i, c in enumerate(s):
        cur = one(c) * p1
        if i > 0:
            cur += two(s[i - 1], c) * p2
        p2, p1 = p1, cur % MOD
    return p1
''', tests=["('1*',)", "('2*',)", "('*',)", "('**',)", "('',)", "('0',)", "('10',)", "('*0',)", "('*1*1*0',)", "('7*9*3*6*3*0*5*4*9*7*3*7*1*8*3*2*0*0*6*',)", "('3*7',)", "('*' * 200,)"],
mutants=[("if a == \"*\" and b == \"*\":\n            return 15", "if a == \"*\" and b == \"*\":\n            return 17"), ("return 2 if b <= \"6\" else 1", "return 2 if b < \"6\" else 1"),
         ("return 9 if a == \"1\" else 6 if a == \"2\" else 0", "return 9 if a == \"1\" else 7 if a == \"2\" else 0")]))

P.append(dict(id="hard_027", entry="grid_shortest_with_breaks", prompt='''from typing import List


def grid_shortest_with_breaks(grid: List[List[int]], k: int) -> int:
    """grid cells are 0 (free) or 1 (wall); the top-left and bottom-right cells are free. Moving up, down, left or right,
    find the fewest steps from the top-left to the bottom-right cell when you may pass through at most k walls. Return -1
    if impossible.
    >>> grid_shortest_with_breaks([[0, 0, 0], [1, 1, 0], [0, 0, 0], [0, 1, 1], [0, 0, 0]], 1)
    6
    >>> grid_shortest_with_breaks([[0, 1, 1], [1, 1, 1], [1, 0, 0]], 1)
    -1
    """
''', solution='''    from collections import deque
    R, C = len(grid), len(grid[0])
    if R == 1 and C == 1:
        return 0
    seen = {(0, 0, k)}; q = deque([(0, 0, k, 0)])
    while q:
        r, c, rem, d = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                nrem = rem - grid[nr][nc]
                if nrem >= 0 and (nr, nc, nrem) not in seen:
                    if (nr, nc) == (R - 1, C - 1):
                        return d + 1
                    seen.add((nr, nc, nrem)); q.append((nr, nc, nrem, d + 1))
    return -1
''', tests=["([[0, 0, 0], [1, 1, 0], [0, 0, 0], [0, 1, 1], [0, 0, 0]], 1)", "([[0, 1, 1], [1, 1, 1], [1, 0, 0]], 1)", "([[0]], 0)", "([[0, 1], [1, 0]], 0)", "([[0, 1], [1, 0]], 1)",
            "([[0, 1, 0, 0, 0], [0, 1, 0, 1, 0], [0, 1, 0, 1, 0], [0, 0, 0, 1, 0]], 0)", "([[0, 1, 0, 0, 0], [0, 1, 0, 1, 0], [0, 1, 0, 1, 0], [0, 0, 0, 1, 0]], 1)",
            "([[0, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [0, 1, 1, 1], [0, 1, 1, 1], [0, 0, 0, 0]], 1)", "([[0] + [1] * 8 + [0]], 8)", "([[0] + [1] * 8 + [0]], 7)",
            "([[0, 1, 0, 0, 0, 0], [0, 1, 0, 1, 1, 0], [0, 0, 0, 1, 0, 0], [1, 1, 1, 1, 0, 1], [0, 0, 0, 0, 0, 0]], 1)", "([[0, 1, 0, 0, 1, 0], [0, 0, 0, 1, 1, 0]], 1)"],
mutants=[("if nrem >= 0 and (nr, nc, nrem) not in seen:", "if nrem > 0 and (nr, nc, nrem) not in seen:"),
         ("if nrem >= 0 and (nr, nc, nrem) not in seen:", "if nrem >= 0 and all(x[:2] != (nr, nc) for x in seen):"), ("r, c, rem, d = q.popleft()", "r, c, rem, d = q.pop()")]))

P.append(dict(id="hard_028", entry="sliding_puzzle_moves", prompt='''from typing import List


def sliding_puzzle_moves(board: List[List[int]]) -> int:
    """board is 2 x 3 holding the numbers 0-5 once each; a move swaps 0 with a tile directly above, below, left or right
    of it. Return the fewest moves to reach [[1, 2, 3], [4, 5, 0]], or -1 if it cannot be reached.
    >>> sliding_puzzle_moves([[4, 1, 2], [5, 0, 3]])
    5
    >>> sliding_puzzle_moves([[1, 2, 3], [5, 4, 0]])
    -1
    """
''', solution='''    from collections import deque
    start = "".join(str(x) for row in board for x in row); goal = "123450"
    nbr = {0: (1, 3), 1: (0, 2, 4), 2: (1, 5), 3: (0, 4), 4: (1, 3, 5), 5: (2, 4)}
    dist = {start: 0}; q = deque([start])
    while q:
        s = q.popleft()
        if s == goal:
            return dist[s]
        z = s.index("0")
        for j in nbr[z]:
            t = list(s); t[z], t[j] = t[j], t[z]; t = "".join(t)
            if t not in dist:
                dist[t] = dist[s] + 1; q.append(t)
    return -1
''', tests=["([[4, 1, 2], [5, 0, 3]],)", "([[1, 2, 3], [5, 4, 0]],)", "([[1, 2, 3], [4, 5, 0]],)", "([[1, 2, 3], [4, 0, 5]],)", "([[3, 2, 4], [1, 5, 0]],)", "([[0, 1, 2], [3, 4, 5]],)",
            "([[5, 4, 3], [2, 1, 0]],)", "([[2, 3, 0], [1, 5, 4]],)"],
mutants=[("2: (1, 5), 3: (0, 4)", "2: (1, 5, 3), 3: (0, 4, 2)"), ("s = q.popleft()", "s = q.pop()")]))

P.append(dict(id="hard_029", entry="distinct_palindromic_subsequences", prompt='''def distinct_palindromic_subsequences(s: str) -> int:
    """Number of different non-empty strings that are palindromes and subsequences of s (each distinct string counted
    once, however many ways it can be picked).
    >>> distinct_palindromic_subsequences("bccb")
    6
    >>> distinct_palindromic_subsequences("aaa")
    3
    """
''', solution='''    from functools import lru_cache
    @lru_cache(maxsize=None)
    def f(i, j):
        if i > j:
            return 0
        total = 0
        for c in set(s[i:j + 1]):
            l = s.index(c, i, j + 1); r = s.rindex(c, i, j + 1)
            total += 1 if l == r else 2 + f(l + 1, r - 1)
        return total
    return f(0, len(s) - 1)
''', tests=["('bccb',)", "('aaa',)", "('',)", "('a',)", "('abc',)", "('abcba',)", "('abab',)", "('aabbaa',)", "('abcdabcdabcdabcdabcdabcdabcdabcddcbadcbadcbadcbadcbadcbadcbadcba',)", "('xyzzyxzyx',)"],
mutants=[("total += 1 if l == r else 2 + f(l + 1, r - 1)", "total += 1 if l == r else 1 + f(l + 1, r - 1)"), ("r = s.rindex(c, i, j + 1)", "r = s.index(c, l + 1, j + 1) if c in s[l + 1:j + 1] else l")]))

P.append(dict(id="hard_030", entry="rain_pool_volume", prompt='''from typing import List


def rain_pool_volume(heights: List[List[int]]) -> int:
    """heights is a grid of column heights (unit squares). Water can escape over the outer border and flows between cells
    sharing an edge. Return the total volume of water the grid holds after rain.
    >>> rain_pool_volume([[1, 4, 3, 1, 3, 2], [3, 2, 1, 3, 2, 4], [2, 3, 3, 2, 3, 1]])
    4
    """
''', solution='''    import heapq
    if len(heights) < 3 or len(heights[0]) < 3:
        return 0
    R, C = len(heights), len(heights[0]); seen = [[False] * C for _ in range(R)]; heap = []
    for r in range(R):
        for c in range(C):
            if r in (0, R - 1) or c in (0, C - 1):
                heapq.heappush(heap, (heights[r][c], r, c)); seen[r][c] = True
    water = 0
    while heap:
        lvl, r, c = heapq.heappop(heap)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and not seen[nr][nc]:
                seen[nr][nc] = True
                water += max(0, lvl - heights[nr][nc])
                heapq.heappush(heap, (max(lvl, heights[nr][nc]), nr, nc))
    return water
''', tests=["([[1, 4, 3, 1, 3, 2], [3, 2, 1, 3, 2, 4], [2, 3, 3, 2, 3, 1]],)", "([[3, 3, 3, 3, 3], [3, 2, 2, 2, 3], [3, 2, 1, 2, 3], [3, 2, 2, 2, 3], [3, 3, 3, 3, 3]],)", "([],)",
            "([[1, 2], [3, 4]],)", "([[5, 5, 5], [5, 0, 5], [5, 5, 5]],)", "([[5, 5, 5], [5, 0, 1], [5, 5, 5]],)", "([[9, 9, 9, 9], [9, 1, 2, 9], [9, 9, 9, 9]],)",
            "([[12, 13, 1, 12], [13, 4, 13, 12], [13, 8, 10, 12], [12, 13, 12, 12], [13, 13, 13, 13]],)", "([[(r * 5 + c * 3) % 7 for c in range(9)] for r in range(9)],)"],
mutants=[("heapq.heappush(heap, (max(lvl, heights[nr][nc]), nr, nc))", "heapq.heappush(heap, (heights[nr][nc], nr, nc))"), ("water += max(0, lvl - heights[nr][nc])", "water += lvl - heights[nr][nc]")]))

P.append(dict(id="hard_031", entry="grid_word_finder", prompt='''from typing import List


def grid_word_finder(board: List[str], words: List[str]) -> List[str]:
    """board is a list of equal-length strings (a letter grid). A word is found if it can be traced through cells that
    share an edge, each cell used at most once per word. Return the distinct non-empty words found, sorted.
    >>> grid_word_finder(["oaan", "etae", "ihkr", "iflv"], ["oath", "pea", "eat", "rain"])
    ['eat', 'oath']
    """
''', solution='''    R = len(board); C = len(board[0]) if board else 0
    def found(w):
        def dfs(r, c, i, used):
            if board[r][c] != w[i]:
                return False
            if i == len(w) - 1:
                return True
            used.add((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < R and 0 <= nc < C and (nr, nc) not in used and dfs(nr, nc, i + 1, used):
                    used.discard((r, c))
                    return True
            used.discard((r, c))
            return False
        return any(dfs(r, c, 0, set()) for r in range(R) for c in range(C))
    return sorted({w for w in words if w and found(w)})
''', tests=["(['oaan', 'etae', 'ihkr', 'iflv'], ['oath', 'pea', 'eat', 'rain'])", "(['ab', 'cd'], ['abcb'])", "(['ab', 'cd'], ['abdc', 'acdb', 'ad', ''])", "([], ['a'])",
            "(['aaa', 'aaa'], ['aaaaaa', 'aaaaaaa', 'a', 'a'])", "(['abc', 'aed', 'afg'], ['abcdefg', 'gfedcbaaa', 'eaabcdgfa', 'befa', 'dgc', 'ade'])", "(['ab'], ['ba', 'aba'])"],
mutants=[("if 0 <= nr < R and 0 <= nc < C and (nr, nc) not in used and dfs(nr, nc, i + 1, used):", "if 0 <= nr < R and 0 <= nc < C and dfs(nr, nc, i + 1, used):"),
         ("return sorted({w for w in words if w and found(w)})", "return sorted([w for w in words if w and found(w)])"), ("for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):", "for dr, dc in ((1, 0), (0, 1)):")]))

P.append(dict(id="hard_032", entry="critical_tasks", prompt='''from typing import Dict, List, Optional, Tuple


def critical_tasks(tasks: Dict[str, Tuple[int, List[str]]]) -> Optional[tuple]:
    """tasks maps a name to (duration, prerequisites). A task can start once all its prerequisites have finished, and any
    number of tasks run in parallel. Return (shortest total time, sorted names of the critical tasks), where a task is
    critical if delaying its start by any amount would delay the whole project. Return None if the prerequisites form a
    cycle. No tasks gives (0, []).
    >>> critical_tasks({"a": (3, []), "b": (2, ["a"]), "c": (4, ["a"]), "d": (1, ["b", "c"])})
    (8, ['a', 'c', 'd'])
    """
''', solution='''    from collections import deque
    indeg = {t: 0 for t in tasks}; nxt = {t: [] for t in tasks}
    for t, (d, deps) in tasks.items():
        for p in deps:
            nxt[p].append(t); indeg[t] += 1
    q = deque(sorted(t for t in tasks if indeg[t] == 0)); order = []
    while q:
        t = q.popleft(); order.append(t)
        for u in nxt[t]:
            indeg[u] -= 1
            if indeg[u] == 0:
                q.append(u)
    if len(order) < len(tasks):
        return None
    es = {}
    for t in order:
        es[t] = max((es[p] + tasks[p][0] for p in tasks[t][1]), default=0)
    total = max((es[t] + tasks[t][0] for t in tasks), default=0)
    lf = {}
    for t in reversed(order):
        lf[t] = min((lf[u] - tasks[u][0] for u in nxt[t]), default=total)
    return (total, sorted(t for t in tasks if lf[t] - tasks[t][0] == es[t]))
''', tests=["({'a': (3, []), 'b': (2, ['a']), 'c': (4, ['a']), 'd': (1, ['b', 'c'])},)", "({},)", "({'x': (5, [])},)", "({'x': (5, []), 'y': (3, [])},)",
            "({'a': (1, ['b']), 'b': (1, ['a'])},)", "({'a': (2, []), 'b': (2, []), 'c': (1, ['a', 'b'])},)",
            "({'s': (0, []), 'p': (4, ['s']), 'q': (6, ['s']), 'r': (2, ['p']), 't': (3, ['q', 'r']), 'u': (1, ['p']), 'e': (0, ['t', 'u'])},)",
            "({'a': (1, []), 'b': (2, ['a']), 'c': (3, ['b']), 'd': (10, [])},)"],
mutants=[("es[t] = max((es[p] + tasks[p][0] for p in tasks[t][1]), default=0)", "es[t] = max((es[p] for p in tasks[t][1]), default=0)"),
         ("lf[t] = min((lf[u] - tasks[u][0] for u in nxt[t]), default=total)", "lf[t] = min((lf[u] - tasks[u][0] for u in nxt[t]), default=es[t] + tasks[t][0])"),
         ("    if len(order) < len(tasks):\n        return None", "    pass")]))

P.append(dict(id="hard_033", entry="min_palindrome_cuts", prompt='''def min_palindrome_cuts(s: str) -> int:
    """Fewest cuts needed to split s into pieces that are all palindromes (0 for an empty or palindromic s).
    >>> min_palindrome_cuts("aab")
    1
    >>> min_palindrome_cuts("abacdc")
    1
    """
''', solution='''    n = len(s)
    if n == 0:
        return 0
    pal = [[False] * n for _ in range(n)]; cuts = [0] * n
    for j in range(n):
        best = j
        for i in range(j + 1):
            if s[i] == s[j] and (j - i < 2 or pal[i + 1][j - 1]):
                pal[i][j] = True
                best = 0 if i == 0 else min(best, cuts[i - 1] + 1)
        cuts[j] = best
    return cuts[-1]
''', tests=["('aab',)", "('abacdc',)", "('',)", "('a',)", "('ab',)", "('racecar',)", "('abcde',)", "('aabbaab',)", "('banana',)", "('abccbaxyzzyxq',)", "('ab' * 40,)"],
mutants=[("if s[i] == s[j] and (j - i < 2 or pal[i + 1][j - 1]):", "if s[i] == s[j] and (j - i < 1 or pal[i + 1][j - 1]):"),
         ("best = 0 if i == 0 else min(best, cuts[i - 1] + 1)", "best = 0 if i == 0 else min(best, cuts[i - 1])")]))

P.append(dict(id="hard_034", entry="count_subsequence_occurrences", prompt='''def count_subsequence_occurrences(s: str, t: str) -> int:
    """Number of ways to choose positions in s (in increasing order) whose letters spell t. The empty t occurs once.
    >>> count_subsequence_occurrences("rabbbit", "rabbit")
    3
    >>> count_subsequence_occurrences("babgbag", "bag")
    5
    """
''', solution='''    dp = [1] + [0] * len(t)
    for ch in s:
        for j in range(len(t), 0, -1):
            if t[j - 1] == ch:
                dp[j] += dp[j - 1]
    return dp[len(t)]
''', tests=["('rabbbit', 'rabbit')", "('babgbag', 'bag')", "('', '')", "('abc', '')", "('', 'a')", "('aaaa', 'aa')", "('abc', 'abcd')", "('a' * 30, 'a' * 15)", "('abcabcabc', 'abc')"],
mutants=[("for j in range(len(t), 0, -1):", "for j in range(1, len(t) + 1):"), ("dp = [1] + [0] * len(t)", "dp = [0] * (len(t) + 1); dp[0] = int(bool(t))")]))

P.append(dict(id="hard_035", entry="is_interleaving", prompt='''def is_interleaving(a: str, b: str, c: str) -> bool:
    """True if c can be formed by merging a and b, keeping the letters of each in their original order and using every
    letter of both exactly once.
    >>> is_interleaving("aabcc", "dbbca", "aadbbcbcac")
    True
    >>> is_interleaving("aabcc", "dbbca", "aadbbbaccc")
    False
    """
''', solution='''    if len(a) + len(b) != len(c):
        return False
    dp = [[False] * (len(b) + 1) for _ in range(len(a) + 1)]; dp[0][0] = True
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            if i > 0 and a[i - 1] == c[i + j - 1] and dp[i - 1][j]:
                dp[i][j] = True
            if j > 0 and b[j - 1] == c[i + j - 1] and dp[i][j - 1]:
                dp[i][j] = True
    return dp[-1][-1]
''', tests=["('aabcc', 'dbbca', 'aadbbcbcac')", "('aabcc', 'dbbca', 'aadbbbaccc')", "('', '', '')", "('a', '', 'a')", "('', 'b', 'a')", "('a', 'b', 'abx')", "('ab', 'ab', 'abab')",
            "('ab', 'ab', 'aabb')", "('abc', 'abd', 'abdabc')", "('aa', 'ab', 'abaa')", "('aa', 'ab', 'baaa')"],
mutants=[("    if len(a) + len(b) != len(c):\n        return False\n", "    if len(a) + len(b) > len(c):\n        return False\n"),
         ("if i > 0 and a[i - 1] == c[i + j - 1] and dp[i - 1][j]:", "if i > 0 and a[i - 1] == c[i - 1] and dp[i - 1][j]:")]))

P.append(dict(id="hard_036", entry="max_points_on_line", prompt='''from typing import List, Tuple


def max_points_on_line(points: List[Tuple[int, int]]) -> int:
    """points are integer (x, y) pairs, possibly repeated. Return the largest number of them lying on one straight line
    (repeated points all count).
    >>> max_points_on_line([(1, 1), (3, 2), (5, 3), (4, 1), (2, 3), (1, 4)])
    4
    """
''', solution='''    from math import gcd
    n = len(points)
    if n <= 2:
        return n
    best = 0
    for i in range(n):
        slopes = {}; same = 0; xi, yi = points[i]
        for j in range(i + 1, n):
            dx, dy = points[j][0] - xi, points[j][1] - yi
            if dx == 0 and dy == 0:
                same += 1
                continue
            g = gcd(dx, dy); dx //= g; dy //= g
            if dx < 0 or (dx == 0 and dy < 0):
                dx, dy = -dx, -dy
            slopes[(dx, dy)] = slopes.get((dx, dy), 0) + 1
        best = max(best, 1 + same + max(slopes.values(), default=0))
    return best
''', tests=["([(1, 1), (3, 2), (5, 3), (4, 1), (2, 3), (1, 4)],)", "([],)", "([(0, 0)],)", "([(0, 0), (5, 5)],)", "([(1, 1), (1, 1), (1, 1)],)", "([(0, 0), (1, 1), (0, 0), (2, 3)],)",
            "([(0, 0), (-1, 1), (1, -1), (2, -2), (3, 3)],)", "([(0, 0), (0, 5), (0, -3), (1, 1), (2, 2)],)", "([(0, 0), (94911151, 94911150), (94911152, 94911151)],)",
            "([(2, 1), (4, 2), (6, 3), (-2, -1), (1, 1), (3, 1)],)"],
mutants=[("if dx < 0 or (dx == 0 and dy < 0):", "if False:"), ("                same += 1\n                continue", "                continue"),
         ("g = gcd(dx, dy); dx //= g; dy //= g", "g = 1")]))

P.append(dict(id="hard_037", entry="common_free_time", prompt='''from typing import List, Tuple


def common_free_time(schedules: List[List[Tuple[int, int]]]) -> List[Tuple[int, int]]:
    """Each person's schedule is a list of busy intervals (start, end), not necessarily sorted. Return the sorted list of
    gaps of positive length, between the earliest start and the latest end over everyone, during which nobody is busy.
    >>> common_free_time([[(1, 2), (5, 6)], [(1, 3)], [(4, 10)]])
    [(3, 4)]
    """
''', solution='''    iv = sorted(x for s in schedules for x in s)
    out = []
    if not iv:
        return out
    end = iv[0][1]
    for s, e in iv[1:]:
        if s > end:
            out.append((end, s))
        end = max(end, e)
    return out
''', tests=["([[(1, 2), (5, 6)], [(1, 3)], [(4, 10)]],)", "([],)", "([[], []],)", "([[(1, 3), (6, 7)], [(2, 4)], [(2, 5), (9, 12)]],)", "([[(5, 6), (1, 2)], [(2, 5)]],)",
            "([[(0, 100)], [(10, 20), (30, 40)]],)", "([[(8, 9)], [(1, 2)], [(4, 5)]],)", "([[(1, 4), (2, 3), (6, 8)], [(9, 10)]],)"],
mutants=[("if s > end:", "if s >= end:"), ("end = max(end, e)", "end = e")]))

P.append(dict(id="hard_038", entry="kth_pair_distance", prompt='''from typing import List


def kth_pair_distance(nums: List[int], k: int) -> int:
    """Among all pairs i < j, take the distances |nums[i] - nums[j]| and return the k-th smallest (1-based). len(nums) can
    be up to 10_000, so listing every pair is too slow.
    >>> kth_pair_distance([1, 3, 1], 1)
    0
    >>> kth_pair_distance([1, 6, 1], 3)
    5
    """
''', solution='''    a = sorted(nums); n = len(a)
    lo, hi = 0, a[-1] - a[0]
    while lo < hi:
        mid = (lo + hi) // 2; cnt = 0; i = 0
        for j in range(n):
            while a[j] - a[i] > mid:
                i += 1
            cnt += j - i
        if cnt >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo
''', tests=["([1, 3, 1], 1)", "([1, 6, 1], 3)", "([5, 5], 1)", "([1, 2, 4, 8, 16], 4)", "([1, 2, 4, 8, 16], 7)", "([9, 1, 5, 3], 6)", "([0] * 10 + [7], 46)", "([62, 100, 4], 2)",
            "import random\nrandom.seed(5)\nargs = ([random.randint(0, 10 ** 6) for _ in range(6000)], 9_000_000)", "import random\nrandom.seed(6)\nargs = ([random.randint(-50, 50) for _ in range(3000)], 123_457)"],
mutants=[("if cnt >= k:", "if cnt > k:"), ("while a[j] - a[i] > mid:", "while a[j] - a[i] >= mid and i < j:")]))

P.append(dict(id="hard_039", entry="atom_counts", prompt='''def atom_counts(formula: str) -> str:
    """formula is a chemical formula: an element is an upper-case letter followed by lower-case letters, optionally
    followed by a count; parenthesised groups may be nested and followed by a count. Return the atom counts as one string
    with elements in alphabetical order, each followed by its count unless the count is 1.
    >>> atom_counts("Mg(OH)2")
    'H2MgO2'
    >>> atom_counts("K4(ON(SO3)2)2")
    'K4N2O14S4'
    """
''', solution='''    stack = [{}]; i = 0; n = len(formula)
    def num():
        nonlocal i
        st = i
        while i < n and formula[i].isdigit():
            i += 1
        return int(formula[st:i]) if i > st else 1
    while i < n:
        ch = formula[i]
        if ch == "(":
            stack.append({}); i += 1
        elif ch == ")":
            i += 1; m = num(); top = stack.pop()
            for k, v in top.items():
                stack[-1][k] = stack[-1].get(k, 0) + v * m
        else:
            st = i; i += 1
            while i < n and formula[i].islower():
                i += 1
            name = formula[st:i]; m = num()
            stack[-1][name] = stack[-1].get(name, 0) + m
    return "".join(k + (str(v) if v > 1 else "") for k, v in sorted(stack[0].items()))
''', tests=["('Mg(OH)2',)", "('K4(ON(SO3)2)2',)", "('H2O',)", "('',)", "('Be32',)", "('C6H12O6',)", "('((N42)24(OB40Li30CHe3O48LiNN26)33(C12Li48N30H13HBe31)21(BHN30Li26BCBe47N40)15(H5)16)14',)",
            "('(H)',)", "('Uuo(Fe2(CO)4)3Fe',)", "('HHeH10',)"],
mutants=[("stack[-1][k] = stack[-1].get(k, 0) + v * m", "stack[-1][k] = stack[-1].get(k, 0) + v"), ("(str(v) if v > 1 else \"\")", "(str(v) if v >= 1 else \"\")"),
         ("while i < n and formula[i].islower():", "while i < n and formula[i].isalpha():")]))

P.append(dict(id="hard_040", entry="number_to_words", prompt='''def number_to_words(n: int) -> str:
    """English words for 0 <= n < 10**12 with capitalised words separated by single spaces, no "and" and no hyphens, using
    the scale words Thousand, Million and Billion.
    >>> number_to_words(123)
    'One Hundred Twenty Three'
    >>> number_to_words(1234567)
    'One Million Two Hundred Thirty Four Thousand Five Hundred Sixty Seven'
    """
''', solution='''    if n == 0:
        return "Zero"
    ones = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen",
            "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
    tens = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]
    def under1000(x):
        w = []
        if x >= 100:
            w += [ones[x // 100], "Hundred"]; x %= 100
        if x >= 20:
            w.append(tens[x // 10]); x %= 10
        if x > 0:
            w.append(ones[x])
        return w
    out = []
    for val, name in ((10 ** 9, "Billion"), (10 ** 6, "Million"), (1000, "Thousand"), (1, "")):
        if n >= val:
            out += under1000(n // val) + ([name] if name else []); n %= val
    return " ".join(out)
''', tests=["(123,)", "(1234567,)", "(0,)", "(5,)", "(13,)", "(20,)", "(40,)", "(100,)", "(1000,)", "(1000010,)", "(999999999999,)", "(2147483647,)", "(80015,)", "(300000000017,)"],
mutants=[("if x >= 20:", "if x > 20:"), ("\"Thirty\", \"Forty\"", "\"Thirty\", \"Fourty\""), ("out += under1000(n // val) + ([name] if name else []); n %= val", "out += under1000(n // val) + [name]; n %= val")]))

P.append(dict(id="hard_041", entry="maximal_rectangle_ones", prompt='''from typing import List


def maximal_rectangle_ones(rows: List[str]) -> int:
    """rows are equal-length strings of '0' and '1'. Return the area of the largest axis-aligned rectangle containing
    only '1' cells.
    >>> maximal_rectangle_ones(["10100", "10111", "11111", "10010"])
    6
    """
''', solution='''    if not rows:
        return 0
    C = len(rows[0]); h = [0] * C; best = 0
    for row in rows:
        for c in range(C):
            h[c] = h[c] + 1 if row[c] == "1" else 0
        stack = []
        for c in range(C + 1):
            cur = h[c] if c < C else 0
            while stack and h[stack[-1]] >= cur:
                top = stack.pop()
                width = c if not stack else c - stack[-1] - 1
                best = max(best, h[top] * width)
            stack.append(c)
    return best
''', tests=["(['10100', '10111', '11111', '10010'],)", "([],)", "(['0'],)", "(['1'],)", "(['111', '111'],)", "(['0110', '1111', '0110'],)", "(['1101', '1101', '1111'],)",
            "(['10101', '11111', '01110', '11111'],)", "([''.join('1' if (r * c) % 5 else '0' for c in range(1, 15)) for r in range(1, 12)],)"],
mutants=[("width = c if not stack else c - stack[-1] - 1", "width = c - top"), ("h[c] = h[c] + 1 if row[c] == \"1\" else 0", "h[c] = h[c] + 1 if row[c] == \"1\" else h[c]")]))

P.append(dict(id="hard_042", entry="min_window_subsequence", prompt='''def min_window_subsequence(s: str, t: str) -> str:
    """Shortest contiguous substring of s that contains the non-empty t as a subsequence; the leftmost one if several
    are equally short; "" if there is none.
    >>> min_window_subsequence("abcdebdde", "bde")
    'bcde'
    """
''', solution='''    best = None
    for i in range(len(s)):
        if s[i] != t[0]:
            continue
        j = 0; k = i
        while k < len(s) and j < len(t):
            if s[k] == t[j]:
                j += 1
            k += 1
        if j < len(t):
            break
        if best is None or k - i < best[1] - best[0]:
            best = (i, k)
    return "" if best is None else s[best[0]:best[1]]
''', tests=["('abcdebdde', 'bde')", "('jmeqksfrsdcmsiwvaovztaqenprpvnbstl', 'u')", "('aaa', 'aa')", "('xyz', 'xyz')", "('abcab', 'ab')", "('cnhczmccqouqadqtmjjzl', 'mm')", "('ab', 'b')",
            "('fgrqsqsnodwmxzkzxwqegkndaa', 'kzed')", "('', 'a')"],
mutants=[("if best is None or k - i < best[1] - best[0]:", "if best is None or k - i <= best[1] - best[0]:"), ("if s[k] == t[j]:\n                j += 1", "if s[k] == t[j]:\n                j += 1\n            elif j > 0 and s[k] == t[0]:\n                j = 1")]))

P.append(dict(id="hard_043", entry="max_nested_envelopes", prompt='''from typing import List, Tuple


def max_nested_envelopes(envelopes: List[Tuple[int, int]]) -> int:
    """An envelope (w, h) fits into another only if both its width and height are strictly smaller (no rotation). Return
    the largest number of envelopes that can be nested one inside another.
    >>> max_nested_envelopes([(5, 4), (6, 4), (6, 7), (2, 3)])
    3
    """
''', solution='''    from bisect import bisect_left
    tails = []
    for w, h in sorted(envelopes, key=lambda e: (e[0], -e[1])):
        i = bisect_left(tails, h)
        if i == len(tails):
            tails.append(h)
        else:
            tails[i] = h
    return len(tails)
''', tests=["([(5, 4), (6, 4), (6, 7), (2, 3)],)", "([],)", "([(1, 1)],)", "([(1, 1), (1, 1), (1, 1)],)", "([(1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 5), (5, 6), (6, 7), (7, 8)],)",
            "([(4, 5), (4, 6), (6, 7), (2, 3), (1, 1)],)", "([(2, 100), (3, 200), (4, 300), (5, 500), (5, 400), (5, 250), (6, 370), (6, 360), (7, 380)],)",
            "([((i * 37) % 101, (i * 53) % 103) for i in range(300)],)"],
mutants=[("key=lambda e: (e[0], -e[1])", "key=lambda e: (e[0], e[1])"), ("i = bisect_left(tails, h)", "i = __import__('bisect').bisect_right(tails, h)")]))

P.append(dict(id="hard_044", entry="rising_water_time", prompt='''from typing import List


def rising_water_time(grid: List[List[int]]) -> int:
    """At time t every cell with value <= t is passable. Moving up, down, left or right through passable cells, return
    the smallest t at which the bottom-right cell can be reached from the top-left cell.
    >>> rising_water_time([[0, 2], [1, 3]])
    3
    >>> rising_water_time([[0, 1, 2, 3, 4], [24, 23, 22, 21, 5], [12, 13, 14, 15, 16], [11, 17, 18, 19, 20], [10, 9, 8, 7, 6]])
    16
    """
''', solution='''    import heapq
    R, C = len(grid), len(grid[0])
    best = {(0, 0): grid[0][0]}; heap = [(grid[0][0], 0, 0)]
    while heap:
        t, r, c = heapq.heappop(heap)
        if (r, c) == (R - 1, C - 1):
            return t
        if t > best[(r, c)]:
            continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                nt = max(t, grid[nr][nc])
                if nt < best.get((nr, nc), float("inf")):
                    best[(nr, nc)] = nt; heapq.heappush(heap, (nt, nr, nc))
    return -1
''', tests=["([[0, 2], [1, 3]],)", "([[0, 1, 2, 3, 4], [24, 23, 22, 21, 5], [12, 13, 14, 15, 16], [11, 17, 18, 19, 20], [10, 9, 8, 7, 6]],)", "([[7]],)", "([[3, 2], [0, 1]],)",
            "([[0, 9, 1], [2, 9, 1], [3, 4, 1]],)", "([[1, 1, 1, 1], [9, 9, 9, 1], [1, 1, 1, 1], [1, 9, 9, 9], [1, 1, 1, 1]],)", "([[(r * 13 + c * 7) % 29 for c in range(15)] for r in range(15)],)"],
mutants=[("nt = max(t, grid[nr][nc])", "nt = grid[nr][nc]"), ("nt = max(t, grid[nr][nc])", "nt = t + grid[nr][nc]")]))

P.append(dict(id="hard_045", entry="reconstruct_route", prompt='''from typing import List, Tuple


def reconstruct_route(tickets: List[Tuple[str, str]], start: str) -> List[str]:
    """tickets are one-way (from, to) flights. Use every ticket exactly once, starting at `start` (a valid route is
    guaranteed). Return the airports visited in order; if several routes are valid, return the lexicographically smallest
    list.
    >>> reconstruct_route([("MUC", "LHR"), ("JFK", "MUC"), ("SFO", "SJC"), ("LHR", "SFO")], "JFK")
    ['JFK', 'MUC', 'LHR', 'SFO', 'SJC']
    >>> reconstruct_route([("JFK", "SFO"), ("JFK", "ATL"), ("SFO", "ATL"), ("ATL", "JFK"), ("ATL", "SFO")], "JFK")
    ['JFK', 'ATL', 'JFK', 'SFO', 'ATL', 'SFO']
    """
''', solution='''    from collections import defaultdict
    g = defaultdict(list)
    for a, b in sorted(tickets, reverse=True):
        g[a].append(b)
    route = []; stack = [start]
    while stack:
        while g[stack[-1]]:
            stack.append(g[stack[-1]].pop())
        route.append(stack.pop())
    return route[::-1]
''', tests=["([('MUC', 'LHR'), ('JFK', 'MUC'), ('SFO', 'SJC'), ('LHR', 'SFO')], 'JFK')", "([('JFK', 'SFO'), ('JFK', 'ATL'), ('SFO', 'ATL'), ('ATL', 'JFK'), ('ATL', 'SFO')], 'JFK')",
            "([], 'X')", "([('JFK', 'KUL'), ('JFK', 'NRT'), ('NRT', 'JFK')], 'JFK')", "([('A', 'B'), ('A', 'B'), ('B', 'A'), ('B', 'A')], 'A')",
            "([('A', 'C'), ('A', 'B'), ('B', 'A'), ('C', 'D'), ('D', 'A'), ('A', 'E')], 'A')", "([('Z', 'Y'), ('Y', 'Z'), ('Z', 'X')], 'Z')"],
mutants=[("for a, b in sorted(tickets, reverse=True):", "for a, b in sorted(tickets):"), ("return route[::-1]", "return route"),
         ("        while g[stack[-1]]:\n            stack.append(g[stack[-1]].pop())\n        route.append(stack.pop())",
          "        if g[stack[-1]]:\n            stack.append(g[stack[-1]].pop())\n        else:\n            route.append(stack.pop())\n            break")]))

P.append(dict(id="hard_046", entry="min_refuel_stops", prompt='''from typing import List, Tuple


def min_refuel_stops(target: int, fuel: int, stations: List[Tuple[int, int]]) -> int:
    """A car starts at position 0 with `fuel` litres and burns one litre per unit of distance; its tank is unlimited.
    stations are (position, litres) sorted by position; stopping at one adds all its litres. Return the fewest stops
    needed to reach position `target` (arriving with 0 litres is fine), or -1 if impossible.
    >>> min_refuel_stops(100, 10, [(10, 60), (20, 30), (30, 30), (60, 40)])
    2
    >>> min_refuel_stops(100, 1, [(10, 100)])
    -1
    """
''', solution='''    import heapq
    heap = []; stops = 0; i = 0; reach = fuel
    while reach < target:
        while i < len(stations) and stations[i][0] <= reach:
            heapq.heappush(heap, -stations[i][1]); i += 1
        if not heap:
            return -1
        reach += -heapq.heappop(heap); stops += 1
    return stops
''', tests=["(100, 10, [(10, 60), (20, 30), (30, 30), (60, 40)])", "(100, 1, [(10, 100)])", "(1, 1, [])", "(0, 0, [])", "(10, 5, [(5, 5)])", "(10, 4, [(5, 5)])",
            "(100, 50, [(25, 25), (50, 50)])", "(1000, 83, [(15, 457), (156, 194), (160, 156), (230, 29), (234, 54), (240, 300), (302, 155), (400, 80), (563, 435), (700, 300)])",
            "(50, 10, [(10, 10), (20, 10), (30, 10), (40, 9)])", "(100, 30, [(5, 1), (10, 2), (20, 70), (25, 3)])"],
mutants=[("while i < len(stations) and stations[i][0] <= reach:", "while i < len(stations) and stations[i][0] < reach:"),
         ("heapq.heappush(heap, -stations[i][1]); i += 1", "heapq.heappush(heap, -1 * min(stations[i][1], 50)); i += 1"), ("reach += -heapq.heappop(heap); stops += 1", "reach += -heap.pop(); stops += 1")]))

P.append(dict(id="hard_047", entry="count_double_reverse_pairs", prompt='''from typing import List


def count_double_reverse_pairs(nums: List[int]) -> int:
    """Count pairs i < j with nums[i] > 2 * nums[j]. len(nums) can be up to 50_000, so checking every pair is too slow.
    >>> count_double_reverse_pairs([1, 3, 2, 3, 1])
    2
    >>> count_double_reverse_pairs([2, 4, 3, 5, 1])
    3
    """
''', solution='''    def go(a):
        if len(a) <= 1:
            return a, 0
        m = len(a) // 2
        l, cl = go(a[:m]); r, cr = go(a[m:])
        cnt = cl + cr; j = 0
        for x in l:
            while j < len(r) and x > 2 * r[j]:
                j += 1
            cnt += j
        return sorted(l + r), cnt
    return go(list(nums))[1]
''', tests=["([1, 3, 2, 3, 1],)", "([2, 4, 3, 5, 1],)", "([],)", "([7],)", "([-5, -5],)", "([2147483647] * 5,)", "([4, 2, 1],)", "([5, 2, 1, -1, -3],)",
            "import random\nrandom.seed(11)\nargs = ([random.randint(-2 ** 31, 2 ** 31 - 1) for _ in range(50000)],)", "import random\nrandom.seed(12)\nargs = ([random.randint(0, 30) for _ in range(30000)],)"],
time_mult=2,
mutants=[("while j < len(r) and x > 2 * r[j]:", "while j < len(r) and x >= 2 * r[j]:"), ("cnt = cl + cr; j = 0", "cnt = cr; j = 0"), ("return sorted(l + r), cnt", "return l + r, cnt")]))

P.append(dict(id="hard_048", entry="longest_repeated_substring", prompt='''def longest_repeated_substring(s: str) -> str:
    """Longest substring that occurs at least twice in s (occurrences may overlap). Among equally long ones return the one
    whose first occurrence is earliest; "" if no substring repeats.
    >>> longest_repeated_substring("banana")
    'ana'
    >>> longest_repeated_substring("abcd")
    ''
    """
''', solution='''    def find(L):
        seen = {}; best = None
        for i in range(len(s) - L + 1):
            sub = s[i:i + L]
            if sub in seen:
                if best is None or seen[sub] < best:
                    best = seen[sub]
            else:
                seen[sub] = i
        return best
    lo, hi, res = 1, len(s) - 1, ""
    while lo <= hi:
        mid = (lo + hi) // 2; p = find(mid)
        if p is not None:
            res = s[p:p + mid]; lo = mid + 1
        else:
            hi = mid - 1
    return res
''', tests=["('banana',)", "('abcd',)", "('',)", "('a',)", "('aa',)", "('aaaa',)", "('abcdcdqwab',)", "('mississippi',)", "('xyzxyzxyz',)", "('abcabdabc',)",
            "('ab' * 300 + 'c' + 'ab' * 299,)"],
mutants=[("if best is None or seen[sub] < best:", "if best is None:"), ("lo, hi, res = 1, len(s) - 1, \"\"", "lo, hi, res = 1, len(s) - 2, \"\"")]))

P.append(dict(id="hard_049", entry="convex_fence", prompt='''from typing import List, Tuple


def convex_fence(points: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """A fence is the boundary of the convex hull of the integer points (duplicates ignored). Return, sorted, every
    distinct point lying on the fence, including points in the middle of a straight fence segment.
    >>> convex_fence([(1, 1), (2, 2), (2, 0), (2, 4), (3, 3), (4, 2)])
    [(1, 1), (2, 0), (2, 4), (3, 3), (4, 2)]
    """
''', solution='''    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) < 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) < 0:
            upper.pop()
        upper.append(p)
    return sorted(set(lower + upper))
''', tests=["([(1, 1), (2, 2), (2, 0), (2, 4), (3, 3), (4, 2)],)", "([],)", "([(3, 3), (3, 3)],)", "([(1, 2), (2, 2), (4, 2)],)", "([(0, 0), (0, 4), (4, 0), (4, 4), (2, 2), (2, 0), (0, 2)],)",
            "([(0, 0), (1, 1), (2, 2), (2, 0), (1, 0)],)", "([(x, y) for x in range(5) for y in range(4)],)", "([(0, 0), (5, 1), (10, 0), (5, 10), (5, 5), (3, 2)],)"],
mutants=[("while len(lower) >= 2 and cross(lower[-2], lower[-1], p) < 0:", "while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:"),
         ("return sorted(set(lower + upper))", "return sorted(set(lower))")]))

P.append(dict(id="hard_050", entry="min_stickers", prompt='''from typing import List


def min_stickers(stickers: List[str], target: str) -> int:
    """Each sticker is a word whose letters can be cut out and rearranged; any sticker can be used any number of times.
    Return the fewest stickers needed to collect every letter of target (with multiplicity), or -1 if impossible.
    >>> min_stickers(["with", "example", "science"], "thehat")
    3
    >>> min_stickers(["notice", "possible"], "basicbasic")
    -1
    """
''', solution='''    from collections import Counter
    from functools import lru_cache
    sc = [Counter(s) for s in stickers]
    @lru_cache(maxsize=None)
    def need(rem):
        if not rem:
            return 0
        cnt = Counter(rem); best = float("inf")
        for s in sc:
            if s[rem[0]] == 0:
                continue
            left = "".join(sorted((cnt - s).elements()))
            best = min(best, 1 + need(left))
        return best
    r = need("".join(sorted(target)))
    return -1 if r == float("inf") else r
''', tests=["(['with', 'example', 'science'], 'thehat')", "(['notice', 'possible'], 'basicbasic')", "(['a'], '')", "([], 'a')", "(['ab', 'bc'], 'abc')", "(['aaa'], 'aaaaaaa')",
            "(['these', 'guess', 'about', 'garden', 'him'], 'atomher')", "(['control', 'heart', 'interest', 'stream', 'sentence', 'soil', 'wonder', 'them', 'month', 'slip', 'table', 'miss'], 'tablecontrolmonth')"],
time_mult=3,
mutants=[("best = min(best, 1 + need(left))", "best = min(best, need(left))"), ("left = \"\".join(sorted((cnt - s).elements()))", "left = \"\".join(sorted((cnt - Counter(set(s))).elements()))")]))
