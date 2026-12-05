# EpodeCode hard 051-075 (2026-12-05). Original problems (classic ideas with their own specification); format: see build_codegen.py.
P = []

P.append(dict(id="hard_051", entry="next_cron_minute", prompt='''def next_cron_minute(spec: str, start: int) -> int:
    """spec is "MINUTES HOURS" where each field is a comma-separated list of items: "*" (every value), "*/k" (every k-th
    value starting at 0), "a" (one value) or "a-b" (inclusive range). Minutes are 0-59, hours 0-23. start is a minute
    of the day (0-1439). Return the first minute t > start (counting on into later days, so t may exceed 1439) whose time
    of day t % 1440 matches the spec. The spec matches at least one time of day.
    >>> next_cron_minute("*/15 9-17", 600)
    615
    >>> next_cron_minute("30 8", 600)
    1950
    """
''', solution='''    def parse(field, hi):
        vals = set()
        for item in field.split(","):
            if item == "*":
                vals.update(range(hi))
            elif item.startswith("*/"):
                vals.update(range(0, hi, int(item[2:])))
            elif "-" in item:
                a, b = map(int, item.split("-")); vals.update(range(a, b + 1))
            else:
                vals.add(int(item))
        return vals
    mf, hf = spec.split()
    ms, hs = parse(mf, 60), parse(hf, 24)
    t = start + 1
    while True:
        m = t % 1440
        if m % 60 in ms and m // 60 in hs:
            return t
        t += 1
''', tests=["('*/15 9-17', 600)", "('30 8', 600)", "('* *', 0)", "('0 0', 1439)", "('0 0', 0)", "('5,35 */6', 361)", "('0-4 23', 1383)", "('59 23', 1438)", "('*/20 1,13', 800)",
            "('10-12,50 7-8,20', 530)", "('*/7 */5', 1435)"],
mutants=[("a, b = map(int, item.split(\"-\")); vals.update(range(a, b + 1))", "a, b = map(int, item.split(\"-\")); vals.update(range(a, b))"), ("t = start + 1", "t = start"),
         ("vals.update(range(0, hi, int(item[2:])))", "vals.update(range(int(item[2:]), hi, int(item[2:])))")]))

P.append(dict(id="hard_052", entry="settle_debts_min", prompt='''from typing import List, Tuple


def settle_debts_min(transactions: List[Tuple[int, int, int]]) -> int:
    """Each transaction (a, b, x) means person a paid x on behalf of person b, so b owes a the amount x. Return the fewest
    transfers (each from one person to another, any amount) that bring every person's balance to zero.
    >>> settle_debts_min([(0, 1, 10), (2, 0, 5)])
    2
    >>> settle_debts_min([(0, 1, 10), (1, 0, 1), (1, 2, 5), (2, 0, 5)])
    1
    """
''', solution='''    bal = {}
    for a, b, x in transactions:
        bal[a] = bal.get(a, 0) + x; bal[b] = bal.get(b, 0) - x
    debts = [v for v in bal.values() if v != 0]
    def dfs(i):
        while i < len(debts) and debts[i] == 0:
            i += 1
        if i == len(debts):
            return 0
        best = float("inf")
        for j in range(i + 1, len(debts)):
            if debts[i] * debts[j] < 0:
                debts[j] += debts[i]
                best = min(best, 1 + dfs(i + 1))
                debts[j] -= debts[i]
        return best
    return dfs(0)
''', tests=["([(0, 1, 10), (2, 0, 5)],)", "([(0, 1, 10), (1, 0, 1), (1, 2, 5), (2, 0, 5)],)", "([],)", "([(0, 1, 5), (1, 0, 5)],)", "([(0, 1, 3), (1, 2, 3), (2, 0, 3)],)",
            "([(0, 1, 5), (2, 3, 3), (4, 5, 2), (6, 1, 3), (7, 3, 2), (8, 5, 2)],)", "([(0, 3, 4), (1, 3, 3), (2, 4, 4), (2, 5, 3), (6, 7, 1), (5, 6, 1)],)",
            "([(1, 0, 2), (2, 0, 3), (0, 3, 2), (0, 4, 3)],)", "([(0, 1, 1), (0, 2, 2), (0, 3, 3), (4, 0, 1), (5, 0, 2), (6, 0, 3)],)"],
mutants=[("best = min(best, 1 + dfs(i + 1))", "best = min(best, dfs(i + 1))"),
         ("                debts[j] += debts[i]\n                best = min(best, 1 + dfs(i + 1))\n                debts[j] -= debts[i]",
          "                debts[j] += debts[i]\n                return 1 + dfs(i + 1)")]))

P.append(dict(id="hard_053", entry="min_buses", prompt='''from typing import List


def min_buses(routes: List[List[int]], source: int, target: int) -> int:
    """routes[i] lists the stops bus i visits (buses can be ridden in both directions and you may get off at any of its
    stops). Starting at stop source (not on any bus), return the fewest buses to board to reach stop target, 0 if
    source == target, or -1 if impossible.
    >>> min_buses([[1, 2, 7], [3, 6, 7]], 1, 6)
    2
    >>> min_buses([[7, 12], [4, 5, 15], [6], [15, 19], [9, 12, 13]], 15, 12)
    -1
    """
''', solution='''    from collections import defaultdict, deque
    if source == target:
        return 0
    stop_routes = defaultdict(list)
    for i, r in enumerate(routes):
        for s in r:
            stop_routes[s].append(i)
    used = set(); seen = {source}; q = deque([(source, 0)])
    while q:
        s, d = q.popleft()
        for ri in stop_routes[s]:
            if ri in used:
                continue
            used.add(ri)
            for t in routes[ri]:
                if t == target:
                    return d + 1
                if t not in seen:
                    seen.add(t); q.append((t, d + 1))
    return -1
''', tests=["([[1, 2, 7], [3, 6, 7]], 1, 6)", "([[7, 12], [4, 5, 15], [6], [15, 19], [9, 12, 13]], 15, 12)", "([[1, 2]], 3, 3)", "([[1, 2]], 2, 2)", "([[1, 2, 3]], 3, 1)",
            "([[1, 2], [2, 3], [3, 4], [4, 5], [1, 5]], 1, 4)", "([[1, 2], [2, 3], [3, 4], [4, 5]], 1, 5)", "([[0, 1, 6, 16, 22, 23], [14, 15, 24, 32], [4, 10, 12, 20, 24, 28, 33], [1, 10, 11, 19, 27, 33], [11, 23, 25, 28], [15, 20, 21, 23, 29], [29]], 4, 21)"],
mutants=[("    if source == target:\n        return 0\n", ""), ("if t == target:\n                    return d + 1", "if t == target:\n                    return d + 2"), ("s, d = q.popleft()", "s, d = q.pop()")]))

P.append(dict(id="hard_054", entry="remove_invalid_parens", prompt='''from typing import List


def remove_invalid_parens(s: str) -> List[str]:
    """s contains letters and parentheses. Remove the minimum number of parentheses so that the parentheses are balanced
    (letters are kept), and return every distinct result, sorted.
    >>> remove_invalid_parens("()())()")
    ['(())()', '()()()']
    >>> remove_invalid_parens(")(")
    ['']
    """
''', solution='''    def valid(t):
        bal = 0
        for ch in t:
            if ch == "(":
                bal += 1
            elif ch == ")":
                bal -= 1
                if bal < 0:
                    return False
        return bal == 0
    level = {s}
    while True:
        good = sorted(t for t in level if valid(t))
        if good:
            return good
        nxt = set()
        for t in level:
            for i, ch in enumerate(t):
                if ch in "()":
                    nxt.add(t[:i] + t[i + 1:])
        level = nxt
''', tests=["('()())()',)", "(')(',)", "('',)", "('abc',)", "('(a)())()',)", "('((()',)", "('x(',)", "(')a)b(c)d(',)", "('(()((()()',)", "('())((((((((((b))(',)"],
mutants=[("                if bal < 0:\n                    return False", "                pass"), ("if ch in \"()\":", "if ch == \")\":"), ("return bal == 0", "return bal >= 0")]))

P.append(dict(id="hard_055", entry="add_operators", prompt='''from typing import List


def add_operators(num: str, target: int) -> List[str]:
    """num is a non-empty string of digits. Insert '+', '-' or '*' between some digits (usual precedence, * first) so the
    expression evaluates to target; operands of several digits may not start with '0'. Return all such expressions,
    sorted.
    >>> add_operators("123", 6)
    ['1*2*3', '1+2+3']
    >>> add_operators("105", 5)
    ['1*0+5', '10-5']
    """
''', solution='''    out = []
    def go(i, expr, val, last):
        if i == len(num):
            if val == target:
                out.append(expr)
            return
        for j in range(i + 1, len(num) + 1):
            s = num[i:j]
            if len(s) > 1 and s[0] == "0":
                break
            x = int(s)
            if i == 0:
                go(j, s, x, x)
            else:
                go(j, expr + "+" + s, val + x, x)
                go(j, expr + "-" + s, val - x, -x)
                go(j, expr + "*" + s, val - last + last * x, last * x)
    go(0, "", 0, 0)
    return sorted(out)
''', tests=["('123', 6)", "('105', 5)", "('00', 0)", "('3456237490', 9191)", "('7', 7)", "('7', 8)", "('232', 8)", "('1000', 0)", "('2147483648', -2147483648)", "('123456', 21)"],
mutants=[("if len(s) > 1 and s[0] == \"0\":\n                break", "if False:\n                break"), ("go(j, expr + \"*\" + s, val - last + last * x, last * x)", "go(j, expr + \"*\" + s, val * x, last * x)"),
         ("go(j, expr + \"-\" + s, val - x, -x)", "go(j, expr + \"-\" + s, val - x, x)")]))

P.append(dict(id="hard_056", entry="count_digit_one", prompt='''def count_digit_one(n: int) -> int:
    """Total number of digit 1 appearing in the decimal forms of all integers from 0 to n inclusive (n >= 0, up to
    10**15, so counting number by number is too slow).
    >>> count_digit_one(13)
    6
    """
''', solution='''    count = 0; p = 1
    while p <= n:
        high, cur, low = n // (p * 10), n // p % 10, n % p
        if cur == 0:
            count += high * p
        elif cur == 1:
            count += high * p + low + 1
        else:
            count += (high + 1) * p
        p *= 10
    return count
''', tests=["(13,)", "(0,)", "(1,)", "(9,)", "(10,)", "(11,)", "(99,)", "(100,)", "(101,)", "(111,)", "(3184191,)", "(824883294,)", "(10 ** 15,)", "(999999999999999,)"],
mutants=[("count += high * p + low + 1", "count += high * p + low"), ("count += (high + 1) * p", "count += high * p"), ("while p <= n:", "while p < n:")]))

P.append(dict(id="hard_057", entry="kth_lexical", prompt='''def kth_lexical(n: int, k: int) -> int:
    """Among the integers 1..n sorted as strings (lexicographic order: 1, 10, 100, 11, ..., 2, ...), return the k-th
    (1 <= k <= n). n can be up to 10**12, so the order cannot be listed.
    >>> kth_lexical(13, 2)
    10
    >>> kth_lexical(13, 5)
    13
    """
''', solution='''    cur = 1; k -= 1
    while k > 0:
        steps = 0; a, b = cur, cur + 1
        while a <= n:
            steps += min(n + 1, b) - a; a *= 10; b *= 10
        if steps <= k:
            k -= steps; cur += 1
        else:
            k -= 1; cur *= 10
    return cur
''', tests=["(13, 2)", "(13, 5)", "(1, 1)", "(100, 10)", "(100, 100)", "(9, 9)", "(10, 2)", "(10 ** 12, 10 ** 11)", "(957747794, 424238336)", "(681692778, 351251360)", "(1000, 999)"],
mutants=[("steps += min(n + 1, b) - a; a *= 10; b *= 10", "steps += min(n, b) - a; a *= 10; b *= 10"), ("if steps <= k:", "if steps < k:")]))

P.append(dict(id="hard_058", entry="nth_divisible", prompt='''def nth_divisible(n: int, a: int, b: int) -> int:
    """The n-th smallest positive integer divisible by a or by b (n, a, b >= 1; n up to 10**15).
    >>> nth_divisible(4, 2, 3)
    6
    >>> nth_divisible(5, 2, 4)
    10
    """
''', solution='''    from math import gcd
    l = a // gcd(a, b) * b
    lo, hi = 1, n * min(a, b)
    while lo < hi:
        mid = (lo + hi) // 2
        if mid // a + mid // b - mid // l >= n:
            hi = mid
        else:
            lo = mid + 1
    return lo
''', tests=["(4, 2, 3)", "(5, 2, 4)", "(1, 1, 1)", "(1, 7, 5)", "(3, 6, 4)", "(10 ** 15, 40000, 39999)", "(1000000, 2, 3)", "(7, 9, 9)", "(12345678, 123, 456)"],
mutants=[("if mid // a + mid // b - mid // l >= n:", "if mid // a + mid // b >= n:"), ("if mid // a + mid // b - mid // l >= n:", "if mid // a + mid // b - mid // l > n:")]))

P.append(dict(id="hard_059", entry="split_min_largest", prompt='''from typing import List


def split_min_largest(nums: List[int], m: int) -> int:
    """Split the non-negative nums into m non-empty contiguous parts (1 <= m <= len(nums)) so that the largest part sum
    is as small as possible; return that sum.
    >>> split_min_largest([7, 2, 5, 10, 8], 2)
    18
    """
''', solution='''    lo, hi = max(nums), sum(nums)
    while lo < hi:
        mid = (lo + hi) // 2; parts = 1; cur = 0
        for x in nums:
            if cur + x > mid:
                parts += 1; cur = x
            else:
                cur += x
        if parts <= m:
            hi = mid
        else:
            lo = mid + 1
    return lo
''', tests=["([7, 2, 5, 10, 8], 2)", "([1, 2, 3, 4, 5], 2)", "([1, 4, 4], 3)", "([5], 1)", "([0, 0, 0], 2)", "([2, 3, 1, 2, 4, 3], 5)", "([10, 5, 13, 4, 8, 4, 5, 11, 14, 9, 16, 10, 20, 8], 8)",
            "([1, 1, 1, 1, 100], 2)"],
mutants=[("lo, hi = max(nums), sum(nums)", "lo, hi = 0, sum(nums)"), ("if cur + x > mid:", "if cur + x >= mid:")]))

P.append(dict(id="hard_060", entry="min_candies", prompt='''from typing import List


def min_candies(ratings: List[int]) -> int:
    """Children stand in a line with the given ratings. Each child gets at least one candy, and a child with a higher
    rating than an adjacent child gets more candies than that neighbour. Return the minimum total number of candies.
    >>> min_candies([1, 0, 2])
    5
    >>> min_candies([1, 2, 2])
    4
    """
''', solution='''    n = len(ratings); c = [1] * n
    for i in range(1, n):
        if ratings[i] > ratings[i - 1]:
            c[i] = c[i - 1] + 1
    for i in range(n - 2, -1, -1):
        if ratings[i] > ratings[i + 1]:
            c[i] = max(c[i], c[i + 1] + 1)
    return sum(c)
''', tests=["([1, 0, 2],)", "([1, 2, 2],)", "([],)", "([4],)", "([1, 2, 3, 4, 5],)", "([5, 4, 3, 2, 1],)", "([1, 3, 4, 5, 2],)", "([1, 2, 87, 87, 87, 2, 1],)", "([3, 3, 3],)", "([1, 6, 10, 8, 7, 3, 2],)"],
mutants=[("c[i] = max(c[i], c[i + 1] + 1)", "c[i] = c[i + 1] + 1"), ("if ratings[i] > ratings[i - 1]:", "if ratings[i] >= ratings[i - 1]:")]))

P.append(dict(id="hard_061", entry="max_rect_sum_at_most", prompt='''from typing import List


def max_rect_sum_at_most(matrix: List[List[int]], k: int) -> int:
    """Return the largest sum of a non-empty axis-aligned sub-rectangle of matrix that does not exceed k (at least one
    sub-rectangle has sum <= k).
    >>> max_rect_sum_at_most([[1, 0, 1], [0, -2, 3]], 2)
    2
    >>> max_rect_sum_at_most([[2, 2, -1]], 3)
    3
    """
''', solution='''    from bisect import bisect_left, insort
    R, C = len(matrix), len(matrix[0]); best = None
    for top in range(R):
        col = [0] * C
        for bot in range(top, R):
            for c in range(C):
                col[c] += matrix[bot][c]
            prefix = [0]; s = 0
            for x in col:
                s += x
                i = bisect_left(prefix, s - k)
                if i < len(prefix):
                    cand = s - prefix[i]
                    if best is None or cand > best:
                        best = cand
                insort(prefix, s)
    return best
''', tests=["([[1, 0, 1], [0, -2, 3]], 2)", "([[2, 2, -1]], 3)", "([[5]], 5)", "([[5]], 10)", "([[5, -10]], 0)", "([[2, 2, -1]], 0)", "([[5, -4, -3, 4], [-3, -4, 4, 5], [5, 1, 5, -4]], 8)",
            "([[5, -4, -3, 4], [-3, -4, 4, 5], [5, 1, 5, -4]], 10)", "([[(r * 7 + c * 11) % 13 - 6 for c in range(8)] for r in range(7)], 15)"],
mutants=[("i = bisect_left(prefix, s - k)", "i = bisect_left(prefix, s - k + 1)"), ("insort(prefix, s)", "prefix.append(s)")]))

P.append(dict(id="hard_062", entry="all_cell_walks", prompt='''from typing import List


def all_cell_walks(grid: List[List[int]]) -> int:
    """grid holds exactly one 1 (start) and one 2 (end), 0 for empty cells and -1 for obstacles. Count the walks from start
    to end, moving up, down, left or right, that visit every non-obstacle cell exactly once.
    >>> all_cell_walks([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 2, -1]])
    2
    >>> all_cell_walks([[0, 1], [2, 0]])
    0
    """
''', solution='''    R, C = len(grid), len(grid[0]); empty = 0
    for r in range(R):
        for c in range(C):
            if grid[r][c] != -1:
                empty += 1
            if grid[r][c] == 1:
                sr, sc = r, c
    def dfs(r, c, left):
        if grid[r][c] == 2:
            return 1 if left == 1 else 0
        save = grid[r][c]; grid[r][c] = -1; total = 0
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] != -1:
                total += dfs(nr, nc, left - 1)
        grid[r][c] = save
        return total
    return dfs(sr, sc, empty)
''', tests=["([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 2, -1]],)", "([[0, 1], [2, 0]],)", "([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2]],)", "([[1, 2]],)", "([[1, -1, 2]],)",
            "([[1, 0], [0, 2]],)", "([[1, 0, 0], [0, 0, 0], [0, 0, 2]],)", "([[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2]],)", "([[2, 0, 0], [0, -1, 0], [0, 0, 1]],)"],
mutants=[("return 1 if left == 1 else 0", "return 1"), ("        grid[r][c] = save\n        return total", "        return total")]))

P.append(dict(id="hard_063", entry="frog_can_cross", prompt='''from typing import List


def frog_can_cross(stones: List[int]) -> bool:
    """stones are increasing positions starting with 0, where a frog starts. Its first jump has length 1; if its previous
    jump had length j, the next has length j - 1, j or j + 1 (always positive and forward) and must land on a stone.
    Return True if it can reach the last stone.
    >>> frog_can_cross([0, 1, 3, 5, 6, 8, 12, 17])
    True
    >>> frog_can_cross([0, 1, 2, 3, 4, 8, 9, 11])
    False
    """
''', solution='''    pos = set(stones); reach = {s: set() for s in stones}; reach[stones[0]].add(0)
    for s in stones:
        for k in reach[s]:
            for step in (k - 1, k, k + 1):
                if step > 0 and s + step in pos:
                    reach[s + step].add(step)
    return len(stones) == 1 or bool(reach[stones[-1]])
''', tests=["([0, 1, 3, 5, 6, 8, 12, 17],)", "([0, 1, 2, 3, 4, 8, 9, 11],)", "([0],)", "([0, 1],)", "([0, 2],)", "([0, 1, 3, 6, 10, 15, 21],)", "([0, 1, 3, 6, 10, 15, 16, 21],)",
            "([0, 1, 2, 4, 7, 11, 16, 22, 29],)", "([0, 1, 3, 4, 5, 7, 9, 10, 12],)", "([0, 1, 3, 6, 7],)", "([0, 1, 3, 6, 8],)"],
mutants=[("for step in (k - 1, k, k + 1):", "for step in (k, k + 1):"), ("for step in (k - 1, k, k + 1):", "for step in (k - 1, k + 1):"), ("reach[stones[0]].add(0)", "reach[stones[0]].add(1)")]))

P.append(dict(id="hard_064", entry="dungeon_min_health", prompt='''from typing import List


def dungeon_min_health(grid: List[List[int]]) -> int:
    """A knight walks from the top-left to the bottom-right cell moving only right or down; entering a cell (including
    the first and the last) adds its value to the knight's health (negative values hurt). Health must stay at least 1 at
    every moment. Return the smallest starting health that makes this possible.
    >>> dungeon_min_health([[-2, -3, 3], [-5, -10, 1], [10, 30, -5]])
    7
    >>> dungeon_min_health([[0]])
    1
    """
''', solution='''    R, C = len(grid), len(grid[0]); INF = float("inf")
    need = [[INF] * (C + 1) for _ in range(R + 1)]
    need[R][C - 1] = need[R - 1][C] = 1
    for r in range(R - 1, -1, -1):
        for c in range(C - 1, -1, -1):
            need[r][c] = max(1, min(need[r + 1][c], need[r][c + 1]) - grid[r][c])
    return need[0][0]
''', tests=["([[-2, -3, 3], [-5, -10, 1], [10, 30, -5]],)", "([[0]],)", "([[-5]],)", "([[100]],)", "([[1, -3, 3], [0, -2, 0], [-3, -3, -3]],)", "([[0, 5], [-10, 0]],)",
            "([[2, -8, -79, -88, -12, -87, -5, -56, -55, -42, 18, -91, 1, -30, -36, 42, -96, -26, -17, -69, 38, 18, 44, -58, -33, 20, -45, -11, 11, 20, -40, -82, -29, -59, -70, -15]],)",
            "([[3, -20, 30], [-3, 4, 0]],)"],
mutants=[("need[r][c] = max(1, min(need[r + 1][c], need[r][c + 1]) - grid[r][c])", "need[r][c] = min(need[r + 1][c], need[r][c + 1]) - grid[r][c]"),
         ("need[r][c] = max(1, min(need[r + 1][c], need[r][c + 1]) - grid[r][c])", "need[r][c] = max(1, max(need[r + 1][c] if r + 1 < R else 0, need[r][c + 1] if c + 1 < C else 0, 1) - grid[r][c])")]))

P.append(dict(id="hard_065", entry="min_cut_cost", prompt='''from typing import List


def min_cut_cost(n: int, cuts: List[int]) -> int:
    """A stick of length n must be cut at every (distinct) position in cuts, in any order you like. Each cut costs the
    length of the piece being cut. Return the minimum total cost.
    >>> min_cut_cost(7, [1, 3, 4, 5])
    16
    >>> min_cut_cost(9, [5, 6, 1, 4, 2])
    22
    """
''', solution='''    pts = [0] + sorted(cuts) + [n]; m = len(pts)
    dp = [[0] * m for _ in range(m)]
    for gap in range(2, m):
        for i in range(m - gap):
            j = i + gap
            dp[i][j] = pts[j] - pts[i] + min(dp[i][k] + dp[k][j] for k in range(i + 1, j))
    return dp[0][m - 1]
''', tests=["(7, [1, 3, 4, 5])", "(9, [5, 6, 1, 4, 2])", "(5, [])", "(10, [5])", "(10, [9, 1])", "(30, [13, 25, 16, 20, 26, 5, 27, 8, 23, 14, 6, 15, 21, 24, 29, 1, 19, 9, 3])", "(100, [50, 25, 75, 12, 88])"],
mutants=[("pts = [0] + sorted(cuts) + [n]; m = len(pts)", "pts = [0] + cuts + [n]; m = len(pts)"), ("dp[i][j] = pts[j] - pts[i] + min(", "dp[i][j] = n + min(")]))

P.append(dict(id="hard_066", entry="is_scramble", prompt='''def is_scramble(a: str, b: str) -> bool:
    """A string is scrambled by splitting it into two non-empty parts at any position, optionally swapping the two parts,
    and scrambling each part recursively (a single character stays as it is). Return True if b can be obtained from a
    this way.
    >>> is_scramble("great", "rgeat")
    True
    >>> is_scramble("abcde", "caebd")
    False
    """
''', solution='''    from functools import lru_cache
    @lru_cache(maxsize=None)
    def go(x, y):
        if x == y:
            return True
        if sorted(x) != sorted(y):
            return False
        n = len(x)
        for i in range(1, n):
            if go(x[:i], y[:i]) and go(x[i:], y[i:]):
                return True
            if go(x[:i], y[n - i:]) and go(x[i:], y[:n - i]):
                return True
        return False
    return len(a) == len(b) and go(a, b)
''', tests=["('great', 'rgeat')", "('abcde', 'caebd')", "('a', 'a')", "('', '')", "('ab', 'ba')", "('abc', 'bca')", "('abcd', 'bdac')", "('abcdefghijklmnopq', 'efghijklmnopqcadb')",
            "('eebaacbcbcadaaedceaaacadccd', 'eadcaacabaddaceacbceaabeccd')", "('xstjzkfpkggnhjzkpfjoguxvkbuopi', 'xbouipkvxugojfpkzjhnggkpfkzjts')", "('ab', 'abc')"],
mutants=[("            if go(x[:i], y[n - i:]) and go(x[i:], y[:n - i]):\n                return True\n", ""), ("if go(x[:i], y[n - i:]) and go(x[i:], y[:n - i]):", "if go(x[:i], y[i:]) and go(x[i:], y[:i]):")]))

P.append(dict(id="hard_067", entry="max_capital", prompt='''from typing import List


def max_capital(k: int, w: int, profits: List[int], capital: List[int]) -> int:
    """You start with capital w and may complete at most k distinct projects, one after another. Project i can be started
    only if your current capital is at least capital[i]; completing it adds profits[i] (>= 0) to your capital (nothing is
    spent). Return the largest final capital.
    >>> max_capital(2, 0, [1, 2, 3], [0, 1, 1])
    4
    >>> max_capital(3, 0, [1, 2, 3], [0, 1, 2])
    6
    """
''', solution='''    import heapq
    proj = sorted(zip(capital, profits)); heap = []; i = 0
    for _ in range(k):
        while i < len(proj) and proj[i][0] <= w:
            heapq.heappush(heap, -proj[i][1]); i += 1
        if not heap:
            break
        w -= heapq.heappop(heap)
    return w
''', tests=["(2, 0, [1, 2, 3], [0, 1, 1])", "(3, 0, [1, 2, 3], [0, 1, 2])", "(1, 0, [1], [1])", "(0, 5, [10], [0])", "(10, 0, [1, 2], [0, 0])", "(2, 1, [5, 1, 10], [1, 0, 6])",
            "(3, 2, [4, 9, 1, 1, 7], [3, 8, 1, 2, 0])", "(4, 0, [3, 1, 6, 2, 8], [0, 0, 4, 1, 9])"],
mutants=[("while i < len(proj) and proj[i][0] <= w:", "while i < len(proj) and proj[i][0] < w:"), ("w -= heapq.heappop(heap)", "w -= heap.pop()")]))

P.append(dict(id="hard_068", entry="eval_lisp", prompt='''def eval_lisp(expr: str) -> int:
    """Evaluate a tiny Lisp: an expression is an integer, a variable (a lower-case letter followed by letters or digits),
    (add e1 e2), (mult e1 e2), or (let v1 e1 v2 e2 ... body), which assigns the variables in order (each assignment can
    use the ones before it) and then evaluates body. A variable refers to the innermost enclosing assignment; tokens are
    separated by single spaces.
    >>> eval_lisp("(let x 2 (mult x (let x 3 y 4 (add x y))))")
    14
    >>> eval_lisp("(let x 1 y 2 x (add x y) (add x y))")
    5
    """
''', solution='''    tokens = expr.replace("(", " ( ").replace(")", " ) ").split(); pos = 0
    def parse():
        nonlocal pos
        t = tokens[pos]; pos += 1
        if t != "(":
            return t
        lst = []
        while tokens[pos] != ")":
            lst.append(parse())
        pos += 1
        return lst
    def ev(node, scope):
        if isinstance(node, str):
            if node[0] == "-" or node[0].isdigit():
                return int(node)
            for d in reversed(scope):
                if node in d:
                    return d[node]
            raise KeyError(node)
        op = node[0]
        if op == "add":
            return ev(node[1], scope) + ev(node[2], scope)
        if op == "mult":
            return ev(node[1], scope) * ev(node[2], scope)
        scope = scope + [{}]
        for i in range(1, len(node) - 1, 2):
            scope[-1][node[i]] = ev(node[i + 1], scope)
        return ev(node[-1], scope)
    return ev(parse(), [])
''', tests=["('(let x 2 (mult x (let x 3 y 4 (add x y))))',)", "('(let x 1 y 2 x (add x y) (add x y))',)", "('(let x 3 x 2 x)',)", "('(add 1 2)',)", "('-7',)", "('(mult -3 (add 2 -5))',)",
            "('(let x 1 (add (let x 5 x) x))',)", "('(let a1 3 b2 (add a1 1) (mult a1 b2))',)", "('(let x 2 (add (let x 3 (let x 4 x)) x))',)", "('(let x 7 (let y (mult x x) (let x y (add x y))))',)"],
mutants=[("for d in reversed(scope):", "for d in scope:"), ("scope = scope + [{}]", "scope.append({})"), ("if op == \"mult\":\n            return ev(node[1], scope) * ev(node[2], scope)", "if op == \"mult\":\n            return ev(node[1], scope) * ev(node[1], scope)")]))

P.append(dict(id="hard_069", entry="min_raggedness", prompt='''from typing import List


def min_raggedness(words: List[str], width: int) -> int:
    """Break the words (each at most width long) into lines, words on a line separated by single spaces and no line
    longer than width. The cost is the sum, over every line except the last, of the square of its unused width. Return
    the minimum cost (0 for no words).
    >>> min_raggedness(["aaa", "bb", "cc", "ddddd"], 6)
    10
    """
''', solution='''    n = len(words)
    if n == 0:
        return 0
    INF = float("inf"); best = [INF] * (n + 1); best[n] = 0
    for i in range(n - 1, -1, -1):
        length = -1
        for j in range(i, n):
            length += len(words[j]) + 1
            if length > width:
                break
            cost = 0 if j == n - 1 else (width - length) ** 2
            best[i] = min(best[i], cost + best[j + 1])
    return best[0]
''', tests=["(['aaa', 'bb', 'cc', 'ddddd'], 6)", "([], 4)", "(['a'], 1)", "(['ab', 'cd'], 5)", "(['ab', 'cd'], 4)", "(['the', 'quick', 'brown', 'fox', 'jumps', 'over', 'the', 'lazy', 'dog'], 10)",
            "(['a', 'b', 'c', 'd', 'e', 'f'], 3)", "(['xxxxxx', 'y', 'zz', 'w', 'vvvv'], 7)"],
mutants=[("cost = 0 if j == n - 1 else (width - length) ** 2", "cost = (width - length) ** 2"), ("if length > width:", "if length >= width:"), ("(width - length) ** 2", "(width - length)")]))

P.append(dict(id="hard_070", entry="smallest_range_cover", prompt='''from typing import List, Tuple


def smallest_range_cover(lists: List[List[int]]) -> Tuple[int, int]:
    """Each list is sorted and non-empty. Return the range (a, b) with a <= b such that every list has at least one number
    in [a, b], choosing the smallest b - a and, among those, the smallest a.
    >>> smallest_range_cover([[4, 10, 15, 24, 26], [0, 9, 12, 20], [5, 18, 22, 30]])
    (20, 24)
    """
''', solution='''    import heapq
    heap = [(lst[0], i, 0) for i, lst in enumerate(lists)]; heapq.heapify(heap)
    hi = max(lst[0] for lst in lists); best = (heap[0][0], hi)
    while True:
        lo, i, j = heapq.heappop(heap)
        if hi - lo < best[1] - best[0] or (hi - lo == best[1] - best[0] and lo < best[0]):
            best = (lo, hi)
        if j + 1 == len(lists[i]):
            return best
        nxt = lists[i][j + 1]; hi = max(hi, nxt); heapq.heappush(heap, (nxt, i, j + 1))
''', tests=["([[4, 10, 15, 24, 26], [0, 9, 12, 20], [5, 18, 22, 30]],)", "([[1, 2, 3], [1, 2, 3], [1, 2, 3]],)", "([[5]],)", "([[1, 10], [5, 20]],)", "([[1, 5, 30], [10, 34], [3, 40]],)",
            "([[-5, -1, 7], [-3, 0, 8], [2, 6]],)", "([[1, 9], [4, 12], [7, 10, 16]],)"],
mutants=[("if hi - lo < best[1] - best[0] or (hi - lo == best[1] - best[0] and lo < best[0]):", "if hi - lo <= best[1] - best[0]:"), ("hi = max(hi, nxt)", "hi = nxt")]))

P.append(dict(id="hard_071", entry="max_sorted_chunks", prompt='''from typing import List


def max_sorted_chunks(arr: List[int]) -> int:
    """Split arr (values may repeat) into the largest number of contiguous chunks such that sorting each chunk separately
    and concatenating them gives arr fully sorted. Return that number (0 for an empty arr).
    >>> max_sorted_chunks([5, 4, 3, 2, 1])
    1
    >>> max_sorted_chunks([2, 1, 3, 4, 4])
    4
    """
''', solution='''    stack = []
    for x in arr:
        if not stack or x >= stack[-1]:
            stack.append(x)
        else:
            top = stack.pop()
            while stack and stack[-1] > x:
                stack.pop()
            stack.append(top)
    return len(stack)
''', tests=["([5, 4, 3, 2, 1],)", "([2, 1, 3, 4, 4],)", "([],)", "([1, 1, 1],)", "([1, 0, 1, 3, 2],)", "([4, 2, 2, 1, 1],)", "([0, 3, 0, 3, 2],)", "([1, 2, 3, 0, 4],)", "([2, 0, 3, 1, 5, 5, 4, 6],)"],
mutants=[("if not stack or x >= stack[-1]:", "if not stack or x > stack[-1]:"), ("while stack and stack[-1] > x:", "while stack and stack[-1] >= x:"), ("            stack.append(top)\n", "")]))

P.append(dict(id="hard_072", entry="word_break_all", prompt='''from typing import List


def word_break_all(s: str, words: List[str]) -> List[str]:
    """Return every way to split the non-empty s into a sequence of dictionary words (words may be reused), each written
    as the words joined by single spaces; the list is sorted.
    >>> word_break_all("catsanddog", ["cat", "cats", "and", "sand", "dog"])
    ['cat sand dog', 'cats and dog']
    >>> word_break_all("catsandog", ["cats", "dog", "sand", "and", "cat"])
    []
    """
''', solution='''    from functools import lru_cache
    ws = set(words)
    @lru_cache(maxsize=None)
    def go(i):
        if i == len(s):
            return [""]
        out = []
        for j in range(i + 1, len(s) + 1):
            if s[i:j] in ws:
                for rest in go(j):
                    out.append(s[i:j] + (" " + rest if rest else ""))
        return out
    return sorted(go(0))
''', tests=["('catsanddog', ['cat', 'cats', 'and', 'sand', 'dog'])", "('catsandog', ['cats', 'dog', 'sand', 'and', 'cat'])", "('a', ['a'])", "('aaaa', ['a', 'aa'])",
            "('pineapplepenapple', ['apple', 'pen', 'applepen', 'pine', 'pineapple'])", "('abc', ['b', 'c'])", "('ab', ['a', 'b', 'ab'])"],
mutants=[("for j in range(i + 1, len(s) + 1):", "for j in range(i + 1, len(s)):"), ("out.append(s[i:j] + (\" \" + rest if rest else \"\"))", "out.append(s[i:j] + \" \" + rest)")]))

P.append(dict(id="hard_073", entry="islands_after_adds", prompt='''from typing import List, Tuple


def islands_after_adds(m: int, n: int, positions: List[Tuple[int, int]]) -> List[int]:
    """An m x n grid starts as all water. positions turns cells into land one at a time (a cell may be listed again, which
    changes nothing). Return the number of islands (groups of land cells connected up, down, left or right) after each
    step.
    >>> islands_after_adds(3, 3, [(0, 0), (0, 1), (1, 2), (2, 1)])
    [1, 1, 2, 3]
    """
''', solution='''    parent = {}; count = 0; out = []
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for r, c in positions:
        if (r, c) in parent:
            out.append(count)
            continue
        parent[(r, c)] = (r, c); count += 1
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (r + dr, c + dc)
            if nb in parent:
                a, b = find((r, c)), find(nb)
                if a != b:
                    parent[a] = b; count -= 1
        out.append(count)
    return out
''', tests=["(3, 3, [(0, 0), (0, 1), (1, 2), (2, 1)])", "(1, 1, [])", "(1, 1, [(0, 0), (0, 0)])", "(3, 3, [(0, 0), (0, 2), (2, 0), (2, 2), (1, 1), (0, 1), (1, 0), (1, 2), (2, 1)])",
            "(2, 2, [(0, 0), (1, 1), (0, 1), (1, 0)])", "(4, 4, [(0, 0), (0, 0), (3, 3), (3, 3), (1, 1), (0, 1), (2, 2), (2, 3)])"],
mutants=[("        if (r, c) in parent:\n            out.append(count)\n            continue\n", ""), ("                if a != b:\n                    parent[a] = b; count -= 1", "                parent[a] = b; count -= 1")]))

P.append(dict(id="hard_074", entry="min_semesters", prompt='''from typing import List, Tuple


def min_semesters(n: int, prereqs: List[Tuple[int, int]], k: int) -> int:
    """Courses are 1..n (n <= 13); (a, b) means course a must be finished in an earlier semester than course b. At most k
    courses can be taken per semester. Return the fewest semesters to take all courses (the prerequisites have no cycle).
    >>> min_semesters(4, [(2, 1), (3, 1), (1, 4)], 2)
    3
    >>> min_semesters(5, [(2, 1), (3, 1), (4, 1), (1, 5)], 2)
    4
    """
''', solution='''    from itertools import combinations
    pre = [0] * n
    for a, b in prereqs:
        pre[b - 1] |= 1 << (a - 1)
    full = (1 << n) - 1; dist = {0: 0}; frontier = [0]; sem = 0
    while frontier and full not in dist:
        sem += 1; nxt = []
        for mask in frontier:
            avail = [i for i in range(n) if not mask >> i & 1 and pre[i] & mask == pre[i]]
            choices = [avail] if len(avail) <= k else combinations(avail, k)
            for ch in choices:
                nm = mask
                for i in ch:
                    nm |= 1 << i
                if nm not in dist:
                    dist[nm] = sem; nxt.append(nm)
        frontier = nxt
    return dist[full]
''', tests=["(4, [(2, 1), (3, 1), (1, 4)], 2)", "(5, [(2, 1), (3, 1), (4, 1), (1, 5)], 2)", "(0, [], 3)", "(3, [], 1)", "(3, [], 5)", "(11, [], 2)",
            "(12, [(1, 2), (1, 3), (7, 5), (7, 6), (4, 8), (8, 9), (9, 10), (10, 11), (11, 12)], 2)", "(6, [(1, 4), (2, 4), (3, 4), (4, 5), (4, 6)], 2)",
            "(9, [(4, 8), (3, 6), (6, 8), (7, 6), (4, 2), (4, 1), (4, 7), (3, 7), (5, 2), (5, 9), (3, 4), (6, 9), (5, 7)], 2)"],
time_mult=3,
mutants=[("choices = [avail] if len(avail) <= k else combinations(avail, k)", "choices = [avail] if len(avail) <= k else [avail[:k]]"),
         ("avail = [i for i in range(n) if not mask >> i & 1 and pre[i] & mask == pre[i]]", "avail = [i for i in range(n) if not mask >> i & 1 and (pre[i] == 0 or pre[i] & mask)]")]))

P.append(dict(id="hard_075", entry="is_perfect_cover", prompt='''from typing import List, Tuple


def is_perfect_cover(rects: List[Tuple[int, int, int, int]]) -> bool:
    """rects are axis-aligned rectangles (x1, y1, x2, y2) with x1 < x2 and y1 < y2. Return True if together they cover one
    rectangle exactly: no gaps and no overlapping area. An empty list gives False.
    >>> is_perfect_cover([(1, 1, 3, 3), (3, 1, 4, 2), (3, 2, 4, 4), (1, 3, 2, 4), (2, 3, 3, 4)])
    True
    >>> is_perfect_cover([(1, 1, 2, 3), (1, 3, 2, 4), (3, 1, 4, 2), (3, 2, 4, 4)])
    False
    """
''', solution='''    if not rects:
        return False
    area = 0; corners = set()
    for x1, y1, x2, y2 in rects:
        area += (x2 - x1) * (y2 - y1)
        for p in ((x1, y1), (x1, y2), (x2, y1), (x2, y2)):
            corners ^= {p}
    X1 = min(r[0] for r in rects); Y1 = min(r[1] for r in rects); X2 = max(r[2] for r in rects); Y2 = max(r[3] for r in rects)
    return area == (X2 - X1) * (Y2 - Y1) and corners == {(X1, Y1), (X1, Y2), (X2, Y1), (X2, Y2)}
''', tests=["([(1, 1, 3, 3), (3, 1, 4, 2), (3, 2, 4, 4), (1, 3, 2, 4), (2, 3, 3, 4)],)", "([(1, 1, 2, 3), (1, 3, 2, 4), (3, 1, 4, 2), (3, 2, 4, 4)],)", "([],)", "([(0, 0, 5, 5)],)",
            "([(1, 1, 3, 3), (3, 1, 4, 2), (1, 3, 2, 4), (3, 2, 4, 4)],)", "([(1, 1, 3, 3), (3, 1, 4, 2), (1, 3, 2, 4), (2, 2, 4, 4)],)", "([(0, 0, 1, 1), (0, 0, 1, 1), (1, 1, 2, 2), (1, 1, 2, 2)],)",
            "([(0, 0, 4, 1), (7, 0, 8, 2), (6, 2, 8, 3), (5, 1, 6, 3), (4, 0, 5, 1), (6, 0, 7, 2), (4, 2, 5, 3), (2, 1, 4, 3), (0, 1, 2, 2), (0, 2, 2, 3), (4, 1, 5, 2), (5, 0, 6, 1)],)",
            "([(0, 0, 2, 1), (0, 1, 1, 2), (1, 1, 2, 2), (0, 0, 2, 2)],)", "([(0, 0, 2, 2), (0, 0, 1, 1), (0, 0, 1, 1)],)", "([(0, 3, 2, 4), (0, 2, 2, 4), (2, 2, 4, 3)],)"],
mutants=[("return area == (X2 - X1) * (Y2 - Y1) and corners ==", "return corners =="), ("and corners == {(X1, Y1), (X1, Y2), (X2, Y1), (X2, Y2)}", "and len(corners) == 4")]))
