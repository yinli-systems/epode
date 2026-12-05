# EpodeCode medium 026-050 (2026-12-05). Original problems (classic ideas with their own specification); format: see build_codegen.py.
P = []

P.append(dict(id="medium_026", entry="eval_postfix", prompt='''from typing import List


def eval_postfix(tokens: List[str]) -> int:
    """Evaluate an integer expression in postfix (reverse Polish) notation.
    Binary operators: + - * / %, where / divides and truncates toward zero and % is Python's modulo.
    The unary operator "neg" negates the top value. Every other token is an integer literal (it may be negative).
    >>> eval_postfix(["3", "4", "+", "2", "*"])
    14
    >>> eval_postfix(["7", "-2", "/"])
    -3
    >>> eval_postfix(["5", "neg", "3", "%"])
    1
    """
''', solution='''    st = []
    for t in tokens:
        if t == "neg":
            st.append(-st.pop())
        elif t in ("+", "-", "*", "/", "%"):
            b = st.pop(); a = st.pop()
            if t == "+": st.append(a + b)
            elif t == "-": st.append(a - b)
            elif t == "*": st.append(a * b)
            elif t == "/": st.append(int(a / b))
            else: st.append(a % b)
        else:
            st.append(int(t))
    return st[-1]
''', tests=["(['3', '4', '+', '2', '*'],)", "(['7', '-2', '/'],)", "(['5', 'neg', '3', '%'],)", "(['42'],)", "(['10', '3', '-', '4', '/'],)",
            "(['-7', '2', '/'],)", "(['2', '3', '4', '*', '+', 'neg'],)", "(['9', '4', '%', '2', '*', '1', '-'],)"],
mutants=[("st.append(int(a / b))", "st.append(a // b)"), ("b = st.pop(); a = st.pop()", "a = st.pop(); b = st.pop()")]))

P.append(dict(id="medium_027", entry="lcs_letters", prompt='''def lcs_letters(a: str, b: str) -> int:
    """Length of the longest common subsequence of a and b, comparing letters case-insensitively and ignoring every
    character that is not a letter (spaces, digits, punctuation are removed first).
    >>> lcs_letters("Hello, World", "yellow word")
    8
    >>> lcs_letters("", "abc")
    0
    """
''', solution='''    x = [c.lower() for c in a if c.isalpha()]
    y = [c.lower() for c in b if c.isalpha()]
    prev = [0] * (len(y) + 1)
    for i in range(1, len(x) + 1):
        cur = [0] * (len(y) + 1)
        for j in range(1, len(y) + 1):
            cur[j] = prev[j - 1] + 1 if x[i - 1] == y[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]
''', tests=["('Hello, World', 'yellow word')", "('', 'abc')", "('ABC', 'abc')", "('a1b2c3', 'cba')", "('xyz', 'abc')",
            "('The quick brown fox', 'tHe QuiCk BroWn FoX')", "('agcat', 'gac')", "('aaaa', 'aa')"],
mutants=[("c.lower() for c in a if c.isalpha()", "c for c in a if c.isalpha()"), ("prev[j - 1] + 1", "prev[j] + 1")]))

P.append(dict(id="medium_028", entry="min_coins_limited", prompt='''from typing import List


def min_coins_limited(coins: List[int], counts: List[int], amount: int) -> int:
    """Smallest number of coins that add up to exactly `amount`, where coin value coins[i] may be used at most counts[i]
    times. Return -1 if it is impossible. amount 0 needs 0 coins.
    >>> min_coins_limited([1, 5, 10], [10, 1, 1], 17)
    4
    >>> min_coins_limited([5, 3], [1, 1], 7)
    -1
    """
''', solution='''    INF = float("inf")
    best = [0] + [INF] * amount
    for c, n in zip(coins, counts):
        for _ in range(n):
            changed = False
            for s in range(amount, c - 1, -1):
                if best[s - c] + 1 < best[s]:
                    best[s] = best[s - c] + 1; changed = True
            if not changed:
                break
    return best[amount] if best[amount] != INF else -1
''', tests=["([1, 5, 10], [10, 1, 1], 17)", "([5, 3], [1, 1], 7)", "([2], [3], 0)", "([2, 3], [2, 2], 10)", "([7], [10], 50)",
            "([1, 2, 5], [3, 2, 1], 11)", "([4, 3, 1], [1, 2, 5], 6)", "([10, 6, 1], [2, 2, 3], 12)"],
mutants=[("for s in range(amount, c - 1, -1):", "for s in range(c, amount + 1):"), ("return best[amount] if best[amount] != INF else -1", "return best[amount] if best[amount] != INF else 0")]))

P.append(dict(id="medium_029", entry="grid_paths", prompt='''from typing import List


def grid_paths(grid: List[str]) -> int:
    """grid is a list of equal-length strings of '.' (open) and '#' (blocked). Count the paths from the top-left cell to the
    bottom-right cell that move only right or down and never enter a blocked cell, modulo 1_000_000_007.
    If either corner is blocked the answer is 0.
    >>> grid_paths(["...", ".#.", "..."])
    2
    >>> grid_paths(["#"])
    0
    """
''', solution='''    MOD = 1_000_000_007
    rows, cols = len(grid), len(grid[0])
    dp = [0] * cols
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == "#":
                dp[c] = 0
            elif r == 0 and c == 0:
                dp[c] = 1
            elif c > 0:
                dp[c] = (dp[c] + dp[c - 1]) % MOD
    return dp[-1]
''', tests=["(['...', '.#.', '...'],)", "(['#'],)", "(['.'],)", "(['....'],)", "(['..', '..'],)", "(['.#', '..'],)",
            "(['.' * 40] * 40,)", "(['...', '...', '..#'],)", "(['.....', '.#.#.', '.....'],)"],
mutants=[("dp[c] = (dp[c] + dp[c - 1]) % MOD", "dp[c] = dp[c] + dp[c - 1]"), ("if grid[r][c] == \"#\":\n                dp[c] = 0", "if grid[r][c] == \"#\":\n                pass")]))

P.append(dict(id="medium_030", entry="weighted_edit_distance", prompt='''def weighted_edit_distance(a: str, b: str, insert_cost: int, delete_cost: int, replace_cost: int) -> int:
    """Minimum total cost to turn a into b with single-character insertions, deletions and replacements, each with its own
    cost (replacing a character by the same character is free).
    >>> weighted_edit_distance("kitten", "sitting", 1, 1, 1)
    3
    >>> weighted_edit_distance("abc", "abd", 1, 1, 5)
    2
    """
''', solution='''    m, n = len(a), len(b)
    prev = [j * insert_cost for j in range(n + 1)]
    for i in range(1, m + 1):
        cur = [i * delete_cost] + [0] * n
        for j in range(1, n + 1):
            rep = prev[j - 1] + (0 if a[i - 1] == b[j - 1] else replace_cost)
            cur[j] = min(rep, prev[j] + delete_cost, cur[j - 1] + insert_cost)
        prev = cur
    return prev[n]
''', tests=["('kitten', 'sitting', 1, 1, 1)", "('abc', 'abd', 1, 1, 5)", "('', 'abc', 2, 3, 4)", "('abc', '', 2, 3, 4)", "('same', 'same', 9, 9, 9)",
            "('abcdef', 'azced', 1, 2, 1)", "('flaw', 'lawn', 3, 1, 2)", "('aaaa', 'bbbb', 1, 1, 3)"],
mutants=[("prev = [j * insert_cost for j in range(n + 1)]", "prev = [j * delete_cost for j in range(n + 1)]"),
         ("cur[j] = min(rep, prev[j] + delete_cost, cur[j - 1] + insert_cost)", "cur[j] = min(rep, prev[j] + insert_cost, cur[j - 1] + delete_cost)")]))

P.append(dict(id="medium_031", entry="next_arrangement", prompt='''def next_arrangement(s: str) -> str:
    """Return the next string, in lexicographic order, that uses exactly the same characters as s (the next permutation).
    If s is already the last arrangement, return "".
    >>> next_arrangement("abdc")
    'acbd'
    >>> next_arrangement("cba")
    ''
    >>> next_arrangement("aab")
    'aba'
    """
''', solution='''    c = list(s)
    i = len(c) - 2
    while i >= 0 and c[i] >= c[i + 1]:
        i -= 1
    if i < 0:
        return ""
    j = len(c) - 1
    while c[j] <= c[i]:
        j -= 1
    c[i], c[j] = c[j], c[i]
    c[i + 1:] = reversed(c[i + 1:])
    return "".join(c)
''', tests=["('abdc',)", "('cba',)", "('aab',)", "('a',)", "('',)", "('ab',)", "('baa',)", "('12543',)", "('zzaz',)"],
mutants=[("while i >= 0 and c[i] >= c[i + 1]:", "while i >= 0 and c[i] > c[i + 1]:"), ("c[i + 1:] = reversed(c[i + 1:])", "c[i + 1:] = sorted(c[i + 1:], reverse=True)")]))

P.append(dict(id="medium_032", entry="count_decodings", prompt='''def count_decodings(digits: str, k: int) -> int:
    """A message over an alphabet of k symbols (2 <= k <= 99) was written as the 1-based symbol numbers 1..k, concatenated
    without separators and without leading zeros. Count the ways to split `digits` back into symbol numbers, modulo 1_000_000_007.
    >>> count_decodings("226", 26)
    3
    >>> count_decodings("226", 9)
    1
    >>> count_decodings("10", 26)
    1
    """
''', solution='''    MOD = 1_000_000_007
    n = len(digits)
    ways = [0] * (n + 1)
    ways[0] = 1
    for i in range(1, n + 1):
        if digits[i - 1] != "0" and int(digits[i - 1]) <= k:
            ways[i] = ways[i - 1]
        if i >= 2 and digits[i - 2] != "0" and int(digits[i - 2:i]) <= k:
            ways[i] = (ways[i] + ways[i - 2]) % MOD
    return ways[n] % MOD
''', tests=["('226', 26)", "('226', 9)", "('10', 26)", "('0', 26)", "('', 26)", "('1111111111', 26)", "('9999', 99)", "('101', 10)", "('27', 26)", "('1' * 60, 26)", "('99', 9)", "('1919', 19)"],
mutants=[("digits[i - 2] != \"0\" and int(digits[i - 2:i]) <= k", "int(digits[i - 2:i]) <= k"), ("int(digits[i - 1]) <= k", "int(digits[i - 1]) < k")]))

P.append(dict(id="medium_033", entry="days_until_warmer", prompt='''from typing import List


def days_until_warmer(temps: List[int], delta: int) -> List[int]:
    """For each day i, the number of days until a day whose temperature is at least temps[i] + delta (delta >= 1);
    0 if there is no such later day.
    >>> days_until_warmer([30, 31, 29, 33, 30], 2)
    [3, 2, 1, 0, 0]
    """
''', solution='''    n = len(temps)
    out = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            if temps[j] >= temps[i] + delta:
                out[i] = j - i
                break
    return out
''', tests=["([30, 31, 29, 33, 30], 2)", "([], 1)", "([5], 1)", "([1, 2, 3, 4], 1)", "([4, 3, 2, 1], 1)", "([10, 11, 12, 20], 5)",
            "([50, 40, 45, 52, 60], 10)", "(list(range(30)), 3)"],
mutants=[("if temps[j] >= temps[i] + delta:", "if temps[j] > temps[i] + delta:"), ("out[i] = j - i", "out[i] = j")]))

P.append(dict(id="medium_034", entry="most_frequent_values", prompt='''from typing import List


def most_frequent_values(nums: List[int], k: int) -> List[int]:
    """The k most frequent values of nums, most frequent first; ties are broken by the position of the value's first
    occurrence (earlier first). If there are fewer than k distinct values, return them all.
    >>> most_frequent_values([4, 1, 1, 4, 2, 4, 2, 3, 2], 2)
    [4, 2]
    """
''', solution='''    count, first = {}, {}
    for i, x in enumerate(nums):
        count[x] = count.get(x, 0) + 1
        first.setdefault(x, i)
    return sorted(count, key=lambda x: (-count[x], first[x]))[:k]
''', tests=["([4, 1, 1, 4, 2, 4, 2, 3, 2], 2)", "([], 3)", "([7], 1)", "([1, 2, 3], 5)", "([3, 3, 1, 1, 2, 2], 2)", "([5, 6, 6, 5, 7, 7, 7], 3)",
            "([0, -1, -1, 0, 0], 1)"],
mutants=[("key=lambda x: (-count[x], first[x])", "key=lambda x: (-count[x], x)"), ("[:k]", "[:k + 1]")]))

P.append(dict(id="medium_035", entry="zero_negative_lines", prompt='''from typing import List


def zero_negative_lines(matrix: List[List[int]]) -> List[List[int]]:
    """Return a new matrix in which every row and every column that contains a negative number in the ORIGINAL matrix
    is set to all zeros. The input is not modified.
    >>> zero_negative_lines([[1, 2, 3], [4, -5, 6], [7, 8, 9]])
    [[1, 0, 3], [0, 0, 0], [7, 0, 9]]
    """
''', solution='''    rows = {r for r, row in enumerate(matrix) for v in row if v < 0}
    cols = {c for row in matrix for c, v in enumerate(row) if v < 0}
    return [[0 if r in rows or c in cols else v for c, v in enumerate(row)] for r, row in enumerate(matrix)]
''', tests=["([[1, 2, 3], [4, -5, 6], [7, 8, 9]],)", "([],)", "([[1]],)", "([[-1]],)", "([[1, -2], [-3, 4]],)", "([[0, 1, 2], [3, 4, -1]],)",
            "([[5, 5, 5, 5], [5, 5, 5, 5], [5, -5, 5, 5]],)"],
mutants=[("if v < 0}", "if v <= 0}"), ("0 if r in rows or c in cols else v", "0 if r in rows and c in cols else v")]))

P.append(dict(id="medium_036", entry="count_segmentations", prompt='''from typing import List


def count_segmentations(s: str, words: List[str]) -> int:
    """Number of ways to split s into a sequence of dictionary words (words may repeat). The empty string has one
    segmentation. The dictionary may contain duplicates; they do not create extra ways.
    >>> count_segmentations("catsanddog", ["cat", "cats", "and", "sand", "dog"])
    2
    >>> count_segmentations("aaa", ["a", "aa"])
    3
    """
''', solution='''    vocab = set(words)
    ways = [0] * (len(s) + 1)
    ways[0] = 1
    for i in range(1, len(s) + 1):
        for j in range(i):
            if ways[j] and s[j:i] in vocab:
                ways[i] += ways[j]
    return ways[len(s)]
''', tests=["('catsanddog', ['cat', 'cats', 'and', 'sand', 'dog'])", "('aaa', ['a', 'aa'])", "('', ['a'])", "('abc', [])", "('abc', ['a', 'a', 'bc'])",
            "('pineapplepenapple', ['apple', 'pen', 'applepen', 'pine', 'pineapple'])", "('aaaaaaaaaa', ['a', 'aa', 'aaa'])", "('xyz', ['xy', 'z', 'x', 'yz'])"],
mutants=[("for j in range(i):", "for j in range(1, i):"), ("ways[i] += ways[j]", "ways[i] = ways[j]")]))

P.append(dict(id="medium_037", entry="longest_palindrome", prompt='''def longest_palindrome(s: str) -> str:
    """The longest substring of s that reads the same backwards. If several have the maximum length, return the one
    that starts first. The empty string gives "".
    >>> longest_palindrome("babad")
    'bab'
    >>> longest_palindrome("cbbd")
    'bb'
    """
''', solution='''    best = ""
    for center in range(2 * len(s) - 1):
        lo, hi = center // 2, center // 2 + center % 2
        while lo >= 0 and hi < len(s) and s[lo] == s[hi]:
            lo -= 1; hi += 1
        cand = s[lo + 1:hi]
        if len(cand) > len(best) or (len(cand) == len(best) and s.find(cand) < s.find(best)):
            best = cand
    return best
''', tests=["('babad',)", "('cbbd',)", "('',)", "('a',)", "('abcd',)", "('forgeeksskeegfor',)", "('abacdfgdcaba',)", "('aaaa',)", "('xyzzyabba',)"],
mutants=[("lo, hi = center // 2, center // 2 + center % 2", "lo, hi = center // 2, center // 2"),
         ("if len(cand) > len(best) or (len(cand) == len(best) and s.find(cand) < s.find(best)):", "if len(cand) >= len(best):")]))

P.append(dict(id="medium_038", entry="largest_island_perimeter", prompt='''from typing import List


def largest_island_perimeter(grid: List[str]) -> int:
    """grid: equal-length strings of '1' (land) and '0' (water). Islands are groups of land cells connected horizontally or
    vertically. Return the perimeter (number of unit edges between the island and water or the grid border) of the island
    with the most cells; if several islands share the maximum size, return the largest of their perimeters. 0 if no land.
    >>> largest_island_perimeter(["110", "010", "001"])
    8
    """
''', solution='''    R, C = len(grid), len(grid[0]) if grid else 0
    seen = set(); best = (0, 0)
    for r in range(R):
        for c in range(C):
            if grid[r][c] == "1" and (r, c) not in seen:
                stack = [(r, c)]; seen.add((r, c)); size = per = 0
                while stack:
                    y, x = stack.pop(); size += 1
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < R and 0 <= nx < C and grid[ny][nx] == "1":
                            if (ny, nx) not in seen:
                                seen.add((ny, nx)); stack.append((ny, nx))
                        else:
                            per += 1
                best = max(best, (size, per))
    return best[1]
''', tests=["(['110', '010', '001'],)", "([],)", "(['000'],)", "(['1'],)", "(['11', '11'],)", "(['101', '000', '111'],)", "(['1110', '1010', '1110'],)",
            "(['10', '01'],)"],
mutants=[("best = max(best, (size, per))", "best = max(best, (per, size))"), ("for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):", "for dy, dx in ((1, 0), (0, 1)):")]))

P.append(dict(id="medium_039", entry="smallest_topo_order", prompt='''from typing import List, Tuple


def smallest_topo_order(n: int, edges: List[Tuple[int, int]]) -> List[int]:
    """Tasks are numbered 0..n-1; an edge (a, b) means a must come before b. Return the lexicographically smallest order
    of all tasks that respects every edge, or [] if there is a cycle.
    >>> smallest_topo_order(4, [(2, 0), (1, 0), (3, 1)])
    [2, 3, 1, 0]
    >>> smallest_topo_order(2, [(0, 1), (1, 0)])
    []
    """
''', solution='''    import heapq
    indeg = [0] * n; out = [[] for _ in range(n)]
    for a, b in edges:
        out[a].append(b); indeg[b] += 1
    heap = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap); order = []
    while heap:
        v = heapq.heappop(heap); order.append(v)
        for w in out[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                heapq.heappush(heap, w)
    return order if len(order) == n else []
''', tests=["(4, [(2, 0), (1, 0), (3, 1)])", "(2, [(0, 1), (1, 0)])", "(0, [])", "(3, [])", "(5, [(4, 3), (3, 2), (2, 1), (1, 0)])", "(3, [(0, 1), (0, 2)])",
            "(6, [(5, 0), (4, 0), (5, 2), (2, 3), (3, 1), (4, 1)])", "(3, [(0, 0)])"],
mutants=[("v = heapq.heappop(heap); order.append(v)", "v = heap.pop(); order.append(v)"), ("return order if len(order) == n else []", "return order")]))

P.append(dict(id="medium_040", entry="maze_steps", prompt='''from typing import List


def maze_steps(maze: List[str]) -> int:
    """maze: equal-length strings with '#' walls, '.' floor, one 'S' (start) and one 'E' (exit). Moving one cell up, down,
    left or right costs one step. Return the fewest steps from S to E, or -1 if E cannot be reached.
    >>> maze_steps(["S.#", ".##", "..E"])
    4
    """
''', solution='''    from collections import deque
    R, C = len(maze), len(maze[0])
    start = next((r, c) for r in range(R) for c in range(C) if maze[r][c] == "S")
    dist = {start: 0}; q = deque([start])
    while q:
        r, c = q.popleft()
        if maze[r][c] == "E":
            return dist[(r, c)]
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < R and 0 <= nc < C and maze[nr][nc] != "#" and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1; q.append((nr, nc))
    return -1
''', tests=["(['S.#', '.##', '..E'],)", "(['SE'],)", "(['S#E'],)", "(['S....', '####.', 'E....'],)", "(['S.', '#.', 'E.'],)", "(['S', '.', '.', 'E'],)",
            "(['S...', '.##.', '.#E.', '....'],)", "(['S' + '.' * 9] + ['.' * 10] * 8 + ['.' * 9 + 'E'],)",
            "(['S.......', '.######.', '........', '.######.', '.......E'],)"],
mutants=[("r, c = q.popleft()", "r, c = q.pop()"), ("maze[nr][nc] != \"#\"", "maze[nr][nc] == \".\"")]))

P.append(dict(id="medium_041", entry="lru_trace", prompt='''from typing import List, Tuple


def lru_trace(capacity: int, ops: List[Tuple]) -> List[int]:
    """Simulate a least-recently-used cache of the given capacity (>= 1). ops are ("put", key, value) or ("get", key).
    A get returns the stored value (and makes the key most recently used) or -1 if absent; a put stores or updates the key,
    makes it most recently used, and evicts the least recently used key if the cache is over capacity.
    Return the results of the get operations in order.
    >>> lru_trace(2, [("put", 1, 1), ("put", 2, 2), ("get", 1), ("put", 3, 3), ("get", 2), ("get", 3)])
    [1, -1, 3]
    """
''', solution='''    from collections import OrderedDict
    cache = OrderedDict(); out = []
    for op in ops:
        if op[0] == "get":
            k = op[1]
            if k in cache:
                cache.move_to_end(k); out.append(cache[k])
            else:
                out.append(-1)
        else:
            _, k, v = op
            cache[k] = v; cache.move_to_end(k)
            if len(cache) > capacity:
                cache.popitem(last=False)
    return out
''', tests=["(2, [('put', 1, 1), ('put', 2, 2), ('get', 1), ('put', 3, 3), ('get', 2), ('get', 3)])", "(1, [('get', 5)])",
            "(1, [('put', 1, 10), ('put', 2, 20), ('get', 1), ('get', 2)])", "(2, [('put', 1, 1), ('put', 1, 5), ('put', 2, 2), ('put', 3, 3), ('get', 1)])",
            "(3, [('put', 'a', 1), ('put', 'b', 2), ('get', 'a'), ('put', 'c', 3), ('put', 'd', 4), ('get', 'b'), ('get', 'a')])", "(2, [])"],
mutants=[("cache.move_to_end(k); out.append(cache[k])", "out.append(cache[k])"), ("cache.popitem(last=False)", "cache.popitem(last=True)")]))

P.append(dict(id="medium_042", entry="max_overlap", prompt='''from typing import List, Tuple


def max_overlap(intervals: List[Tuple[int, int]]) -> int:
    """intervals are half-open [start, end) with start < end. Return the largest number of intervals that contain some
    common point. An interval ending at t does not overlap one starting at t.
    >>> max_overlap([(1, 4), (2, 5), (4, 6), (7, 8)])
    2
    """
''', solution='''    ev = []
    for s, e in intervals:
        ev.append((s, 1)); ev.append((e, -1))
    ev.sort(key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in ev:
        cur += d; best = max(best, cur)
    return best
''', tests=["([(1, 4), (2, 5), (4, 6), (7, 8)],)", "([],)", "([(0, 1)],)", "([(1, 2), (2, 3), (3, 4)],)", "([(1, 10), (2, 9), (3, 8), (4, 7)],)",
            "([(5, 6), (5, 6), (5, 6)],)", "([(1, 5), (5, 10), (2, 6), (6, 7)],)"],
mutants=[("ev.sort(key=lambda x: (x[0], x[1]))", "ev.sort(key=lambda x: (x[0], -x[1]))"), ("cur += d; best = max(best, cur)", "cur += d; best = max(best, cur - 1)")]))

P.append(dict(id="medium_043", entry="fewest_hops", prompt='''from typing import List


def fewest_hops(reach: List[int]) -> int:
    """From index i you may hop to any index i+1 .. i+reach[i] (reach[i] >= 0). Starting at index 0, return the fewest hops
    needed to land on the last index, or -1 if it cannot be reached. A list of length 1 needs 0 hops.
    >>> fewest_hops([2, 3, 1, 1, 4])
    2
    >>> fewest_hops([3, 2, 1, 0, 4])
    -1
    """
''', solution='''    n = len(reach)
    hops, end, far = 0, 0, 0
    for i in range(n - 1):
        if i > far:
            return -1
        far = max(far, i + reach[i])
        if i == end:
            if far <= i:
                return -1
            hops += 1; end = far
            if end >= n - 1:
                return hops
    return hops if end >= n - 1 else -1
''', tests=["([2, 3, 1, 1, 4],)", "([3, 2, 1, 0, 4],)", "([0],)", "([1, 1, 1, 1],)", "([5, 0, 0, 0, 0, 0],)", "([1, 0, 1],)", "([2, 0, 2, 0, 1],)",
            "([1] * 50,)"],
mutants=[("far = max(far, i + reach[i])", "far = i + reach[i]"), ("hops += 1; end = far", "hops += 1; end = i + reach[i]")]))

P.append(dict(id="medium_044", entry="products_except_self", prompt='''from typing import List


def products_except_self(nums: List[int]) -> List[int]:
    """Return a list whose i-th element is the product of all elements of nums except nums[i] (without dividing).
    The product over an empty set is 1.
    >>> products_except_self([1, 2, 3, 4])
    [24, 12, 8, 6]
    >>> products_except_self([2, 0, 3])
    [0, 6, 0]
    """
''', solution='''    n = len(nums)
    out = [1] * n
    left = 1
    for i in range(n):
        out[i] = left; left *= nums[i]
    right = 1
    for i in range(n - 1, -1, -1):
        out[i] *= right; right *= nums[i]
    return out
''', tests=["([1, 2, 3, 4],)", "([2, 0, 3],)", "([],)", "([5],)", "([0, 0, 2],)", "([-1, 2, -3, 4],)", "([1, 1, 1, 1, 1],)", "([3, 7],)"],
mutants=[("out[i] = left; left *= nums[i]", "left *= nums[i]; out[i] = left"), ("for i in range(n - 1, -1, -1):", "for i in range(n - 1, 0, -1):")]))

P.append(dict(id="medium_045", entry="count_target_subarrays", prompt='''from typing import List


def count_target_subarrays(nums: List[int], target: int) -> int:
    """Number of non-empty contiguous subarrays of nums whose sum equals target (nums may contain negatives and zeros).
    >>> count_target_subarrays([1, 1, 1], 2)
    2
    >>> count_target_subarrays([1, -1, 0], 0)
    3
    """
''', solution='''    seen = {0: 1}; s = total = 0
    for x in nums:
        s += x
        total += seen.get(s - target, 0)
        seen[s] = seen.get(s, 0) + 1
    return total
''', tests=["([1, 1, 1], 2)", "([1, -1, 0], 0)", "([], 0)", "([5], 5)", "([0, 0, 0], 0)", "([3, 4, 7, 2, -3, 1, 4, 2], 7)", "([1, 2, 3], 7)", "([-2, 2, -2, 2], 0)"],
mutants=[("seen = {0: 1}; s = total = 0", "seen = {}; s = total = 0"), ("total += seen.get(s - target, 0)", "total += seen.get(target - s, 0)")]))

P.append(dict(id="medium_046", entry="gray_sequence", prompt='''from typing import List


def gray_sequence(n: int) -> List[str]:
    """The reflected binary Gray code of width n (n >= 1) as a list of 2**n bit strings: start with "0"*n and build it by
    prefixing "0" to the sequence of width n-1 and "1" to its reverse.
    >>> gray_sequence(2)
    ['00', '01', '11', '10']
    """
''', solution='''    seq = ["0", "1"]
    for _ in range(n - 1):
        seq = ["0" + s for s in seq] + ["1" + s for s in reversed(seq)]
    return seq
''', tests=["(1,)", "(2,)", "(3,)", "(4,)", "(6,)"],
mutants=[("[\"1\" + s for s in reversed(seq)]", "[\"1\" + s for s in seq]"), ("seq = [\"0\" + s for s in seq]", "seq = [s + \"0\" for s in seq]")]))

P.append(dict(id="medium_047", entry="spiral_fill", prompt='''from typing import List


def spiral_fill(rows: int, cols: int) -> List[List[int]]:
    """A rows x cols matrix filled with 1, 2, ..., rows*cols in clockwise spiral order starting at the top-left corner.
    >>> spiral_fill(3, 4)
    [[1, 2, 3, 4], [10, 11, 12, 5], [9, 8, 7, 6]]
    """
''', solution='''    m = [[0] * cols for _ in range(rows)]
    top, bottom, left, right = 0, rows - 1, 0, cols - 1
    k = 1
    while top <= bottom and left <= right:
        for c in range(left, right + 1):
            m[top][c] = k; k += 1
        for r in range(top + 1, bottom + 1):
            m[r][right] = k; k += 1
        if top < bottom:
            for c in range(right - 1, left - 1, -1):
                m[bottom][c] = k; k += 1
        if left < right:
            for r in range(bottom - 1, top, -1):
                m[r][left] = k; k += 1
        top += 1; bottom -= 1; left += 1; right -= 1
    return m
''', tests=["(3, 4)", "(1, 1)", "(1, 5)", "(5, 1)", "(4, 4)", "(2, 3)", "(5, 3)"],
mutants=[("if top < bottom:", "if True:"), ("for r in range(bottom - 1, top, -1):", "for r in range(bottom - 1, top - 1, -1):")]))

P.append(dict(id="medium_048", entry="merge_sorted_lists", prompt='''from typing import List


def merge_sorted_lists(lists: List[List[int]]) -> List[int]:
    """Merge several ascending lists into one ascending list (duplicates kept).
    >>> merge_sorted_lists([[1, 4, 5], [1, 3, 4], [2, 6]])
    [1, 1, 2, 3, 4, 4, 5, 6]
    """
''', solution='''    import heapq
    heap = [(lst[0], i, 0) for i, lst in enumerate(lists) if lst]
    heapq.heapify(heap); out = []
    while heap:
        v, i, j = heapq.heappop(heap); out.append(v)
        if j + 1 < len(lists[i]):
            heapq.heappush(heap, (lists[i][j + 1], i, j + 1))
    return out
''', tests=["([[1, 4, 5], [1, 3, 4], [2, 6]],)", "([],)", "([[], []],)", "([[1, 2, 3]],)", "([[5], [1], [3]],)", "([[-3, 0, 0], [-5, 10], [0]],)",
            "([[i for i in range(0, 60, 3)], [i for i in range(1, 60, 4)], [i for i in range(2, 60, 5)]],)"],
mutants=[("if j + 1 < len(lists[i]):", "if j + 1 < len(lists[i]) - 1:"), ("heap = [(lst[0], i, 0) for i, lst in enumerate(lists) if lst]", "heap = [(lst[0], i, 0) for i, lst in enumerate(lists) if len(lst) > 1]")]))

P.append(dict(id="medium_049", entry="first_fit_bins", prompt='''from typing import List


def first_fit_bins(items: List[int], capacity: int) -> int:
    """Pack items (each 1 <= item <= capacity) into bins of the given capacity with the first-fit rule: take the items in
    the given order and put each into the first opened bin with enough room left, opening a new bin if none fits.
    Return the number of bins used.
    >>> first_fit_bins([4, 8, 1, 4, 2, 1], 10)
    2
    """
''', solution='''    room = []
    for it in items:
        for i, r in enumerate(room):
            if r >= it:
                room[i] = r - it
                break
        else:
            room.append(capacity - it)
    return len(room)
''', tests=["([4, 8, 1, 4, 2, 1], 10)", "([], 5)", "([5, 5, 5], 5)", "([2, 5, 4, 7, 1, 3, 8], 10)", "([1] * 25, 10)", "([6, 6, 4, 4], 10)",
            "([9, 2, 2, 2, 2, 9], 10)"],
mutants=[("if r >= it:", "if r > it:"), ("for i, r in enumerate(room):", "for i, r in list(enumerate(room))[-1:]:")]))

P.append(dict(id="medium_050", entry="describe_duration", prompt='''def describe_duration(seconds: int) -> str:
    """Describe a non-negative number of seconds in days, hours, minutes and seconds, largest unit first, skipping zero
    units, with singular/plural words, joined by ", " except that the last two parts are joined by " and ".
    0 seconds is "now".
    >>> describe_duration(3662)
    '1 hour, 1 minute and 2 seconds'
    >>> describe_duration(86400)
    '1 day'
    >>> describe_duration(0)
    'now'
    """
''', solution='''    if seconds == 0:
        return "now"
    parts = []
    for name, size in (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)):
        q, seconds = divmod(seconds, size)
        if q:
            parts.append(f"{q} {name}" + ("s" if q > 1 else ""))
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
''', tests=["(3662,)", "(86400,)", "(0,)", "(1,)", "(62,)", "(120,)", "(90061,)", "(172800 + 7200 + 1,)", "(59,)"],
mutants=[("(\"s\" if q > 1 else \"\")", "(\"s\" if q >= 1 else \"\")"), ("\", \".join(parts[:-1]) + \" and \" + parts[-1]", "\" and \".join(parts)")]))
