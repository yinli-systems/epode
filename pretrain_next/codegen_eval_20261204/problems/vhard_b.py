# EpodeCode very hard 026-050 (2026-12-05). Original problems (classic ideas or real-world tasks with their own specification);
# format: see build_codegen.py. Prompts and solutions are raw strings (backslashes kept as written).
P = []

P.append(dict(id="vhard_026", entry="word_ladder_all_shortest", prompt=r'''from typing import List


def word_ladder_all_shortest(begin: str, end: str, words: List[str]) -> List[List[str]]:
    """Return every shortest sequence begin -> ... -> end in which consecutive words differ in exactly one letter and
    every word after begin is in `words` (all words are lower case and of equal length). The sequences are returned
    sorted; [] if end cannot be reached, [[begin]] if begin == end.
    >>> word_ladder_all_shortest("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"])
    [['hit', 'hot', 'dot', 'dog', 'cog'], ['hit', 'hot', 'lot', 'log', 'cog']]
    """
''', solution=r'''    vocab = set(words)
    if begin == end:
        return [[begin]]
    if end not in vocab:
        return []
    parents = {begin: []}; layer = {begin}; found = False
    while layer and not found:
        nxt = {}
        for w in layer:
            for i in range(len(w)):
                for ch in "abcdefghijklmnopqrstuvwxyz":
                    nw = w[:i] + ch + w[i + 1:]
                    if nw in vocab and nw not in parents:
                        nxt.setdefault(nw, []).append(w)
        parents.update(nxt)
        found = end in nxt
        layer = set(nxt)
    if not found:
        return []
    out = []
    def back(w, acc):
        if w == begin:
            out.append([begin] + acc[::-1])
            return
        for p in parents[w]:
            back(p, acc + [w])
    back(end, [])
    return sorted(out)
''', tests=["('hit', 'cog', ['hot', 'dot', 'dog', 'lot', 'log', 'cog'])", "('hit', 'cog', ['hot', 'dot', 'dog', 'lot', 'log'])", "('a', 'a', [])", "('a', 'c', ['a', 'b', 'c'])",
            "('red', 'tax', ['ted', 'tex', 'red', 'tax', 'tad', 'den', 'rex', 'pee'])", "('aaa', 'bbb', ['aab', 'aba', 'baa', 'abb', 'bab', 'bba', 'bbb'])", "('ab', 'cd', ['ad', 'cb', 'cd'])",
            "('cat', 'dog', ['cot', 'cog', 'dog', 'cag', 'dag', 'dat', 'dot'])"],
mutants=[("nxt.setdefault(nw, []).append(w)", "nxt.setdefault(nw, [w])"), ("found = end in nxt", "found = end in nxt and len(nxt) == 1"), ("if nw in vocab and nw not in parents:", "if nw in vocab and nw not in parents and nw not in nxt:")]))

P.append(dict(id="vhard_027", entry="strange_printer", prompt=r'''def strange_printer(s: str) -> int:
    """A printer works in turns; in each turn it prints one character repeated over any contiguous range of positions,
    overwriting what is there. Starting from a blank line of len(s) positions, return the fewest turns needed to produce
    s (len(s) <= 100).
    >>> strange_printer("aaabbb")
    2
    >>> strange_printer("aba")
    2
    """
''', solution=r'''    if not s:
        return 0
    t = [c for i, c in enumerate(s) if i == 0 or c != s[i - 1]]; n = len(t)
    dp = [[0] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        dp[i][i] = 1
        for j in range(i + 1, n):
            best = dp[i][j - 1] + 1
            for k in range(i, j):
                if t[k] == t[j]:
                    best = min(best, dp[i][k] + (dp[k + 1][j - 1] if k + 1 <= j - 1 else 0))
            dp[i][j] = best
    return dp[0][n - 1]
''', tests=["('aaabbb',)", "('aba',)", "('',)", "('z',)", "('abcabc',)", "('abacaba',)", "('tbgtgb',)", "('aabbccbbaa',)", "('abcdefedcba',)", "('ababababab',)",
            "('dddccbdbababaddcbcaabccdaccbdbdccbbabccaabbcbdcbdbbcadbbcddbbddbddcdcbcadcbbdbcbcbcbbcbbdcc',)"],
time_mult=2,
mutants=[("if t[k] == t[j]:", "if t[k] == t[j] and k == i:"), ("best = min(best, dp[i][k] + (dp[k + 1][j - 1] if k + 1 <= j - 1 else 0))", "best = min(best, dp[i][k] + (dp[k + 1][j - 1] if k + 1 <= j - 1 else 0) + 1)")]))

P.append(dict(id="vhard_028", entry="remove_boxes", prompt=r'''from typing import List


def remove_boxes(boxes: List[int]) -> int:
    """Boxes in a row have colours. Repeatedly remove a maximal group of k adjacent boxes of the same colour (boxes close
    up after a removal) for k * k points, until no boxes remain. Return the most points obtainable (len(boxes) <= 30).
    >>> remove_boxes([1, 3, 2, 2, 2, 3, 4, 3, 1])
    23
    >>> remove_boxes([1, 1, 1])
    9
    """
''', solution=r'''    from functools import lru_cache
    b = tuple(boxes)
    @lru_cache(maxsize=None)
    def dp(l, r, k):
        if l > r:
            return 0
        while l < r and b[l + 1] == b[l]:
            l += 1; k += 1
        best = (k + 1) ** 2 + dp(l + 1, r, 0)
        for m in range(l + 1, r + 1):
            if b[m] == b[l]:
                best = max(best, dp(l + 1, m - 1, 0) + dp(m, r, k + 1))
        return best
    return dp(0, len(b) - 1, 0)
''', tests=["([1, 3, 2, 2, 2, 3, 4, 3, 1],)", "([1, 1, 1],)", "([],)", "([5],)", "([1, 2, 1],)", "([1, 2, 1, 2, 1],)", "([3, 8, 8, 5, 3, 9, 2, 4, 4, 6, 5, 8, 4, 8, 6, 9, 6, 2, 8, 6],)",
            "([1, 2, 2, 1, 1, 1, 2, 1, 1, 2, 1, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 1, 2, 2, 2, 2, 1, 2, 1],)"],
time_mult=3,
mutants=[("best = (k + 1) ** 2 + dp(l + 1, r, 0)", "best = (k + 1) * 2 + dp(l + 1, r, 0)"), ("best = max(best, dp(l + 1, m - 1, 0) + dp(m, r, k + 1))", "best = max(best, dp(l + 1, m - 1, 0) + dp(m, r, k))")]))

P.append(dict(id="vhard_029", entry="cat_mouse_game", prompt=r'''from typing import List


def cat_mouse_game(graph: List[List[int]]) -> int:
    """graph is an undirected graph as adjacency lists. The mouse starts at node 1, the cat at node 2, and node 0 is a hole.
    They alternate moves, mouse first; each move goes to an adjacent node (passing is not allowed) and the cat may never
    enter the hole. The cat wins if it lands on the mouse's node, the mouse wins if it reaches the hole, and if a
    position (both locations and whose turn) repeats the game is a draw. With optimal play return 1 if the mouse wins,
    2 if the cat wins, 0 for a draw.
    >>> cat_mouse_game([[2, 5], [3], [0, 4, 5], [1, 4, 5], [2, 3], [0, 2, 3]])
    0
    >>> cat_mouse_game([[1, 3], [0], [3], [0, 2]])
    1
    """
''', solution=r'''    from collections import deque
    n = len(graph); DRAW, MOUSE, CAT = 0, 1, 2
    color = [[[DRAW] * 2 for _ in range(n)] for _ in range(n)]
    degree = [[[0, 0] for _ in range(n)] for _ in range(n)]
    for m in range(n):
        for c in range(n):
            degree[m][c][0] = len(graph[m]); degree[m][c][1] = len(graph[c]) - (0 in graph[c])
    q = deque()
    for c in range(1, n):
        for t in range(2):
            color[0][c][t] = MOUSE; q.append((0, c, t, MOUSE))
            color[c][c][t] = CAT; q.append((c, c, t, CAT))
    while q:
        m, c, t, res = q.popleft()
        if t == 1:
            prev = [(pm, c, 0) for pm in graph[m]]
        else:
            prev = [(m, pc, 1) for pc in graph[c] if pc != 0]
        for pm, pc, pt in prev:
            if color[pm][pc][pt] != DRAW:
                continue
            if (pt == 0 and res == MOUSE) or (pt == 1 and res == CAT):
                color[pm][pc][pt] = res; q.append((pm, pc, pt, res))
            else:
                degree[pm][pc][pt] -= 1
                if degree[pm][pc][pt] == 0:
                    color[pm][pc][pt] = res; q.append((pm, pc, pt, res))
    return color[1][2][0]
''', tests=["([[2, 5], [3], [0, 4, 5], [1, 4, 5], [2, 3], [0, 2, 3]],)", "([[1, 3], [0], [3], [0, 2]],)", "([[2], [2], [0, 1]],)", "([[1, 2], [0], [0]],)",
            "([[2, 3], [3, 4], [0, 4], [0, 1], [1, 2]],)", "([[3, 4], [3, 5], [3, 6], [0, 1, 2], [0, 5, 6], [1, 4], [2, 4]],)", "([[5, 6], [3, 4], [6], [1, 4, 5], [1, 3, 5], [0, 3, 4, 6], [0, 2, 5]],)",
            "([[2, 3, 4], [4], [0, 3], [0, 2], [0, 1]],)", "([[6], [4], [9], [5], [1, 5], [3, 4, 6], [0, 5, 10], [8, 9, 10], [7], [2, 7], [6, 7]],)"],
mutants=[("degree[m][c][1] = len(graph[c]) - (0 in graph[c])", "degree[m][c][1] = len(graph[c])"), ("prev = [(m, pc, 1) for pc in graph[c] if pc != 0]", "prev = [(m, pc, 1) for pc in graph[c]]"),
         ("if (pt == 0 and res == MOUSE) or (pt == 1 and res == CAT):", "if pt == 0 and res == MOUSE:")]))

P.append(dict(id="vhard_030", entry="sokoban_min_pushes", prompt=r'''from typing import List


def sokoban_min_pushes(grid: List[str]) -> int:
    """grid rows use '#' wall, '.' floor, 'S' the player, 'B' the box and 'T' the target (exactly one of each of S, B, T;
    they stand on floor). The player walks up, down, left or right on floor cells but not through the box; walking into
    the box pushes it one cell in the same direction if that cell is floor (not a wall and inside the grid). Return the
    fewest pushes that move the box onto T, or -1. Walking steps are free.
    >>> sokoban_min_pushes(["######", "#T####", "#..B.#", "#.##.#", "#...S#", "######"])
    3
    """
''', solution=r'''    from collections import deque
    R, C = len(grid), len(grid[0])
    for r in range(R):
        for c in range(C):
            if grid[r][c] == "S":
                sp = (r, c)
            elif grid[r][c] == "B":
                bp = (r, c)
            elif grid[r][c] == "T":
                tp = (r, c)
    def free(r, c):
        return 0 <= r < R and 0 <= c < C and grid[r][c] != "#"
    dist = {(bp, sp): 0}; dq = deque([(0, bp, sp)])
    while dq:
        d, b, p = dq.popleft()
        if d > dist[(b, p)]:
            continue
        if b == tp:
            return d
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (p[0] + dr, p[1] + dc)
            if not free(*q):
                continue
            if q == b:
                nb = (b[0] + dr, b[1] + dc)
                if not free(*nb):
                    continue
                if d + 1 < dist.get((nb, b), float("inf")):
                    dist[(nb, b)] = d + 1; dq.append((d + 1, nb, b))
            elif d < dist.get((b, q), float("inf")):
                dist[(b, q)] = d; dq.appendleft((d, b, q))
    return -1
''', tests=["(['######', '#T####', '#..B.#', '#.##.#', '#...S#', '######'],)", "(['######', '#T####', '#..B.#', '####.#', '#...S#', '######'],)",
            "(['######', '#T..##', '#.#B.#', '#....#', '#...S#', '######'],)", "(['#######', '#S#.###', '#.B.T.#', '#######'],)", "(['SBT'],)", "(['TBS'],)", "(['BST'],)",
            "(['.......', '.#####.', '.#T..#.', '.#.B.#.', '.#...#.', '.##.##.', '...S...'],)", "(['S.....', '.####.', '.#..#.', '.#B.T.', '......'],)"],
mutants=[("nb = (b[0] + dr, b[1] + dc)", "nb = (b[0] - dr, b[1] - dc)"), ("            elif d < dist.get((b, q), float(\"inf\")):\n                dist[(b, q)] = d; dq.appendleft((d, b, q))", "            elif d + 1 < dist.get((b, q), float(\"inf\")):\n                dist[(b, q)] = d + 1; dq.append((d + 1, b, q))"),
         ("            if q == b:\n", "            if q == b and False:\n")]))

P.append(dict(id="vhard_031", entry="all_keys_shortest", prompt=r'''from typing import List


def all_keys_shortest(grid: List[str]) -> int:
    """grid rows use '@' start, '#' wall, '.' empty, 'a'-'f' keys and 'A'-'F' locks (each key letter appears at most once,
    and a lock only if its key exists). Moving up, down, left or right, you pick up a key by stepping on it and can pass
    a lock only while holding its key. Return the fewest steps to hold every key in the grid, or -1.
    >>> all_keys_shortest(["@.a..", "###.#", "b.A.B"])
    8
    >>> all_keys_shortest(["@Aa"])
    -1
    """
''', solution=r'''    from collections import deque
    R, C = len(grid), len(grid[0]); full = 0
    for r in range(R):
        for c in range(C):
            ch = grid[r][c]
            if ch == "@":
                start = (r, c)
            elif "a" <= ch <= "f":
                full |= 1 << (ord(ch) - 97)
    q = deque([(start[0], start[1], 0, 0)]); seen = {(start[0], start[1], 0)}
    if full == 0:
        return 0
    while q:
        r, c, keys, d = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < R and 0 <= nc < C):
                continue
            ch = grid[nr][nc]
            if ch == "#" or ("A" <= ch <= "F" and not keys >> (ord(ch) - 65) & 1):
                continue
            nk = keys | (1 << (ord(ch) - 97)) if "a" <= ch <= "f" else keys
            if nk == full:
                return d + 1
            if (nr, nc, nk) not in seen:
                seen.add((nr, nc, nk)); q.append((nr, nc, nk, d + 1))
    return -1
''', tests=["(['@.a..', '###.#', 'b.A.B'],)", "(['@Aa'],)", "(['@..aA', '..B#.', '....b'],)", "(['@'],)", "(['@...'],)", "(['@a'],)", "(['a@b'],)",
            "(['@.a.#', '#.#B.', 'A..b#'],)", "(['b.....', '.####.', '.#..#.', '.#@a#A', '.####.', 'B....c'],)", "(['@abcdef'],)", "(['f.....@', 'F#####.', 'e.....a', '######A'],)"],
mutants=[("if ch == \"#\" or (\"A\" <= ch <= \"F\" and not keys >> (ord(ch) - 65) & 1):", "if ch == \"#\":"), ("if (nr, nc, nk) not in seen:\n                seen.add((nr, nc, nk))", "if (nr, nc, 0) not in seen:\n                seen.add((nr, nc, 0))")]))

P.append(dict(id="vhard_032", entry="escape_large_maze", prompt=r'''from typing import List, Tuple


def escape_large_maze(blocked: List[Tuple[int, int]], source: Tuple[int, int], target: Tuple[int, int]) -> bool:
    """On a 10**6 x 10**6 grid (coordinates 0..999999) some cells are blocked (at most 200 of them; source and target are
    not). Moving up, down, left or right inside the grid through unblocked cells, return True if target can be reached
    from source. Searching the whole grid is far too slow.
    >>> escape_large_maze([(0, 1), (1, 0)], (0, 0), (0, 2))
    False
    >>> escape_large_maze([], (0, 0), (999999, 999999))
    True
    """
''', solution=r'''    N = 10 ** 6; B = set(map(tuple, blocked)); LIM = len(B) * (len(B) - 1) // 2
    def escapes(s, t):
        s, t = tuple(s), tuple(t)
        seen = {s}; stack = [s]
        while stack:
            r, c = stack.pop()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < N and 0 <= nc < N and (nr, nc) not in B and (nr, nc) not in seen:
                    if (nr, nc) == t:
                        return True
                    seen.add((nr, nc)); stack.append((nr, nc))
                    if len(seen) > LIM:
                        return True
        return False
    return escapes(source, target) and escapes(target, source)
''', tests=["([(0, 1), (1, 0)], (0, 0), (0, 2))", "([], (0, 0), (999999, 999999))", "([(0, 1), (1, 0)], (0, 2), (0, 0))", "([(5, 5)], (0, 0), (5, 6))",
            "([(i, 10 - i) for i in range(11)], (0, 0), (20, 20))", "([(i, 10 - i) for i in range(11)], (1, 1), (3, 4))", "([(i, 10 - i) for i in range(11)], (20, 20), (2, 2))",
            "([(r, c) for r, c in [(499999, 500000), (500001, 500000), (500000, 499999), (500000, 500001)]], (500000, 500000), (0, 0))",
            "([(x, 6) for x in range(7)] + [(6, y) for y in range(6)], (2, 2), (10, 10))", "([(x, 9) for x in range(10)] + [(9, y) for y in range(9)], (8, 8), (0, 0))",
            "([(i, 39 - i) for i in range(40)], (2, 3), (38, 38))", "([(i, 39 - i) for i in range(40)], (2, 3), (0, 1))"],
time_mult=2,
mutants=[("return escapes(source, target) and escapes(target, source)", "return escapes(source, target)"), ("LIM = len(B) * (len(B) - 1) // 2", "LIM = len(B) * 2")]))

P.append(dict(id="vhard_033", entry="bricks_falling", prompt=r'''from typing import List, Tuple


def bricks_falling(grid: List[List[int]], hits: List[Tuple[int, int]]) -> List[int]:
    """grid holds 1 for a brick and 0 for empty. A brick is stable if it is in the top row or shares an edge with a stable
    brick, and initially every brick is stable. Each hit (r, c), applied in order, erases the brick there (if any); then every brick that is no longer stable
    falls and disappears. Return how many bricks fall after each hit (the hit brick itself is not counted).
    >>> bricks_falling([[1, 0, 0, 0], [1, 1, 1, 0]], [(1, 0)])
    [2]
    >>> bricks_falling([[1, 0, 0, 0], [1, 1, 0, 0]], [(1, 1), (1, 0)])
    [0, 0]
    """
''', solution=r'''    R, C = len(grid), len(grid[0]); g = [row[:] for row in grid]
    for r, c in hits:
        g[r][c] -= 1
    TOP = R * C; parent = list(range(R * C + 1)); size = [1] * (R * C + 1)
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a == b:
            return
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a; size[a] += size[b]
    for r in range(R):
        for c in range(C):
            if g[r][c] == 1:
                if r == 0:
                    union(c, TOP)
                if r > 0 and g[r - 1][c] == 1:
                    union(r * C + c, (r - 1) * C + c)
                if c > 0 and g[r][c - 1] == 1:
                    union(r * C + c, r * C + c - 1)
    out = []
    for r, c in reversed(hits):
        g[r][c] += 1
        if g[r][c] != 1:
            out.append(0)
            continue
        before = size[find(TOP)]
        if r == 0:
            union(c, TOP)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and g[nr][nc] == 1:
                union(r * C + c, nr * C + nc)
        out.append(max(0, size[find(TOP)] - before - 1))
    return out[::-1]
''', tests=["([[1, 0, 0, 0], [1, 1, 1, 0]], [(1, 0)])", "([[1, 0, 0, 0], [1, 1, 0, 0]], [(1, 1), (1, 0)])", "([[1]], [(0, 0), (0, 0)])", "([[0, 1], [1, 1]], [(0, 1), (0, 0)])",
            "([[1, 1, 1], [0, 1, 0], [0, 1, 1]], [(0, 1), (0, 0), (1, 1)])", "([[1, 1, 1], [0, 1, 0], [0, 1, 1]], [(1, 1), (1, 1), (2, 2)])",
            "([[1, 0, 1], [1, 1, 1], [0, 0, 1], [1, 1, 1]], [(1, 1), (0, 0), (0, 2)])", "([[1, 1, 0, 1, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1], [0, 0, 1, 0, 0]], [(0, 0), (0, 4), (2, 2), (1, 0)])"],
mutants=[("out.append(max(0, size[find(TOP)] - before - 1))", "out.append(max(0, size[find(TOP)] - before))"), ("        if r == 0:\n            union(c, TOP)\n        for dr", "        for dr"),
         ("parent[b] = a; size[a] += size[b]", "parent[b] = a")]))

P.append(dict(id="vhard_034", entry="rectangle_union_area", prompt=r'''from typing import List, Tuple


def rectangle_union_area(rects: List[Tuple[int, int, int, int]]) -> int:
    """rects are axis-aligned rectangles (x1, y1, x2, y2) with 0 <= x1 < x2 <= 10**9 and 0 <= y1 < y2 <= 10**9 (at most
    200). Return the total area covered by at least one rectangle, modulo 1_000_000_007.
    >>> rectangle_union_area([(0, 0, 2, 2), (1, 0, 2, 3), (1, 0, 3, 1)])
    6
    """
''', solution=r'''    xs = sorted({x for r in rects for x in (r[0], r[2])}); total = 0
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        segs = sorted((r[1], r[3]) for r in rects if r[0] <= x0 and r[2] >= x1)
        cover = 0; cs = ce = None
        for s, e in segs:
            if ce is None or s > ce:
                if ce is not None:
                    cover += ce - cs
                cs, ce = s, e
            else:
                ce = max(ce, e)
        if ce is not None:
            cover += ce - cs
        total += cover * (x1 - x0)
    return total % (10 ** 9 + 7)
''', tests=["([(0, 0, 2, 2), (1, 0, 2, 3), (1, 0, 3, 1)],)", "([],)", "([(0, 0, 10 ** 9, 10 ** 9)],)", "([(0, 0, 1, 1), (0, 0, 1, 1)],)", "([(0, 0, 3, 3), (1, 1, 2, 2)],)",
            "([(0, 0, 4, 1), (0, 0, 1, 4), (3, 0, 4, 4), (0, 3, 4, 4)],)", "([(i, i, i + 5, i + 5) for i in range(0, 50, 3)],)", "([(0, 0, 10, 1), (2, 0, 5, 5), (4, 3, 8, 9), (0, 8, 3, 10)],)",
            "([(0, 0, 10 ** 9, 1), (0, 0, 1, 10 ** 9), (5, 5, 10 ** 9, 10 ** 9)],)", "([(0, 5, 2, 9), (0, 0, 2, 3), (1, 2, 3, 6)],)"],
mutants=[("ce = max(ce, e)", "ce = e"), ("return total % (10 ** 9 + 7)", "return total"), ("segs = sorted((r[1], r[3]) for r in rects if r[0] <= x0 and r[2] >= x1)", "segs = [(r[1], r[3]) for r in rects if r[0] <= x0 and r[2] >= x1]")]))

P.append(dict(id="vhard_035", entry="min_k_bit_flips", prompt=r'''from typing import List


def min_k_bit_flips(nums: List[int], k: int) -> int:
    """nums holds 0s and 1s. One operation flips every bit of a contiguous window of exactly k positions. Return the fewest
    operations that make every bit 1, or -1 if impossible. len(nums) can be up to 100_000 and k up to len(nums), so
    flipping windows one bit at a time is too slow.
    >>> min_k_bit_flips([0, 1, 0], 1)
    2
    >>> min_k_bit_flips([1, 1, 0], 2)
    -1
    >>> min_k_bit_flips([0, 0, 0, 1, 0, 1, 1, 0], 3)
    3
    """
''', solution=r'''    n = len(nums); ends = [0] * (n + 1); flipped = 0; res = 0
    for i in range(n):
        flipped ^= ends[i]
        if nums[i] ^ flipped == 0:
            if i + k > n:
                return -1
            res += 1; flipped ^= 1; ends[i + k] ^= 1
    return res
''', tests=["([0, 1, 0], 1)", "([1, 1, 0], 2)", "([0, 0, 0, 1, 0, 1, 1, 0], 3)", "([], 1)", "([1, 1], 2)", "([0, 0], 2)", "([0, 1], 2)", "([0] * 10, 10)", "([0] * 10, 3)",
            "import random\nrandom.seed(101)\nk = 30000\nx = [1] * 100000\nfor s in random.sample(range(100000 - k + 1), 25):\n    for j in range(s, s + k):\n        x[j] ^= 1\nargs = (x, k)",
            "import random\nrandom.seed(102)\nargs = ([random.randint(0, 1) for _ in range(100000)], 50000)"],
time_mult=2,
mutants=[("if i + k > n:", "if i + k >= n:"), ("flipped ^= ends[i]", "flipped = ends[i]"), ("if nums[i] ^ flipped == 0:", "if nums[i] == 0:")]))

P.append(dict(id="vhard_036", entry="brace_expansion", prompt=r'''from typing import List


def brace_expansion(expr: str) -> List[str]:
    """Expand a set expression over lower-case letters: a single letter denotes the set containing that letter;
    "{e1,e2,...}" denotes the union of the sets; writing expressions one after another denotes every concatenation of one
    word from each, in order. Return the distinct words of the whole expression, sorted. The input is always valid.
    >>> brace_expansion("{a,b}{c,{d,e}}")
    ['ac', 'ad', 'ae', 'bc', 'bd', 'be']
    >>> brace_expansion("{{a,z},a{b,c},{ab,z}}")
    ['a', 'ab', 'ac', 'z']
    """
''', solution=r'''    pos = 0
    def union():
        nonlocal pos
        res = set(concat())
        while pos < len(expr) and expr[pos] == ",":
            pos += 1; res |= concat()
        return res
    def concat():
        nonlocal pos
        res = {""}
        while pos < len(expr) and expr[pos] not in ",}":
            if expr[pos] == "{":
                pos += 1; part = union(); pos += 1
            else:
                part = {expr[pos]}; pos += 1
            res = {a + b for a in res for b in part}
        return res
    return sorted(union())
''', tests=["('{a,b}{c,{d,e}}',)", "('{{a,z},a{b,c},{ab,z}}',)", "('a',)", "('abc',)", "('{a,b,c}',)", "('{a,b}{a,b}{a,b}',)", "('a{b,c{d,e}f}g',)", "('{a{x,y},b}{c,d{e,f}}h',)",
            "('{{a,b},{b,c},{c,a}}',)", "('{z,y}{x,w}',)"],
mutants=[("res = {a + b for a in res for b in part}", "res = {b + a for a in res for b in part}"), ("pos += 1; res |= concat()", "pos += 1; res = concat()"), ("return sorted(union())", "return list(union())")]))

P.append(dict(id="vhard_037", entry="valid_number", prompt=r'''def valid_number(s: str) -> bool:
    """True if s (no surrounding spaces allowed) is a number of this form: an optional sign '+' or '-', then either digits
    with an optional '.' and optional further digits, or a '.' followed by at least one digit; optionally followed by
    'e' or 'E', an optional sign and at least one digit. Digits are the ASCII characters 0-9 only. Nothing else is valid
    (no "inf", no "nan", no '_', no spaces).
    >>> valid_number("-90E3")
    True
    >>> valid_number("1e")
    False
    >>> valid_number(".")
    False
    """
''', solution=r'''    import re
    return re.fullmatch(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?", s) is not None
''', tests=["('-90E3',)", "('1e',)", "('.',)", "('2',)", "('0089',)", "('-0.1',)", "('+3.14',)", "('4.',)", "('-.9',)", "('2e10',)", "('3e+7',)", "('+6e-1',)", "('53.5e93',)",
            "('-123.456e789',)", "('abc',)", "('1a',)", "('e3',)", "('99e2.5',)", "('--6',)", "('-+3',)", "('95a54e53',)", "('',)", "(' 1',)", "('1 ',)", "('inf',)", "('nan',)", "('1_000',)",
            "('\\u0661',)", "('+.',)", "('.e1',)", "('1e+',)", "('.5E-0',)"],
mutants=[("|\\.[0-9]+)", "|\\.[0-9]*)"), ("([eE][+-]?[0-9]+)?", "([eE][+-]?[0-9]*)?"), ("[+-]?([0-9]+\\.?[0-9]*|", "[+-]*([0-9]+\\.?[0-9]*|"), ("[0-9]+\\.?[0-9]*|", "\\d+\\.?\\d*|")]))

P.append(dict(id="vhard_038", entry="max_sum_three_subarrays", prompt=r'''from typing import List


def max_sum_three_subarrays(nums: List[int], k: int) -> List[int]:
    """nums holds positive integers and 3 * k <= len(nums). Choose three non-overlapping windows of length k with the
    largest total sum and return their starting indices in increasing order; if several choices tie, return the
    lexicographically smallest list. len(nums) can be up to 20_000.
    >>> max_sum_three_subarrays([1, 2, 1, 2, 6, 7, 5, 1], 2)
    [0, 3, 5]
    >>> max_sum_three_subarrays([1, 2, 1, 2, 1, 2, 1, 2, 1], 2)
    [0, 2, 4]
    """
''', solution=r'''    n = len(nums); W = [sum(nums[:k])]
    for i in range(k, n):
        W.append(W[-1] + nums[i] - nums[i - k])
    m = len(W); left = [0] * m; best = 0
    for i in range(m):
        if W[i] > W[best]:
            best = i
        left[i] = best
    right = [0] * m; best = m - 1
    for i in range(m - 1, -1, -1):
        if W[i] >= W[best]:
            best = i
        right[i] = best
    ans = None
    for j in range(k, m - k):
        a, c = left[j - k], right[j + k]
        tot = W[a] + W[j] + W[c]
        if ans is None or tot > ans[0]:
            ans = (tot, [a, j, c])
    return ans[1]
''', tests=["([1, 2, 1, 2, 6, 7, 5, 1], 2)", "([1, 2, 1, 2, 1, 2, 1, 2, 1], 2)", "([4, 5, 6], 1)", "([7, 7, 7, 7, 7, 7], 2)", "([9, 1, 1, 9, 1, 1, 9, 1, 1, 9], 1)",
            "([3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 3)", "([(i * 37) % 11 + 1 for i in range(40)], 4)", "import random\nrandom.seed(111)\nargs = ([random.randint(1, 5) for _ in range(20000)], 300)"],
mutants=[("if W[i] >= W[best]:", "if W[i] > W[best]:"), ("if W[i] > W[best]:\n            best = i\n        left[i] = best", "if W[i] >= W[best]:\n            best = i\n        left[i] = best"),
         ("if ans is None or tot > ans[0]:", "if ans is None or tot >= ans[0]:")]))

P.append(dict(id="vhard_039", entry="concert_booking", prompt=r'''from typing import List


def concert_booking(n: int, m: int, ops: List[tuple]) -> List[object]:
    """A hall has rows 0..n-1 with seats 0..m-1 each; every row fills from seat 0 upward. Process ops in order:
      ("gather", k, max_row): find the smallest row r <= max_row whose free seats include k consecutive ones (i.e. at
          least k free seats, since free seats are always at the end), seat the group there and report [r, c] where c is
          the first seat taken; report [] (and change nothing) if there is no such row.
      ("scatter", k, max_row): if rows 0..max_row together have at least k free seats, take k seats filling the lowest
          rows first (each from its lowest free seat) and report True; otherwise report False and change nothing.
    Return the reports in order. n and the number of ops can be up to 50_000, so scanning all rows per op is too slow.
    >>> concert_booking(2, 5, [("gather", 4, 0), ("gather", 2, 0), ("scatter", 5, 1), ("scatter", 5, 1)])
    [[0, 0], [], True, False]
    """
''', solution=r'''    size = 1
    while size < n:
        size *= 2
    mx = [0] * (2 * size); sm = [0] * (2 * size)
    for i in range(n):
        mx[size + i] = m; sm[size + i] = m
    for i in range(size - 1, 0, -1):
        mx[i] = max(mx[2 * i], mx[2 * i + 1]); sm[i] = sm[2 * i] + sm[2 * i + 1]
    def setv(i, v):
        i += size; mx[i] = v; sm[i] = v; i //= 2
        while i:
            mx[i] = max(mx[2 * i], mx[2 * i + 1]); sm[i] = sm[2 * i] + sm[2 * i + 1]; i //= 2
    def first(k, hi):
        node, lo, ln = 1, 0, size
        if mx[1] < k:
            return -1
        stack = [(1, 0, size)]
        while stack:
            node, lo, ln = stack.pop()
            if lo > hi or mx[node] < k:
                continue
            if ln == 1:
                return lo
            half = ln // 2
            stack.append((2 * node + 1, lo + half, half)); stack.append((2 * node, lo, half))
        return -1
    def prefix(hi):
        hi += 1; total = 0; node, lo, ln = 1, 0, size
        stack = [(1, 0, size)]
        while stack:
            node, lo, ln = stack.pop()
            if lo >= hi:
                continue
            if lo + ln <= hi:
                total += sm[node]
                continue
            half = ln // 2
            stack.append((2 * node, lo, half)); stack.append((2 * node + 1, lo + half, half))
        return total
    out = []; start = 0
    for kind, k, max_row in ops:
        if kind == "gather":
            r = first(k, max_row)
            if r == -1:
                out.append([])
            else:
                free = mx[size + r]; out.append([r, m - free]); setv(r, free - k)
        else:
            if prefix(max_row) < k:
                out.append(False)
                continue
            while k > 0:
                free = mx[size + start]; t = min(free, k); setv(start, free - t); k -= t
                if free - t == 0:
                    start += 1
            out.append(True)
    return out
''', tests=["(2, 5, [('gather', 4, 0), ('gather', 2, 0), ('scatter', 5, 1), ('scatter', 5, 1)])", "(1, 1, [])", "(1, 3, [('gather', 3, 0), ('gather', 1, 0), ('scatter', 1, 0)])",
            "(3, 4, [('scatter', 6, 2), ('gather', 3, 1), ('gather', 3, 2), ('gather', 2, 1), ('scatter', 3, 2), ('scatter', 1, 2), ('gather', 1, 2)])",
            "(4, 2, [('gather', 2, 3), ('scatter', 3, 2), ('gather', 1, 2), ('gather', 2, 2), ('scatter', 2, 3), ('gather', 1, 3), ('scatter', 1, 3)])",
            "(5, 9, [('gather', 9, 4), ('gather', 5, 0), ('gather', 4, 1), ('scatter', 20, 3), ('gather', 4, 4), ('scatter', 9, 4), ('scatter', 1, 4)])",
            "import random\nrandom.seed(121)\nargs = (50000, 1000, [('gather' if random.random() < 0.5 else 'scatter', random.randint(1, 1500), random.randint(30000, 49999)) for _ in range(1500)])"],
time_mult=3,
mutants=[("free = mx[size + r]; out.append([r, m - free]); setv(r, free - k)", "free = mx[size + r]; out.append([r, m - free + k]); setv(r, free - k)"),
         ("            if prefix(max_row) < k:\n                out.append(False)\n                continue", "            if prefix(max_row) < k - 1:\n                out.append(False)\n                continue"),
         ("            if lo > hi or mx[node] < k:", "            if lo >= hi or mx[node] < k:")]))

P.append(dict(id="vhard_040", entry="freq_stack_trace", prompt=r'''from typing import List


def freq_stack_trace(ops: List[tuple]) -> List[int]:
    """Simulate a stack-like structure: ("push", x) adds x; ("pop",) removes and reports the element that currently
    occurs most often, choosing among equally frequent elements the one pushed most recently (pops only happen when it is
    not empty). Return the popped elements in order.
    >>> freq_stack_trace([("push", 5), ("push", 7), ("push", 5), ("push", 7), ("push", 4), ("push", 5), ("pop",), ("pop",), ("pop",), ("pop",)])
    [5, 7, 5, 4]
    """
''', solution=r'''    freq = {}; group = {}; maxf = 0; out = []
    for op in ops:
        if op[0] == "push":
            x = op[1]; f = freq.get(x, 0) + 1; freq[x] = f
            group.setdefault(f, []).append(x); maxf = max(maxf, f)
        else:
            x = group[maxf].pop(); freq[x] -= 1
            if not group[maxf]:
                maxf -= 1
            out.append(x)
    return out
''', tests=["([('push', 5), ('push', 7), ('push', 5), ('push', 7), ('push', 4), ('push', 5), ('pop',), ('pop',), ('pop',), ('pop',)],)", "([],)", "([('push', 1), ('pop',)],)",
            "([('push', 1), ('push', 2), ('push', 3), ('pop',), ('pop',), ('push', 2), ('push', 1), ('pop',), ('pop',), ('pop',)],)",
            "([('push', 4), ('push', 0), ('push', 9), ('push', 3), ('push', 4), ('push', 2), ('pop',), ('push', 6), ('pop',), ('push', 1), ('pop',), ('push', 1), ('pop',), ('push', 4), ('pop',), ('pop',), ('pop',), ('pop',), ('pop',), ('pop',)],)",
            "([('push', i % 4) for i in range(17)] + [('pop',)] * 17,)"],
mutants=[("x = group[maxf].pop(); freq[x] -= 1", "x = group[maxf].pop(0); freq[x] -= 1"), ("group.setdefault(f, []).append(x); maxf = max(maxf, f)", "group.setdefault(f, []).append(x); maxf = f")]))

P.append(dict(id="vhard_041", entry="count_spanning_trees", prompt=r'''from typing import List, Tuple


def count_spanning_trees(n: int, edges: List[Tuple[int, int]]) -> int:
    """Number of spanning trees of the undirected multigraph on nodes 0..n-1 (1 <= n <= 40). Parallel edges are distinct
    (choosing a different copy gives a different tree) and self-loops never belong to a tree. The answer can be huge;
    return it exactly.
    >>> count_spanning_trees(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
    16
    >>> count_spanning_trees(3, [(0, 1), (0, 1), (1, 2)])
    2
    """
''', solution=r'''    if n == 1:
        return 1
    L = [[0] * n for _ in range(n)]
    for u, v in edges:
        if u == v:
            continue
        L[u][u] += 1; L[v][v] += 1; L[u][v] -= 1; L[v][u] -= 1
    M = [row[1:] for row in L[1:]]; k = n - 1; sign = 1; prev = 1
    for i in range(k):
        if M[i][i] == 0:
            for r in range(i + 1, k):
                if M[r][i] != 0:
                    M[i], M[r] = M[r], M[i]; sign = -sign
                    break
            else:
                return 0
        for r in range(i + 1, k):
            for c in range(i + 1, k):
                M[r][c] = (M[r][c] * M[i][i] - M[r][i] * M[i][c]) // prev
        prev = M[i][i]
    return sign * M[k - 1][k - 1]
''', tests=["(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])", "(3, [(0, 1), (0, 1), (1, 2)])", "(1, [])", "(1, [(0, 0)])", "(2, [])", "(2, [(0, 1), (0, 1), (0, 1), (1, 1)])",
            "(4, [(0, 1), (2, 3)])", "(5, [(i, (i + 1) % 5) for i in range(5)])", "(10, [(i, j) for i in range(10) for j in range(i + 1, 10)])",
            "(40, [(i, j) for i in range(40) for j in range(i + 1, 40) if (i * j + i + j) % 3 == 0])", "(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3), (2, 3)])"],
time_mult=2,
mutants=[("L[u][u] += 1; L[v][v] += 1; L[u][v] -= 1; L[v][u] -= 1", "L[u][u] += 1; L[v][v] += 1; L[u][v] = -1; L[v][u] = -1"), ("M[r][c] = (M[r][c] * M[i][i] - M[r][i] * M[i][c]) // prev", "M[r][c] = (M[r][c] * M[i][i] - M[r][i] * M[i][c])"),
         ("M = [row[1:] for row in L[1:]]; k = n - 1", "M = [row[:-1] for row in L[1:]]; k = n - 1")]))

P.append(dict(id="vhard_042", entry="solve_linear_exact", prompt=r'''from typing import List, Union


def solve_linear_exact(A: List[List[int]], b: List[int]) -> Union[List[str], str]:
    """Solve A x = b exactly for an m x n integer matrix A (m, n >= 1) and integer vector b. If there is exactly one
    solution return its entries as reduced fractions in the style of str(fractions.Fraction) ("3", "-1/2"); return "none"
    if there is no solution and "infinite" if there are infinitely many.
    >>> solve_linear_exact([[2, 1], [1, 3]], [3, 5])
    ['4/5', '7/5']
    >>> solve_linear_exact([[1, 1], [2, 2]], [1, 3])
    'none'
    >>> solve_linear_exact([[1, 1], [2, 2]], [1, 2])
    'infinite'
    """
''', solution=r'''    from fractions import Fraction
    m, n = len(A), len(A[0])
    M = [[Fraction(x) for x in row] + [Fraction(bv)] for row, bv in zip(A, b)]
    row = 0; pivots = []
    for col in range(n):
        pr = next((r for r in range(row, m) if M[r][col] != 0), None)
        if pr is None:
            continue
        M[row], M[pr] = M[pr], M[row]
        pv = M[row][col]; M[row] = [x / pv for x in M[row]]
        for r in range(m):
            if r != row and M[r][col] != 0:
                f = M[r][col]; M[r] = [a - f * c for a, c in zip(M[r], M[row])]
        pivots.append(col); row += 1
        if row == m:
            break
    for r in range(row, m):
        if M[r][n] != 0:
            return "none"
    if len(pivots) < n:
        return "infinite"
    return [str(M[i][n]) for i in range(n)]
''', tests=["([[2, 1], [1, 3]], [3, 5])", "([[1, 1], [2, 2]], [1, 3])", "([[1, 1], [2, 2]], [1, 2])", "([[5]], [3])", "([[0]], [0])", "([[0]], [1])", "([[1, 1], [1, 1]], [1, 2])",
            "([[1, 2, 3]], [6])", "([[1], [2], [3]], [2, 4, 6])", "([[1], [2], [3]], [2, 4, 7])", "([[0, 2, 1], [1, -2, -3], [-1, 1, 2]], [-8, 0, 3])",
            "([[3, -7, 2, 1], [1, 1, 1, 1], [2, 0, -5, 4], [-4, 3, 3, -2], [5, -6, -2, 3]], [1, 2, 3, 4, 2])", "([[1, 2], [2, 4], [3, 7]], [3, 6, 10])",
            "([[i + j * 7 if i != j else 100 for j in range(6)] for i in range(6)], [1, 0, -1, 2, 0, 5])"],
mutants=[("if r != row and M[r][col] != 0:", "if r > row and M[r][col] != 0:"),
         ("    for r in range(row, m):\n        if M[r][n] != 0:\n            return \"none\"\n    if len(pivots) < n:\n        return \"infinite\"",
          "    if len(pivots) < n:\n        return \"infinite\"\n    for r in range(row, m):\n        if M[r][n] != 0:\n            return \"none\""),
         ("pv = M[row][col]; M[row] = [x / pv for x in M[row]]", "pv = M[row][col]; M[row] = [x / abs(pv) for x in M[row]]")]))

P.append(dict(id="vhard_043", entry="min_bins", prompt=r'''from typing import List


def min_bins(items: List[int], capacity: int) -> int:
    """Pack items of the given sizes (each between 1 and capacity, at most 15 items) into bins of the given capacity.
    Return the fewest bins needed (0 for no items). Greedy heuristics are not always optimal.
    >>> min_bins([4, 8, 1, 4, 2, 1], 10)
    2
    >>> min_bins([5, 5, 5], 9)
    3
    """
''', solution=r'''    n = len(items)
    if n == 0:
        return 0
    FULL = 1 << n; INF = (n + 1, 0)
    dp = [INF] * FULL; dp[0] = (1, 0)
    for mask in range(FULL):
        b, f = dp[mask]
        if b > n:
            continue
        for i in range(n):
            if mask >> i & 1:
                continue
            nm = mask | (1 << i)
            cand = (b, f + items[i]) if f + items[i] <= capacity else (b + 1, items[i])
            if cand < dp[nm]:
                dp[nm] = cand
    return dp[FULL - 1][0]
''', tests=["([4, 8, 1, 4, 2, 1], 10)", "([5, 5, 5], 9)", "([], 7)", "([7], 7)", "([3, 3, 3, 3], 6)", "([2, 5, 4, 7, 1, 3, 8], 10)", "([6, 6, 5, 5, 4, 4, 3, 3, 2], 12)",
            "([5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 6, 6, 7, 8, 9], 15)", "([42, 63, 67, 57, 13, 19, 9, 53, 41, 44, 31, 21, 87, 48, 75], 100)"],
time_mult=4,
mutants=[("cand = (b, f + items[i]) if f + items[i] <= capacity else (b + 1, items[i])", "cand = (b, f + items[i]) if f + items[i] < capacity else (b + 1, items[i])"),
         ("cand = (b, f + items[i]) if f + items[i] <= capacity else (b + 1, items[i])", "cand = (b, f + items[i]) if f + items[i] <= capacity else (b + 1, 0)"),
         ("for i in range(n):\n            if mask >> i & 1:\n                continue", "for i in range(n):\n            if mask >> i & 1 or (mask and i < mask.bit_length() - 1):\n                continue")]))

P.append(dict(id="vhard_044", entry="max_independent_set", prompt=r'''from typing import List, Tuple


def max_independent_set(n: int, edges: List[Tuple[int, int]]) -> int:
    """Size of a largest set of nodes of the undirected graph on nodes 0..n-1 (n <= 40, no self-loops) in which no two
    nodes are joined by an edge. Trying all subsets is too slow for n = 40.
    >>> max_independent_set(4, [(0, 1), (1, 2), (2, 3)])
    2
    >>> max_independent_set(5, [(i, j) for i in range(5) for j in range(i + 1, 5)])
    1
    """
''', solution=r'''    from functools import lru_cache
    adj = [0] * n
    for u, v in edges:
        adj[u] |= 1 << v; adj[v] |= 1 << u
    @lru_cache(maxsize=None)
    def mis(mask):
        if mask == 0:
            return 0
        low_v = low_d = high_v = high_d = None
        m = mask
        while m:
            v = (m & -m).bit_length() - 1; m &= m - 1
            d = bin(adj[v] & mask).count("1")
            if low_d is None or d < low_d:
                low_v, low_d = v, d
            if high_d is None or d > high_d:
                high_v, high_d = v, d
        if low_d <= 1:
            return 1 + mis(mask & ~(1 << low_v) & ~adj[low_v])
        rest = mask & ~(1 << high_v)
        return max(mis(rest), 1 + mis(rest & ~adj[high_v]))
    return mis((1 << n) - 1)
''', tests=["(4, [(0, 1), (1, 2), (2, 3)])", "(5, [(i, j) for i in range(5) for j in range(i + 1, 5)])", "(0, [])", "(3, [])", "(6, [(i, (i + 1) % 6) for i in range(6)])",
            "(7, [(i, (i + 1) % 7) for i in range(7)])", "(8, [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 7), (6, 7)])",
            "(10, [(i, j) for i in range(10) for j in range(i + 1, 10) if (i + j) % 3 == 0 or j - i == 1])",
            "import random\nrandom.seed(131)\nargs = (40, [(i, j) for i in range(40) for j in range(i + 1, 40) if random.random() < 0.15])",
            "import random\nrandom.seed(132)\nargs = (36, [(i, j) for i in range(36) for j in range(i + 1, 36) if random.random() < 0.3])"],
time_mult=4,
mutants=[("if low_d <= 1:", "if low_d <= 2:"), ("return max(mis(rest), 1 + mis(rest & ~adj[high_v]))", "return 1 + mis(rest & ~adj[high_v])"), ("return 1 + mis(mask & ~(1 << low_v) & ~adj[low_v])", "return 1 + mis(mask & ~(1 << low_v))")]))

P.append(dict(id="vhard_045", entry="shortest_superstring", prompt=r'''from typing import List


def shortest_superstring(words: List[str]) -> str:
    """Return the shortest string that contains every word (at most 8 words) as a contiguous substring; if several are
    equally short, return the lexicographically smallest of them.
    >>> shortest_superstring(["alex", "loves", "leetcode"])
    'alexleetcodeloves'
    >>> shortest_superstring(["abc", "bcd", "cde"])
    'abcde'
    """
''', solution=r'''    from itertools import permutations
    ws = sorted(set(words))
    ws = [w for w in ws if not any(w != o and w in o for o in ws)]
    if not ws:
        return ""
    def ov(a, b):
        for k in range(min(len(a), len(b)), 0, -1):
            if a.endswith(b[:k]):
                return k
        return 0
    O = {(a, b): ov(a, b) for a in ws for b in ws if a != b}
    best = None
    for p in permutations(ws):
        s = p[0]
        for a, b in zip(p, p[1:]):
            s += b[O[(a, b)]:]
        if best is None or (len(s), s) < (len(best), best):
            best = s
    return best
''', tests=["(['alex', 'loves', 'leetcode'],)", "(['abc', 'bcd', 'cde'],)", "([],)", "([''],)", "(['b', 'abc'],)", "(['ab', 'ab', 'ba'],)", "(['catg', 'ctaagt', 'gcta', 'ttca', 'atgcatc'],)",
            "(['xa', 'ay', 'yx'],)", "(['aaa', 'aab', 'abb', 'bbb', 'bba', 'baa'],)", "(['cab', 'abc', 'bca'],)", "(['zz', 'zy', 'yz', 'za', 'az', 'ya', 'ay', 'aa'],)", "(['aaa', 'bab', 'bb', 'abbb'],)"],
time_mult=4,
mutants=[("ws = [w for w in ws if not any(w != o and w in o for o in ws)]", "ws = list(ws)"), ("if best is None or (len(s), s) < (len(best), best):", "if best is None or len(s) < len(best):"),
         ("for k in range(min(len(a), len(b)), 0, -1):", "for k in range(1, min(len(a), len(b)) + 1):")]))

P.append(dict(id="vhard_046", entry="smallest_sufficient_team", prompt=r'''from typing import List


def smallest_sufficient_team(req_skills: List[str], people: List[List[str]]) -> List[int]:
    """req_skills has at most 16 distinct skills and people at most 60 entries, people[i] listing person i's skills. A team
    is sufficient if together its members have every required skill (a solution exists). Return the indices of a
    smallest sufficient team in increasing order; if several teams are smallest, return the lexicographically smallest
    index list.
    >>> smallest_sufficient_team(["java", "nodejs", "reactjs"], [["java"], ["nodejs"], ["nodejs", "reactjs"]])
    [0, 2]
    """
''', solution=r'''    idx = {s: i for i, s in enumerate(req_skills)}; FULL = (1 << len(req_skills)) - 1
    pm = [sum(1 << idx[s] for s in set(p) if s in idx) for p in people]
    dp = {0: ()}
    for i, m in enumerate(pm):
        if m == 0:
            continue
        for mask, team in list(dp.items()):
            nm = mask | m
            if nm == mask:
                continue
            cand = team + (i,); cur = dp.get(nm)
            if cur is None or (len(cand), cand) < (len(cur), cur):
                dp[nm] = cand
    return list(dp[FULL])
''', tests=["(['java', 'nodejs', 'reactjs'], [['java'], ['nodejs'], ['nodejs', 'reactjs']])", "([], [['x']])", "(['a'], [[], ['a'], ['a']])",
            "(['algorithms', 'math', 'java', 'reactjs', 'csharp', 'aws'], [['algorithms', 'math', 'java'], ['algorithms', 'math', 'reactjs'], ['java', 'csharp', 'aws'], ['reactjs', 'csharp'], ['csharp', 'math'], ['aws', 'java']])",
            "(['a', 'b', 'c', 'd'], [['a', 'b'], ['c', 'd'], ['a', 'c'], ['b', 'd'], ['a', 'b', 'c'], ['d']])", "(['a', 'b', 'c', 'd'], [['d'], ['a', 'b', 'c'], ['b', 'd'], ['a', 'c']])",
            "([chr(97 + i) for i in range(12)], [[chr(97 + (i * 5 + j) % 12) for j in range(i % 4 + 1)] for i in range(40)])", "(['a', 'b', 'c', 'd', 'e'], [['d', 'b'], ['d', 'c'], ['b', 'c', 'e', 'd'], ['b', 'c', 'e'], ['e', 'a', 'b'], ['c', 'd', 'a', 'e']])"],
time_mult=3,
mutants=[("if cur is None or (len(cand), cand) < (len(cur), cur):", "if cur is None or len(cand) < len(cur):"), ("for i, m in enumerate(pm):", "for i, m in reversed(list(enumerate(pm))):")]))

P.append(dict(id="vhard_047", entry="k_shortest_walk_costs", prompt=r'''from typing import List, Tuple


def k_shortest_walk_costs(n: int, edges: List[Tuple[int, int, int]], s: int, t: int, k: int) -> List[int]:
    """Directed edges (u, v, w) with w >= 0 on nodes 0..n-1; parallel edges are different edges. A walk from s to t may
    repeat nodes and edges, and the empty walk counts when s == t. Return the costs of the k cheapest walks (different
    edge sequences are different walks even if their costs are equal), in non-decreasing order; fewer than k if fewer
    walks exist.
    >>> k_shortest_walk_costs(3, [(0, 1, 1), (1, 2, 1), (0, 2, 3), (1, 1, 1)], 0, 2, 3)
    [2, 3, 3]
    """
''', solution=r'''    import heapq
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    count = [0] * n; heap = [(0, s)]; out = []
    while heap and len(out) < k:
        d, u = heapq.heappop(heap)
        if count[u] >= k:
            continue
        count[u] += 1
        if u == t:
            out.append(d)
        for v, w in adj[u]:
            if count[v] < k:
                heapq.heappush(heap, (d + w, v))
    return out
''', tests=["(3, [(0, 1, 1), (1, 2, 1), (0, 2, 3), (1, 1, 1)], 0, 2, 3)", "(2, [], 0, 1, 3)", "(2, [(0, 1, 5)], 0, 1, 3)", "(1, [(0, 0, 2)], 0, 0, 4)", "(2, [(0, 1, 1), (0, 1, 1), (1, 0, 0)], 0, 1, 5)",
            "(4, [(0, 1, 1), (0, 2, 2), (1, 3, 3), (2, 3, 1), (1, 2, 0), (3, 0, 4)], 0, 3, 6)", "(3, [(0, 1, 0), (1, 0, 0), (1, 2, 7)], 0, 2, 4)",
            "(6, [(i, j, (i * 3 + j * 5) % 7) for i in range(6) for j in range(6) if i != j], 0, 5, 25)"],
mutants=[("if count[u] >= k:", "if count[u] >= 1:"), ("if u == t:\n            out.append(d)", "if u == t and d not in out:\n            out.append(d)")]))

P.append(dict(id="vhard_048", entry="expand_polynomial", prompt=r'''def expand_polynomial(expr: str) -> str:
    """expr is a polynomial expression in x built from non-negative integer literals, x, + and - (binary and unary), *,
    ^ followed by a non-negative integer literal (binding tighter than unary minus, so -x^2 is -(x^2)) and parentheses;
    spaces may appear anywhere. Expand it and return the canonical form: non-zero terms by decreasing degree, joined by
    " + " or " - "; a term is its absolute coefficient (omitted when it is 1 and the degree is positive) followed by "x"
    for degree 1 or "x^d" for degree d > 1; the first term carries a leading "-" if negative; the zero polynomial is "0".
    >>> expand_polynomial("(x+1)^3")
    'x^3 + 3x^2 + 3x + 1'
    >>> expand_polynomial("2*(x-3)*(x+3) - 2*x^2")
    '-18'
    """
''', solution=r'''    import re
    toks = re.findall(r"\d+|[x()+\-*^]", expr); pos = 0
    def peek():
        return toks[pos] if pos < len(toks) else ""
    def take():
        nonlocal pos
        pos += 1
        return toks[pos - 1]
    def mul(a, b):
        r = {}
        for d1, c1 in a.items():
            for d2, c2 in b.items():
                r[d1 + d2] = r.get(d1 + d2, 0) + c1 * c2
        return r
    def add(a, b, sign):
        r = dict(a)
        for d, c in b.items():
            r[d] = r.get(d, 0) + sign * c
        return r
    def expression():
        p = term()
        while peek() in ("+", "-"):
            op = take(); p = add(p, term(), 1 if op == "+" else -1)
        return p
    def term():
        p = unary()
        while peek() == "*":
            take(); p = mul(p, unary())
        return p
    def unary():
        if peek() == "-":
            take()
            return {d: -c for d, c in unary().items()}
        if peek() == "+":
            take()
            return unary()
        return power()
    def power():
        base = atom()
        if peek() == "^":
            take(); e = int(take()); r = {0: 1}
            for _ in range(e):
                r = mul(r, base)
            return r
        return base
    def atom():
        t = take()
        if t == "(":
            p = expression(); take()
            return p
        if t == "x":
            return {1: 1}
        return {0: int(t)}
    poly = expression()
    terms = sorted(((d, c) for d, c in poly.items() if c != 0), reverse=True)
    if not terms:
        return "0"
    parts = []
    for i, (d, c) in enumerate(terms):
        a = abs(c)
        body = (("" if a == 1 else str(a)) + ("x" if d == 1 else "x^%d" % d)) if d > 0 else str(a)
        parts.append((("-" if c < 0 else "") if i == 0 else (" - " if c < 0 else " + ")) + body)
    return "".join(parts)
''', tests=["('(x+1)^3',)", "('2*(x-3)*(x+3) - 2*x^2',)", "('x - x',)", "('0',)", "('7',)", "('x',)", "('-x',)", "('-x^2 + x^0',)", "('(x - 1) * (x^2 + x + 1)',)", "('(2*x - 3)^4',)",
            "('-(x+2)*(-(x-2))',)", "('x^10 - (x^5)^2 + 10 * x',)", "('((x))^0',)", "('3 * x ^ 2 * 4 - - x',)", "('(x+1)^2 - (x-1)^2 - 4*x + 1',)"],
mutants=[("for _ in range(e):", "for _ in range(max(e - 1, 0)):"), ("body = ((\"\" if a == 1 else str(a)) + (", "body = ((str(a)) + ("),
         ("parts.append(((\"-\" if c < 0 else \"\") if i == 0 else (\" - \" if c < 0 else \" + \")) + body)", "parts.append(((\"-\" if c < 0 else \"\") if i == 0 else \" + \") + body)"),
         ("            take()\n            return {d: -c for d, c in unary().items()}",
          "            take()\n            base = {d: -c for d, c in atom().items()}\n            if peek() == \"^\":\n                take(); e = int(take()); r = {0: 1}\n                for _ in range(e):\n                    r = mul(r, base)\n                return r\n            return base")]))

P.append(dict(id="vhard_049", entry="json_patch_apply", prompt=r'''def json_patch_apply(doc, ops):
    """Apply a JSON Patch (a subset of RFC 6902) to doc, a structure of dicts, lists and scalars, without modifying doc.
    Each op is a dict with "op" and "path" (a JSON Pointer: "" is the whole document, otherwise "/"-separated tokens in
    which "~1" stands for "/" and "~0" for "~"; list tokens are decimal indexes without leading zeros, or "-" meaning the
    end of the list where adding is allowed):
      add {path, value}: set an object member, insert into a list at the index (0..len) or append for "-", or replace
          the whole document for path "";
      remove {path}: delete the member or list element (it must exist);
      replace {path, value}: like remove then add at the same path (the target must exist);
      move {from, path}: remove the value at from and add it at path (path may not be inside from);
      copy {from, path}: add a copy of the value at from at path;
      test {path, value}: the value at path must equal value (Python ==).
    The patch is all-or-nothing: if any op fails (missing target, bad index, failed test, ...) return None; otherwise
    return the patched document.
    >>> json_patch_apply({"a": {"b": [1, 2]}}, [{"op": "add", "path": "/a/b/1", "value": 9}, {"op": "move", "from": "/a/b/0", "path": "/c"}, {"op": "test", "path": "/c", "value": 1}])
    {'a': {'b': [9, 2]}, 'c': 1}
    """
''', solution=r'''    import copy
    class Fail(Exception):
        pass
    def parse(ptr):
        if ptr == "":
            return []
        if not ptr.startswith("/"):
            raise Fail
        return [t.replace("~1", "/").replace("~0", "~") for t in ptr.split("/")[1:]]
    def index(t, n, allow_end):
        if allow_end and t == "-":
            return n
        if not t.isdigit() or (len(t) > 1 and t[0] == "0"):
            raise Fail
        i = int(t)
        if i > n or (i == n and not allow_end):
            raise Fail
        return i
    def get(d, toks):
        for t in toks:
            if isinstance(d, list):
                d = d[index(t, len(d), False)]
            elif isinstance(d, dict):
                if t not in d:
                    raise Fail
                d = d[t]
            else:
                raise Fail
        return d
    def add(root, toks, val):
        if not toks:
            return val
        parent = get(root, toks[:-1]); t = toks[-1]
        if isinstance(parent, list):
            parent.insert(index(t, len(parent), True), val)
        elif isinstance(parent, dict):
            parent[t] = val
        else:
            raise Fail
        return root
    def remove(root, toks):
        if not toks:
            raise Fail
        parent = get(root, toks[:-1]); t = toks[-1]
        if isinstance(parent, list):
            return parent.pop(index(t, len(parent), False))
        if isinstance(parent, dict):
            if t not in parent:
                raise Fail
            return parent.pop(t)
        raise Fail
    doc = copy.deepcopy(doc)
    try:
        for op in ops:
            kind = op["op"]; path = parse(op["path"])
            if kind == "add":
                doc = add(doc, path, copy.deepcopy(op["value"]))
            elif kind == "remove":
                remove(doc, path)
            elif kind == "replace":
                if path:
                    get(doc, path); remove(doc, path)
                doc = add(doc, path, copy.deepcopy(op["value"]))
            elif kind == "move":
                src = parse(op["from"])
                if src == path:
                    get(doc, path)
                    continue
                if path[:len(src)] == src:
                    raise Fail
                doc = add(doc, path, remove(doc, src))
            elif kind == "copy":
                doc = add(doc, path, copy.deepcopy(get(doc, parse(op["from"]))))
            elif kind == "test":
                if get(doc, path) != op["value"]:
                    raise Fail
            else:
                raise Fail
    except Fail:
        return None
    return doc
''', tests=["({'a': {'b': [1, 2]}}, [{'op': 'add', 'path': '/a/b/1', 'value': 9}, {'op': 'move', 'from': '/a/b/0', 'path': '/c'}, {'op': 'test', 'path': '/c', 'value': 1}])",
            "({'x': 1}, [])", "({'x': 1}, [{'op': 'add', 'path': '', 'value': [1]}])", "([1, 2, 3], [{'op': 'add', 'path': '/-', 'value': 4}, {'op': 'add', 'path': '/0', 'value': 0}, {'op': 'remove', 'path': '/2'}])",
            "([1, 2], [{'op': 'add', 'path': '/3', 'value': 4}])", "([1, 2], [{'op': 'add', 'path': '/2', 'value': 4}])", "([1, 2], [{'op': 'remove', 'path': '/01'}])",
            "({'a/b': 1, 'm~n': 2, '~1': 3}, [{'op': 'replace', 'path': '/a~1b', 'value': 10}, {'op': 'remove', 'path': '/m~0n'}, {'op': 'copy', 'from': '/~01', 'path': '/c'}])",
            "({'a': 1}, [{'op': 'replace', 'path': '/b', 'value': 2}])", "({'a': 1}, [{'op': 'add', 'path': '/b', 'value': 2}, {'op': 'test', 'path': '/a', 'value': 2}])",
            "({'a': {'b': {}}}, [{'op': 'move', 'from': '/a', 'path': '/a/b/c'}])", "({'a': {'b': [1]}}, [{'op': 'copy', 'from': '/a', 'path': '/a/b/-'}, {'op': 'test', 'path': '/a/b/1/b', 'value': [1]}])",
            "({'l': [{'v': 1}, {'v': 2}]}, [{'op': 'move', 'from': '/l/0', 'path': '/l/1'}, {'op': 'replace', 'path': '/l/0/v', 'value': 'x'}])", "({'a': 1}, [{'op': 'remove', 'path': '/a/b'}])"],
mutants=[("return [t.replace(\"~1\", \"/\").replace(\"~0\", \"~\") for t in ptr.split(\"/\")[1:]]", "return [t.replace(\"~0\", \"~\").replace(\"~1\", \"/\") for t in ptr.split(\"/\")[1:]]"),
         ("                if get(doc, path) != op[\"value\"]:\n                    raise Fail", "                get(doc, path)"), ("        if i > n or (i == n and not allow_end):", "        if i >= n:"),
         ("doc = add(doc, path, copy.deepcopy(get(doc, parse(op[\"from\"]))))", "doc = add(doc, path, get(doc, parse(op[\"from\"])))")]))

P.append(dict(id="vhard_050", entry="url_normalize", prompt=r'''def url_normalize(url: str) -> str:
    """Normalize an absolute URL "scheme://authority path [?query] [#fragment]" (RFC 3986 syntax-based normalization):
    lower-case the scheme and the host (not the userinfo); in every component turn percent-encodings of unreserved
    characters (A-Z a-z 0-9 - . _ ~) into the characters themselves and write the hex digits of all other
    percent-encodings in upper case; drop an empty port and the default port (80 for http, 443 for https); remove "."
    and ".." segments from the path as in RFC 3986 section 5.2.4 (after the percent decoding); an empty path becomes "/".
    Everything else (userinfo, query, fragment, an IPv6 host in brackets) is kept as written apart from these rules.
    >>> url_normalize
    'http://User@example.com/a/c/~user?q=%3A#Frag'
    """
''', solution=r'''    import re
    UNRES = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
    def pct(s):
        def fix(m):
            ch = chr(int(m.group(1), 16))
            return ch if ch in UNRES else "%" + m.group(1).upper()
        return re.sub(r"%([0-9A-Fa-f]{2})", fix, s)
    def remove_dots(inp):
        out = []
        while inp:
            if inp.startswith("../"):
                inp = inp[3:]
            elif inp.startswith("./"):
                inp = inp[2:]
            elif inp.startswith("/./"):
                inp = inp[2:]
            elif inp == "/.":
                inp = "/"
            elif inp.startswith("/../"):
                inp = inp[3:]; out = out[:-1]
            elif inp == "/..":
                inp = "/"; out = out[:-1]
            elif inp in (".", ".."):
                inp = ""
            else:
                seg = re.match(r"/?[^/]*", inp).group(0); out.append(seg); inp = inp[len(seg):]
        return "".join(out)
    m = re.match(r"^([^:/?#]+):(//([^/?#]*))?([^?#]*)(\?([^#]*))?(#(.*))?$", url)
    scheme = m.group(1).lower(); auth = m.group(3) or ""; path = m.group(4); query = m.group(6); frag = m.group(8)
    userinfo = ""
    if "@" in auth:
        userinfo, _, hostport = auth.rpartition("@"); userinfo += "@"
    else:
        hostport = auth
    if hostport.startswith("["):
        end = hostport.index("]"); host = hostport[:end + 1]; rest = hostport[end + 1:]
        port = rest[1:] if rest.startswith(":") else None
    else:
        host, sep, port = hostport.partition(":")
        port = port if sep else None
    host = pct(host.lower())
    if port == "" or (scheme == "http" and port == "80") or (scheme == "https" and port == "443"):
        port = None
    path = remove_dots(pct(path)) or "/"
    out = scheme + "://" + pct(userinfo) + host + (":" + port if port is not None else "") + path
    if query is not None:
        out += "?" + pct(query)
    if frag is not None:
        out += "#" + pct(frag)
    return out
''', tests=["('HTTP://User@Example.COM:80/a/./b/../c/%7euser?q=%3a#Frag',)", "('http://example.com',)", "('https://Example.com:443',)", "('https://example.com:80/',)",
            "('http://example.com:/x',)", "('http://a/b/c/./../../g',)", "('http://a/b/c/d;p?q',)", "('http://a/../../../g',)", "('http://a/b/./g/.',)", "('http://a/b/g/..',)",
            "('http://a/mid/content=5/../6',)", "('http://a/%41%62%2d%5f%2e%7E%2f%2F%20%e2%82%ac',)", "('ftp://ME:Pass%3a@[2001:DB8::1]:21/%2E%2E/x/%2e/',)",
            "('http://h/a/..g/.g/g./g..',)", "('HTTPS://h.example:8443?x=%7e#%7e%2c',)", "('http://h/p?#',)", "('http://u:p@H:080/a//b/../c',)"],
mutants=[("path = remove_dots(pct(path)) or \"/\"", "path = pct(path) or \"/\""), ("if port == \"\" or (scheme == \"http\" and port == \"80\") or (scheme == \"https\" and port == \"443\"):", "if port == \"\":"),
         ("return ch if ch in UNRES else \"%\" + m.group(1).upper()", "return ch if ch in UNRES else \"%\" + m.group(1)"), ("path = remove_dots(pct(path)) or \"/\"", "path = pct(remove_dots(path)) or \"/\""),
         ("host = pct(host.lower())", "host = pct(host)")]))
