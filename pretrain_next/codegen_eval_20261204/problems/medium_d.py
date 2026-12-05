# EpodeCode medium 076-100 (2026-12-05). Original problems (classic ideas with their own specification); format: see build_codegen.py.
P = []

P.append(dict(id="medium_076", entry="version_compare", prompt='''def version_compare(a: str, b: str) -> int:
    """Compare two dotted version strings of non-negative integers ("1.10.0" vs "1.9"). Missing trailing parts count as 0
    and leading zeros inside a part are ignored. Return -1 if a < b, 1 if a > b, 0 if equal.
    >>> version_compare("1.10", "1.9.9")
    1
    >>> version_compare("1.0.0", "1")
    0
    """
''', solution='''    x = [int(p) for p in a.split(".")]; y = [int(p) for p in b.split(".")]
    n = max(len(x), len(y)); x += [0] * (n - len(x)); y += [0] * (n - len(y))
    return (x > y) - (x < y)
''', tests=["('1.10', '1.9.9')", "('1.0.0', '1')", "('0.1', '0.01')", "('2', '10')", "('1.2.3', '1.2.4')", "('7.5.2.4', '7.5.3')", "('3.0.0.0.1', '3')"],
mutants=[("x = [int(p) for p in a.split(\".\")]; y = [int(p) for p in b.split(\".\")]", "x = a.split(\".\"); y = b.split(\".\")"),
         ("x += [0] * (n - len(x)); y += [0] * (n - len(y))", "pass")]))

P.append(dict(id="medium_077", entry="schedule_order", prompt='''from typing import List, Tuple


def schedule_order(jobs: List[Tuple[str, int, int]]) -> List[str]:
    """jobs are (name, arrival_time, duration) for a single machine that never idles while a job is waiting. Whenever the
    machine becomes free it starts, among the jobs that have arrived, the one with the shortest duration (ties: earlier
    arrival, then name). If no job has arrived it waits for the next arrival. Return the names in the order they run.
    >>> schedule_order([("a", 0, 5), ("b", 1, 2), ("c", 2, 1), ("d", 10, 1)])
    ['a', 'c', 'b', 'd']
    """
''', solution='''    import heapq
    pending = sorted(jobs, key=lambda j: (j[1], j[0])); i = 0; t = 0; heap = []; out = []
    while i < len(pending) or heap:
        if not heap and t < pending[i][1]:
            t = pending[i][1]
        while i < len(pending) and pending[i][1] <= t:
            n, a, d = pending[i]; heapq.heappush(heap, (d, a, n)); i += 1
        d, a, n = heapq.heappop(heap); out.append(n); t += d
    return out
''', tests=["([('a', 0, 5), ('b', 1, 2), ('c', 2, 1), ('d', 10, 1)],)", "([],)", "([('x', 3, 2)],)", "([('a', 0, 1), ('b', 0, 1)],)",
            "([('long', 0, 10), ('s1', 1, 1), ('s2', 2, 1), ('mid', 3, 3)],)", "([('p', 5, 2), ('q', 0, 1), ('r', 6, 1)],)", "([('a', 0, 3), ('b', 3, 3), ('c', 3, 2)],)"],
mutants=[("heapq.heappush(heap, (d, a, n))", "heapq.heappush(heap, (a, d, n))"), ("while i < len(pending) and pending[i][1] <= t:", "while i < len(pending) and pending[i][1] < t:")]))

P.append(dict(id="medium_078", entry="bitmask_subsets_sum", prompt='''from typing import List


def bitmask_subsets_sum(nums: List[int], target: int) -> List[List[int]]:
    """All subsets of the positions of nums whose values sum to target, each given as the sorted list of its positions;
    the list of subsets is sorted. The empty subset counts when target is 0. len(nums) <= 15.
    >>> bitmask_subsets_sum([1, 2, 3], 3)
    [[0, 1], [2]]
    """
''', solution='''    n = len(nums); out = []
    for mask in range(1 << n):
        idx = [i for i in range(n) if mask >> i & 1]
        if sum(nums[i] for i in idx) == target:
            out.append(idx)
    return sorted(out)
''', tests=["([1, 2, 3], 3)", "([], 0)", "([], 1)", "([5], 0)", "([2, 2, 2], 4)", "([1, -1, 2, -2], 0)", "([3, 1, 4, 1, 5, 9, 2, 6], 10)"],
mutants=[("for mask in range(1 << n):", "for mask in range(1, 1 << n):"), ("return sorted(out)", "return out")]))

P.append(dict(id="medium_079", entry="ladder_length", prompt='''from typing import List


def ladder_length(begin: str, end: str, words: List[str]) -> int:
    """Number of words in the shortest sequence begin -> ... -> end where each step changes exactly one letter and every
    word after begin is in `words` (all words have the same length). Return 0 if end cannot be reached.
    begin == end gives 1.
    >>> ladder_length("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"])
    5
    """
''', solution='''    from collections import deque
    if begin == end:
        return 1
    vocab = set(words)
    if end not in vocab:
        return 0
    q = deque([(begin, 1)]); seen = {begin}
    while q:
        w, d = q.popleft()
        for i in range(len(w)):
            for ch in "abcdefghijklmnopqrstuvwxyz":
                nw = w[:i] + ch + w[i + 1:]
                if nw in vocab and nw not in seen:
                    if nw == end:
                        return d + 1
                    seen.add(nw); q.append((nw, d + 1))
    return 0
''', tests=["('hit', 'cog', ['hot', 'dot', 'dog', 'lot', 'log', 'cog'])", "('hit', 'cog', ['hot', 'dot', 'dog', 'lot', 'log'])", "('a', 'a', [])", "('a', 'c', ['a', 'b', 'c'])",
            "('abc', 'xyz', ['xbc', 'xyc', 'xyz', 'abz'])", "('lead', 'gold', ['load', 'goad', 'gold', 'lewd'])", "('cat', 'dog', ['cot', 'cog', 'dog', 'cag'])", "('ab', 'zz', ['zb', 'zz', 'ay', 'by', 'bz'])"],
mutants=[("w, d = q.popleft()", "w, d = q.pop()"), ("return d + 1", "return d")]))

P.append(dict(id="medium_080", entry="sliding_median", prompt='''from typing import List


def sliding_median(nums: List[int], k: int) -> List[float]:
    """Median of every window of k consecutive values (k >= 1), as floats; for even k the mean of the two middle values.
    [] if k > len(nums).
    >>> sliding_median([1, 3, -1, -3, 5, 3, 6, 7], 3)
    [1.0, -1.0, -1.0, 3.0, 5.0, 6.0]
    """
''', solution='''    from bisect import insort, bisect_left
    if k > len(nums):
        return []
    win = sorted(nums[:k]); out = []
    for i in range(k, len(nums) + 1):
        out.append(float(win[k // 2]) if k % 2 else (win[k // 2 - 1] + win[k // 2]) / 2)
        if i == len(nums):
            break
        win.pop(bisect_left(win, nums[i - k])); insort(win, nums[i])
    return out
''', tests=["([1, 3, -1, -3, 5, 3, 6, 7], 3)", "([], 1)", "([1, 2], 3)", "([5], 1)", "([1, 2, 3, 4], 2)", "([4, 4, 4, 4], 4)", "([9, 1, 8, 2, 7, 3], 4)"],
float_tol=1e-9,
mutants=[("win.pop(bisect_left(win, nums[i - k])); insort(win, nums[i])", "insort(win, nums[i]); win.pop(0)"),
         ("(win[k // 2 - 1] + win[k // 2]) / 2", "float(win[k // 2])")]))

P.append(dict(id="medium_081", entry="redundant_connection", prompt='''from typing import List, Tuple


def redundant_connection(edges: List[Tuple[int, int]]) -> Tuple[int, int]:
    """Undirected edges are added one by one between nodes 1..n; the graph was a tree plus exactly one extra edge. Return
    the first edge whose addition creates a cycle.
    >>> redundant_connection([(1, 2), (1, 3), (2, 3)])
    (2, 3)
    """
''', solution='''    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra == rb:
            return (a, b)
        parent[ra] = rb
    return ()
''', tests=["([(1, 2), (1, 3), (2, 3)],)", "([(1, 2), (2, 3), (3, 4), (1, 4), (1, 5)],)", "([(1, 2), (2, 1)],)", "([(3, 4), (1, 2), (2, 4), (3, 1)],)",
            "([(5, 1), (1, 2), (2, 3), (3, 4), (4, 5)],)"],
mutants=[("if ra == rb:", "if a == b:"), ("parent[ra] = rb", "parent[a] = b")]))

P.append(dict(id="medium_083", entry="compress_path_counts", prompt='''from typing import List


def compress_path_counts(paths: List[str]) -> List[str]:
    """paths are file paths like "a/b/c.txt". Return one line per directory that directly contains at least one file, in
    sorted order, formatted "dir: n" where n is the number of files directly inside; files at the top level count
    under the directory ".".
    >>> compress_path_counts(["a/b.txt", "a/c.txt", "d.txt", "a/x/y.txt"])
    ['.: 1', 'a: 2', 'a/x: 1']
    """
''', solution='''    count = {}
    for p in paths:
        d = p.rsplit("/", 1)[0] if "/" in p else "."
        count[d] = count.get(d, 0) + 1
    return [f"{d}: {n}" for d, n in sorted(count.items())]
''', tests=["(['a/b.txt', 'a/c.txt', 'd.txt', 'a/x/y.txt'],)", "([],)", "(['f'],)", "(['x/y/z/w.py', 'x/y/z/v.py', 'x/a.py'],)", "(['b/1', 'a/1', 'b/2'],)"],
mutants=[("d = p.rsplit(\"/\", 1)[0] if \"/\" in p else \".\"", "d = p.split(\"/\", 1)[0] if \"/\" in p else \".\""), ("for d, n in sorted(count.items())", "for d, n in count.items()")]))

P.append(dict(id="medium_084", entry="balanced_teams", prompt='''from typing import List


def balanced_teams(skills: List[int]) -> int:
    """Split the players (len(skills) <= 20) into two teams, each player on exactly one team (a team may be empty), so that
    the difference between the teams' total skills is as small as possible. Return that minimum difference.
    >>> balanced_teams([1, 6, 11, 5])
    1
    """
''', solution='''    total = sum(skills); reach = {0}
    for x in skills:
        reach |= {r + x for r in reach}
    return min(abs(total - 2 * r) for r in reach)
''', tests=["([1, 6, 11, 5],)", "([],)", "([7],)", "([3, 3],)", "([1, 2, 3, 4, 5, 6, 7],)", "([10, 20, 15, 5, 25],)", "([31, 26, 33, 21, 40],)", "([-3, 5, 2],)"],
mutants=[("reach |= {r + x for r in reach}", "reach = {r + x for r in reach}"), ("return min(abs(total - 2 * r) for r in reach)", "return min(abs(total - r) for r in reach)")]))

P.append(dict(id="medium_085", entry="pivot_table", prompt='''from typing import Dict, List, Tuple


def pivot_table(rows: List[Tuple[str, str, int]]) -> Dict[str, Dict[str, int]]:
    """rows are (region, product, amount). Return {region: {product: total amount}} with every region holding an entry for
    every product that appears anywhere (0 when the region never sold it).
    >>> pivot_table([("north", "tea", 3), ("south", "tea", 1), ("north", "tea", 2), ("south", "jam", 4)])
    {'north': {'jam': 0, 'tea': 5}, 'south': {'jam': 4, 'tea': 1}}
    """
''', solution='''    products = sorted({p for _, p, _ in rows})
    out = {}
    for r in sorted({r for r, _, _ in rows}):
        out[r] = {p: 0 for p in products}
    for r, p, a in rows:
        out[r][p] += a
    return out
''', tests=["([('north', 'tea', 3), ('south', 'tea', 1), ('north', 'tea', 2), ('south', 'jam', 4)],)", "([],)", "([('x', 'y', 0)],)",
            "([('b', 'p', 1), ('a', 'q', 2), ('b', 'q', -1), ('c', 'r', 5)],)"],
mutants=[("out[r] = {p: 0 for p in products}", "out[r] = {}"), ("out[r][p] += a", "out[r][p] = a")]))

P.append(dict(id="medium_086", entry="excel_column", prompt='''def excel_column(n: int) -> str:
    """Spreadsheet column label of the 1-based column number n: 1 -> "A", 26 -> "Z", 27 -> "AA", 702 -> "ZZ", 703 -> "AAA".
    >>> excel_column(28)
    'AB'
    """
''', solution='''    out = []
    while n > 0:
        n, r = divmod(n - 1, 26)
        out.append(chr(65 + r))
    return "".join(reversed(out))
''', tests=["(1,)", "(26,)", "(27,)", "(28,)", "(52,)", "(702,)", "(703,)", "(16384,)", "(18278,)"],
mutants=[("n, r = divmod(n - 1, 26)", "n, r = divmod(n, 26)"), ("return \"\".join(reversed(out))", "return \"\".join(out)")]))

P.append(dict(id="medium_087", entry="excel_number", prompt='''def excel_number(label: str) -> int:
    """Inverse of spreadsheet column labels: "A" -> 1, "Z" -> 26, "AA" -> 27, "ZZ" -> 702 (upper-case letters only).
    >>> excel_number("AB")
    28
    """
''', solution='''    n = 0
    for ch in label:
        n = n * 26 + (ord(ch) - 64)
    return n
''', tests=["('A',)", "('Z',)", "('AA',)", "('AB',)", "('AZ',)", "('ZZ',)", "('AAA',)", "('XFD',)"],
mutants=[("n = n * 26 + (ord(ch) - 64)", "n = n * 26 + (ord(ch) - 65)"), ("n = n * 26 + (ord(ch) - 64)", "n = n * 25 + (ord(ch) - 64)")]))

P.append(dict(id="medium_088", entry="rotate_string_steps", prompt='''def rotate_string_steps(a: str, b: str) -> int:
    """Smallest k >= 0 such that moving the first k characters of a to its end gives b; -1 if b is not a rotation of a.
    >>> rotate_string_steps("abcde", "cdeab")
    2
    >>> rotate_string_steps("aaa", "aaa")
    0
    """
''', solution='''    if len(a) != len(b):
        return -1
    if not a:
        return 0
    for k in range(len(a)):
        if a[k:] + a[:k] == b:
            return k
    return -1
''', tests=["('abcde', 'cdeab')", "('aaa', 'aaa')", "('', '')", "('ab', 'abc')", "('abc', 'acb')", "('abab', 'baba')", "('xyz', 'zxy')", "('', 'x')"],
mutants=[("if a[k:] + a[:k] == b:", "if a[:k] + a[k:] == b:"), ("if len(a) != len(b):\n        return -1", "if False:\n        return -1")]))

P.append(dict(id="medium_089", entry="minimum_platforms", prompt='''from typing import List


def minimum_platforms(arrivals: List[int], departures: List[int]) -> int:
    """Train i occupies a platform from arrivals[i] to departures[i] inclusive (times in minutes, arrival <= departure).
    A platform freed at time t cannot take a train arriving at the same time t. Return the number of platforms needed.
    >>> minimum_platforms([900, 940, 950, 1100], [910, 1200, 1120, 1130])
    3
    """
''', solution='''    events = sorted([(a, 0) for a in arrivals] + [(d, 1) for d in departures])
    cur = best = 0
    for _, kind in events:
        if kind == 0:
            cur += 1; best = max(best, cur)
        else:
            cur -= 1
    return best
''', tests=["([900, 940, 950, 1100], [910, 1200, 1120, 1130])", "([], [])", "([100], [200])", "([100, 200], [200, 300])", "([1, 2, 3], [10, 10, 10])",
            "([5, 5, 5], [5, 5, 5])", "([10, 20, 30], [15, 25, 35])"],
mutants=[("events = sorted([(a, 0) for a in arrivals] + [(d, 1) for d in departures])", "events = sorted([(a, 1) for a in arrivals] + [(d, 0) for d in departures])"),
         ("cur += 1; best = max(best, cur)", "best = max(best, cur); cur += 1")]))

P.append(dict(id="medium_090", entry="snake_ladders_moves", prompt='''from typing import Dict


def snake_ladders_moves(n: int, jumps: Dict[int, int]) -> int:
    """A board has squares 1..n. A move rolls a die (1-6) and advances that many squares (not past n). If the square
    reached is a key of jumps, the piece moves to jumps[square] (a ladder or a snake; at most one jump per move).
    Starting on square 1, return the fewest moves to reach square n, or -1 if impossible.
    >>> snake_ladders_moves(30, {3: 22, 5: 8, 11: 26, 20: 29, 17: 4, 19: 7, 27: 1, 21: 9})
    3
    """
''', solution='''    from collections import deque
    dist = {1: 0}; q = deque([1])
    while q:
        s = q.popleft()
        if s == n:
            return dist[s]
        for d in range(1, 7):
            t = s + d
            if t > n:
                break
            t = jumps.get(t, t)
            if t not in dist:
                dist[t] = dist[s] + 1; q.append(t)
    return -1
''', tests=["(30, {3: 22, 5: 8, 11: 26, 20: 29, 17: 4, 19: 7, 27: 1, 21: 9})", "(1, {})", "(7, {})", "(36, {})", "(10, {2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1})",
            "(100, {4: 95})", "(20, {13: 2})"],
mutants=[("t = jumps.get(t, t)", "pass"), ("s = q.popleft()", "s = q.pop()")]))

P.append(dict(id="medium_091", entry="calendar_conflicts", prompt='''from typing import List, Tuple


def calendar_conflicts(events: List[Tuple[str, int, int]]) -> List[Tuple[str, str]]:
    """events are (name, start, end) half-open intervals [start, end). Return every pair of names whose events overlap,
    each pair ordered alphabetically, the list sorted.
    >>> calendar_conflicts([("gym", 9, 10), ("call", 9, 11), ("lunch", 10, 12)])
    [('call', 'gym'), ('call', 'lunch')]
    """
''', solution='''    out = []
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            a, s1, e1 = events[i]; b, s2, e2 = events[j]
            if s1 < e2 and s2 < e1:
                out.append(tuple(sorted((a, b))))
    return sorted(out)
''', tests=["([('gym', 9, 10), ('call', 9, 11), ('lunch', 10, 12)],)", "([],)", "([('a', 1, 2)],)", "([('a', 1, 2), ('b', 2, 3)],)", "([('z', 0, 10), ('y', 2, 3), ('x', 4, 5)],)",
            "([('a', 5, 6), ('b', 5, 6), ('c', 5, 6)],)"],
mutants=[("if s1 < e2 and s2 < e1:", "if s1 <= e2 and s2 <= e1:"), ("out.append(tuple(sorted((a, b))))", "out.append((a, b))")]))

P.append(dict(id="medium_092", entry="longest_repeating_replacement", prompt='''def longest_repeating_replacement(s: str, k: int) -> int:
    """Length of the longest substring that can be turned into a run of one repeated character by changing at most k of its
    characters (k >= 0).
    >>> longest_repeating_replacement("AABABBA", 1)
    4
    """
''', solution='''    count = {}; lo = top = best = 0
    for hi, ch in enumerate(s):
        count[ch] = count.get(ch, 0) + 1; top = max(top, count[ch])
        while hi - lo + 1 - top > k:
            count[s[lo]] -= 1; lo += 1
        best = max(best, hi - lo + 1)
    return best
''', tests=["('AABABBA', 1)", "('', 2)", "('A', 0)", "('ABAB', 2)", "('ABCDE', 1)", "('AAAA', 0)", "('ABBBCBB', 1)", "('XYYXXYXY', 2)"],
mutants=[("while hi - lo + 1 - top > k:", "while hi - lo + 1 - top >= k:"), ("best = max(best, hi - lo + 1)", "best = max(best, hi - lo)")]))

P.append(dict(id="medium_093", entry="kth_in_matrix", prompt='''from typing import List


def kth_in_matrix(matrix: List[List[int]], k: int) -> int:
    """matrix is n x n with every row and every column sorted ascending. Return the k-th smallest element (1-based,
    duplicates counted).
    >>> kth_in_matrix([[1, 5, 9], [10, 11, 13], [12, 13, 15]], 8)
    13
    """
''', solution='''    import heapq
    n = len(matrix); heap = [(matrix[r][0], r, 0) for r in range(n)]
    heapq.heapify(heap)
    for _ in range(k - 1):
        v, r, c = heapq.heappop(heap)
        if c + 1 < n:
            heapq.heappush(heap, (matrix[r][c + 1], r, c + 1))
    return heap[0][0]
''', tests=["([[1, 5, 9], [10, 11, 13], [12, 13, 15]], 8)", "([[7]], 1)", "([[1, 2], [3, 4]], 3)", "([[1, 3, 5], [2, 4, 6], [3, 5, 7]], 5)", "([[1, 1], [1, 2]], 4)",
            "([[i * 4 + j for j in range(4)] for i in range(4)], 11)"],
mutants=[("for _ in range(k - 1):", "for _ in range(k):"), ("if c + 1 < n:", "if c + 1 < n - 1:")]))

P.append(dict(id="medium_094", entry="ip_to_int_range", prompt='''def ip_to_int_range(cidr: str) -> tuple:
    """Given an IPv4 CIDR block "a.b.c.d/p" (0 <= p <= 32), return (first, last): the smallest and largest addresses of the
    block as 32-bit integers (host bits of the given address are ignored).
    >>> ip_to_int_range("192.168.1.10/24")
    (3232235776, 3232236031)
    """
''', solution='''    ip, p = cidr.split("/"); p = int(p)
    n = 0
    for part in ip.split("."):
        n = n * 256 + int(part)
    mask = (0xFFFFFFFF << (32 - p)) & 0xFFFFFFFF
    first = n & mask
    return (first, first | (~mask & 0xFFFFFFFF))
''', tests=["('192.168.1.10/24',)", "('10.0.0.1/32',)", "('0.0.0.0/0',)", "('255.255.255.255/31',)", "('172.16.5.4/12',)", "('1.2.3.4/30',)"],
mutants=[("mask = (0xFFFFFFFF << (32 - p)) & 0xFFFFFFFF", "mask = (0xFFFFFFFF << p) & 0xFFFFFFFF"), ("n = n * 256 + int(part)", "n = n * 255 + int(part)")]))

P.append(dict(id="medium_095", entry="score_bowling", prompt='''from typing import List


def score_bowling(rolls: List[int]) -> int:
    """Total score of a complete ten-pin bowling game given the pins knocked down by each roll. A strike (10 in the first
    roll of a frame) scores 10 plus the next two rolls; a spare (two rolls summing to 10) scores 10 plus the next roll; the
    tenth frame includes its bonus rolls.
    >>> score_bowling([10] * 12)
    300
    >>> score_bowling([9, 1] * 10 + [9])
    190
    """
''', solution='''    total = 0; i = 0
    for _ in range(10):
        if rolls[i] == 10:
            total += 10 + rolls[i + 1] + rolls[i + 2]; i += 1
        elif rolls[i] + rolls[i + 1] == 10:
            total += 10 + rolls[i + 2]; i += 2
        else:
            total += rolls[i] + rolls[i + 1]; i += 2
    return total
''', tests=["([10] * 12,)", "([9, 1] * 10 + [9],)", "([0] * 20,)", "([1] * 20,)", "([10, 3, 4] + [0] * 16,)", "([5, 5, 3, 0] + [0] * 16,)",
            "([10, 10, 10, 7, 2, 8, 2, 0, 9, 10, 7, 3, 9, 0, 10, 10, 8],)"],
mutants=[("total += 10 + rolls[i + 1] + rolls[i + 2]; i += 1", "total += 10 + rolls[i + 1] + rolls[i + 2]; i += 2"),
         ("total += 10 + rolls[i + 2]; i += 2", "total += 10; i += 2")]))

P.append(dict(id="medium_096", entry="dedupe_emails", prompt='''from typing import List


def dedupe_emails(emails: List[str]) -> int:
    """Count distinct mailboxes. For an address local@domain: the domain is case-insensitive; in the local part, dots are
    ignored and everything from the first '+' on is ignored; the local part is case-sensitive.
    >>> dedupe_emails(["a.b+news@Mail.com", "ab@mail.com", "Ab@mail.com", "a.b@mail.org"])
    3
    """
''', solution='''    seen = set()
    for e in emails:
        local, domain = e.rsplit("@", 1)
        local = local.split("+", 1)[0].replace(".", "")
        seen.add((local, domain.lower()))
    return len(seen)
''', tests=["(['a.b+news@Mail.com', 'ab@mail.com', 'Ab@mail.com', 'a.b@mail.org'],)", "([],)", "(['x@y.z'],)", "(['x+1@y.z', 'x+2@Y.Z', 'x@y.z'],)",
            "(['a.b.c@d.e', 'abc@d.e', 'a+b.c@d.e', 'a@d.e'],)", "(['A@b.c', 'a@b.c'],)"],
mutants=[("local = local.split(\"+\", 1)[0].replace(\".\", \"\")", "local = local.replace(\".\", \"\").split(\"+\", 1)[0].lower()"),
         ("seen.add((local, domain.lower()))", "seen.add((local, domain))")]))

P.append(dict(id="medium_097", entry="bounded_knapsack_value", prompt='''from typing import List


def bounded_knapsack_value(weights: List[int], values: List[int], capacity: int) -> int:
    """Each item can be taken at most once. Return the largest total value whose total weight does not exceed capacity.
    >>> bounded_knapsack_value([1, 3, 4, 5], [1, 4, 5, 7], 7)
    9
    """
''', solution='''    best = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        for c in range(capacity, w - 1, -1):
            best[c] = max(best[c], best[c - w] + v)
    return best[capacity]
''', tests=["([1, 3, 4, 5], [1, 4, 5, 7], 7)", "([], [], 5)", "([5], [10], 4)", "([5], [10], 5)", "([2, 2, 2], [3, 3, 3], 5)", "([10, 20, 30], [60, 100, 120], 50)",
            "([3, 4, 5, 9, 4], [3, 4, 4, 10, 4], 11)"],
mutants=[("for c in range(capacity, w - 1, -1):", "for c in range(w, capacity + 1):"), ("best[c] = max(best[c], best[c - w] + v)", "best[c] = best[c - w] + v")]))

P.append(dict(id="medium_098", entry="valid_word_square", prompt='''from typing import List


def valid_word_square(words: List[str]) -> bool:
    """True if reading the k-th row equals reading the k-th column for every k (rows may have different lengths; a missing
    character never matches an existing one).
    >>> valid_word_square(["abcd", "bnrt", "crm", "dt"])
    True
    >>> valid_word_square(["ball", "area", "read", "lady"])
    False
    """
''', solution='''    for r, w in enumerate(words):
        for c, ch in enumerate(w):
            if c >= len(words) or r >= len(words[c]) or words[c][r] != ch:
                return False
    return True
''', tests=["(['abcd', 'bnrt', 'crm', 'dt'],)", "(['ball', 'area', 'read', 'lady'],)", "([],)", "(['a'],)", "(['ab', 'b'],)", "(['ab', 'bc', 'c'],)",
            "(['abc', 'b'],)", "(['ball', 'asee', 'lett', 'le'],)"],
mutants=[("if c >= len(words) or r >= len(words[c]) or words[c][r] != ch:", "if c < len(words) and r < len(words[c]) and words[c][r] != ch:"),
         ("for c, ch in enumerate(w):", "for c, ch in list(enumerate(w))[:1]:")]))

P.append(dict(id="medium_099", entry="wildcard_match", prompt='''def wildcard_match(text: str, pattern: str) -> bool:
    """Whole-string match where '?' in pattern matches any single character and '*' matches any sequence (including empty).
    >>> wildcard_match("abcde", "a*d?")
    True
    >>> wildcard_match("abc", "a?")
    False
    """
''', solution='''    m, n = len(text), len(pattern)
    dp = [[False] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = True
    for j in range(1, n + 1):
        dp[0][j] = dp[0][j - 1] and pattern[j - 1] == "*"
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pattern[j - 1] == "*":
                dp[i][j] = dp[i][j - 1] or dp[i - 1][j]
            elif pattern[j - 1] == "?" or pattern[j - 1] == text[i - 1]:
                dp[i][j] = dp[i - 1][j - 1]
    return dp[m][n]
''', tests=["('abcde', 'a*d?')", "('abc', 'a?')", "('', '')", "('', '*')", "('', '?')", "('abc', '***')", "('aaab', 'a*b')", "('abc', '*c*')", "('mississippi', 'm??*ss*?i*pi')",
            "('ab', '*?*?*?')"],
mutants=[("dp[i][j] = dp[i][j - 1] or dp[i - 1][j]", "dp[i][j] = dp[i][j - 1]"), ("dp[0][j] = dp[0][j - 1] and pattern[j - 1] == \"*\"", "dp[0][j] = False")]))

P.append(dict(id="medium_100", entry="summary_ranges_step", prompt='''from typing import List


def summary_ranges_step(nums: List[int]) -> List[str]:
    """nums is sorted ascending without duplicates. Group maximal runs where consecutive values differ by exactly 1 and
    describe each run: a single value as "x", two values as "x,y", three or more as "x->y".
    >>> summary_ranges_step([0, 1, 2, 4, 5, 7])
    ['0->2', '4,5', '7']
    """
''', solution='''    out = []; i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j == i:
            out.append(str(nums[i]))
        elif j == i + 1:
            out.append(f"{nums[i]},{nums[j]}")
        else:
            out.append(f"{nums[i]}->{nums[j]}")
        i = j + 1
    return out
''', tests=["([0, 1, 2, 4, 5, 7],)", "([],)", "([3],)", "([1, 2],)", "([-3, -2, -1, 5, 6, 10],)", "([1, 3, 5, 7],)", "(list(range(20)),)"],
mutants=[("elif j == i + 1:", "elif j == i + 2:"), ("while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:", "while j + 1 < len(nums) and nums[j + 1] <= nums[j] + 2:")]))
