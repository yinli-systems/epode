# EpodeCode medium 051-075 (2026-12-05). Original problems (classic ideas with their own specification); format: see build_codegen.py.
P = []

P.append(dict(id="medium_051", entry="balanced_split_index", prompt='''from typing import List


def balanced_split_index(weights: List[int]) -> int:
    """Return the smallest index i (0 < i < len(weights)) such that sum(weights[:i]) equals sum(weights[i:]), or -1 if
    there is none.
    >>> balanced_split_index([1, 2, 3, 3, 2, 1])
    3
    >>> balanced_split_index([1, 1, 1])
    -1
    """
''', solution='''    total = sum(weights); left = 0
    for i in range(1, len(weights)):
        left += weights[i - 1]
        if 2 * left == total:
            return i
    return -1
''', tests=["([1, 2, 3, 3, 2, 1],)", "([1, 1, 1],)", "([],)", "([5],)", "([2, 2],)", "([0, 0, 0],)", "([3, -1, 2, 0, 4],)", "([1, -1, 1, -1],)"],
mutants=[("for i in range(1, len(weights)):", "for i in range(len(weights)):"), ("if 2 * left == total:", "if left == total:")]))

P.append(dict(id="medium_052", entry="unique_sorted_triples", prompt='''from typing import List, Tuple


def unique_sorted_triples(nums: List[int], target: int) -> List[Tuple[int, int, int]]:
    """All distinct value triples (a, b, c) with a <= b <= c, taken from three different positions of nums, whose sum is
    target. Return them sorted ascending.
    >>> unique_sorted_triples([-1, 0, 1, 2, -1, -4], 0)
    [(-1, -1, 2), (-1, 0, 1)]
    """
''', solution='''    a = sorted(nums); n = len(a); out = []
    for i in range(n - 2):
        if i and a[i] == a[i - 1]:
            continue
        lo, hi = i + 1, n - 1
        while lo < hi:
            s = a[i] + a[lo] + a[hi]
            if s < target:
                lo += 1
            elif s > target:
                hi -= 1
            else:
                out.append((a[i], a[lo], a[hi]))
                lo += 1
                while lo < hi and a[lo] == a[lo - 1]:
                    lo += 1
    return out
''', tests=["([-1, 0, 1, 2, -1, -4], 0)", "([], 0)", "([1, 2], 3)", "([0, 0, 0, 0], 0)", "([1, 2, 3, 4, 5], 9)", "([2, 2, 2, 2], 6)",
            "([-2, 0, 1, 1, 2], 0)", "([3, -3, 0, 6, -6, 3], 0)"],
mutants=[("if i and a[i] == a[i - 1]:\n            continue", "if False:\n            continue"), ("while lo < hi and a[lo] == a[lo - 1]:\n                    lo += 1", "pass")]))

P.append(dict(id="medium_053", entry="search_rotated", prompt='''from typing import List


def search_rotated(nums: List[int], target: int) -> int:
    """nums is a strictly increasing list that was rotated at some unknown point (e.g. [4, 5, 6, 0, 1, 2]). Return the index
    of target in nums or -1. The function must handle the unrotated and empty cases too.
    >>> search_rotated([4, 5, 6, 7, 0, 1, 2], 0)
    4
    >>> search_rotated([4, 5, 6, 7, 0, 1, 2], 3)
    -1
    """
''', solution='''    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[lo] <= nums[mid]:
            if nums[lo] <= target < nums[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return -1
''', tests=["([4, 5, 6, 7, 0, 1, 2], 0)", "([4, 5, 6, 7, 0, 1, 2], 3)", "([], 1)", "([1], 1)", "([1, 3], 3)", "([3, 1], 1)", "([5, 6, 7, 8, 9, 1, 2, 3], 9)",
            "([1, 2, 3, 4, 5], 1)", "([2, 3, 4, 5, 1], 1)", "([6, 7, 1, 2, 3, 4, 5], 7)", "([6, 7, 8, 1, 2, 3, 4], 4)"],
mutants=[("if nums[lo] <= nums[mid]:", "if nums[lo] < nums[mid]:"), ("if nums[mid] < target <= nums[hi]:", "if nums[mid] < target < nums[hi]:")]))

P.append(dict(id="medium_054", entry="minimal_window", prompt='''def minimal_window(s: str, chars: str) -> str:
    """The shortest substring of s that contains every character of chars with at least the same multiplicity.
    If several are equally short return the leftmost; if there is none (or chars is empty) return "".
    >>> minimal_window("ADOBECODEBANC", "ABC")
    'BANC'
    >>> minimal_window("aa", "aaa")
    ''
    """
''', solution='''    if not chars:
        return ""
    need = {}
    for c in chars:
        need[c] = need.get(c, 0) + 1
    missing = len(chars); best = (float("inf"), 0); lo = 0
    for hi, c in enumerate(s):
        if need.get(c, 0) > 0:
            missing -= 1
        need[c] = need.get(c, 0) - 1
        while missing == 0:
            if hi - lo + 1 < best[0]:
                best = (hi - lo + 1, lo)
            need[s[lo]] += 1
            if need[s[lo]] > 0:
                missing += 1
            lo += 1
    return "" if best[0] == float("inf") else s[best[1]:best[1] + best[0]]
''', tests=["('ADOBECODEBANC', 'ABC')", "('aa', 'aaa')", "('a', '')", "('', 'a')", "('a', 'a')", "('abcabc', 'cba')", "('aaflslflsldkalskaaa', 'aaa')",
            "('this is a test string', 'tist')", "('bacab', 'ab')"],
mutants=[("if hi - lo + 1 < best[0]:", "if hi - lo + 1 <= best[0]:"), ("if need.get(c, 0) > 0:\n            missing -= 1", "if c in chars:\n            missing -= 1")]))

P.append(dict(id="medium_055", entry="decode_nested", prompt='''def decode_nested(s: str) -> str:
    """Expand an encoding where k[text] means text repeated k times (k >= 1, possibly several digits); brackets nest.
    Letters outside brackets are copied as they are.
    >>> decode_nested("3[a]2[bc]")
    'aaabcbc'
    >>> decode_nested("2[a3[c]]x")
    'acccacccx'
    """
''', solution='''    stack = []; cur = ""; num = 0
    for ch in s:
        if ch.isdigit():
            num = num * 10 + int(ch)
        elif ch == "[":
            stack.append((cur, num)); cur, num = "", 0
        elif ch == "]":
            prev, k = stack.pop(); cur = prev + cur * k
        else:
            cur += ch
    return cur
''', tests=["('3[a]2[bc]',)", "('2[a3[c]]x',)", "('',)", "('abc',)", "('10[z]',)", "('2[2[2[q]]]',)", "('ab2[cd]ef',)", "('1[a1[b1[c]]]',)"],
mutants=[("num = num * 10 + int(ch)", "num = int(ch)"), ("prev, k = stack.pop(); cur = prev + cur * k", "prev, k = stack.pop(); cur = cur * k + prev")]))

P.append(dict(id="medium_056", entry="asteroid_survivors", prompt='''from typing import List


def asteroid_survivors(rocks: List[int]) -> List[int]:
    """Each non-zero integer is a rock moving right (positive) or left (negative) with size abs(value), all at the same
    speed. When a right-mover meets a left-mover the smaller one is destroyed; equal sizes destroy each other. Rocks moving
    in the same direction never meet. Return the rocks that remain, in order.
    >>> asteroid_survivors([5, 10, -5])
    [5, 10]
    >>> asteroid_survivors([8, -8])
    []
    >>> asteroid_survivors([-2, -1, 1, 2])
    [-2, -1, 1, 2]
    """
''', solution='''    st = []
    for r in rocks:
        alive = True
        while alive and r < 0 and st and st[-1] > 0:
            if st[-1] < -r:
                st.pop()
            elif st[-1] == -r:
                st.pop(); alive = False
            else:
                alive = False
        if alive:
            st.append(r)
    return st
''', tests=["([5, 10, -5],)", "([8, -8],)", "([-2, -1, 1, 2],)", "([],)", "([10, 2, -5],)", "([1, -2, -2, -2],)", "([3, 5, -6, 2, -1, 4],)", "([2, -1, 1, -2],)"],
mutants=[("if st[-1] < -r:", "if st[-1] <= -r:"), ("while alive and r < 0 and st and st[-1] > 0:", "while alive and r < 0 and st:")]))

P.append(dict(id="medium_057", entry="trapped_rain", prompt='''from typing import List


def trapped_rain(heights: List[int]) -> int:
    """Bars of the given non-negative heights stand side by side, each one unit wide. Return how many units of water stay
    trapped between them after rain.
    >>> trapped_rain([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1])
    6
    """
''', solution='''    lo, hi = 0, len(heights) - 1
    lmax = rmax = water = 0
    while lo < hi:
        if heights[lo] < heights[hi]:
            lmax = max(lmax, heights[lo]); water += lmax - heights[lo]; lo += 1
        else:
            rmax = max(rmax, heights[hi]); water += rmax - heights[hi]; hi -= 1
    return water
''', tests=["([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1],)", "([],)", "([5],)", "([4, 2, 0, 3, 2, 5],)", "([1, 2, 3, 4],)", "([5, 0, 5],)", "([3, 0, 0, 2, 0, 4],)",
            "([2, 0, 2, 0, 2],)"],
mutants=[("lmax = max(lmax, heights[lo]); water += lmax - heights[lo]; lo += 1", "water += lmax - heights[lo]; lmax = max(lmax, heights[lo]); lo += 1"),
         ("if heights[lo] < heights[hi]:", "if heights[lo] > heights[hi]:")]))

P.append(dict(id="medium_058", entry="largest_rectangle", prompt='''from typing import List


def largest_rectangle(heights: List[int]) -> int:
    """Bars of width 1 with the given non-negative heights stand side by side. Return the largest area of an axis-aligned
    rectangle that fits entirely inside the bars.
    >>> largest_rectangle([2, 1, 5, 6, 2, 3])
    10
    """
''', solution='''    st = []; best = 0
    for i, h in enumerate(heights + [0]):
        start = i
        while st and st[-1][1] >= h:
            j, hh = st.pop()
            best = max(best, hh * (i - j)); start = j
        st.append((start, h))
    return best
''', tests=["([2, 1, 5, 6, 2, 3],)", "([],)", "([7],)", "([2, 4],)", "([1, 1, 1, 1],)", "([6, 2, 5, 4, 5, 1, 6],)", "([0, 0, 3, 0],)", "([5, 4, 3, 2, 1],)"],
mutants=[("j, hh = st.pop()\n            best = max(best, hh * (i - j)); start = j", "j, hh = st.pop()\n            best = max(best, hh * (i - j))"),
         ("for i, h in enumerate(heights + [0]):", "for i, h in enumerate(heights):")]))

P.append(dict(id="medium_059", entry="longest_consecutive_run", prompt='''from typing import List


def longest_consecutive_run(nums: List[int]) -> int:
    """Length of the longest run of consecutive integers (x, x+1, x+2, ...) that all appear in nums, in any order.
    Duplicates count once.
    >>> longest_consecutive_run([100, 4, 200, 1, 3, 2])
    4
    """
''', solution='''    s = set(nums); best = 0
    for x in s:
        if x - 1 not in s:
            y = x
            while y + 1 in s:
                y += 1
            best = max(best, y - x + 1)
    return best
''', tests=["([100, 4, 200, 1, 3, 2],)", "([],)", "([7],)", "([1, 2, 2, 3],)", "([0, -1, -2, 5, 6],)", "([10, 30, 20],)", "([9, 1, 4, 7, 3, -1, 0, 5, 8, -1, 6],)"],
mutants=[("best = max(best, y - x + 1)", "best = max(best, y - x)"), ("while y + 1 in s:", "while y + 1 in s and y - x < 3:")]))

P.append(dict(id="medium_060", entry="rank_scores", prompt='''from typing import List


def rank_scores(scores: List[int]) -> List[int]:
    """Competition ranking ("1224"): the highest score gets rank 1, equal scores share a rank, and the next distinct score
    gets the rank equal to 1 + the number of strictly higher scores. Return the ranks in the input order.
    >>> rank_scores([90, 70, 90, 50])
    [1, 3, 1, 4]
    """
''', solution='''    return [1 + sum(1 for t in scores if t > s) for s in scores]
''', tests=["([90, 70, 90, 50],)", "([],)", "([5],)", "([1, 2, 3],)", "([3, 3, 3],)", "([10, 20, 20, 30, 10],)", "([-1, 0, -1, 0],)"],
mutants=[("if t > s", "if t >= s"), ("return [1 + sum(", "return [sum(")]))

P.append(dict(id="medium_061", entry="valid_sudoku_rows", prompt='''from typing import List


def valid_sudoku_rows(board: List[str]) -> bool:
    """board is 9 strings of 9 characters, digits '1'-'9' or '.' for empty. Return True if no digit repeats within any row,
    any column, or any of the nine 3x3 boxes (the board need not be solvable or complete).
    >>> valid_sudoku_rows(["53..7....", "6..195...", ".98....6.", "8...6...3", "4..8.3..1", "7...2...6", ".6....28.", "...419..5", "....8..79"])
    True
    """
''', solution='''    seen = set()
    for r in range(9):
        for c in range(9):
            d = board[r][c]
            if d == ".":
                continue
            keys = (("r", r, d), ("c", c, d), ("b", r // 3, c // 3, d))
            if any(k in seen for k in keys):
                return False
            seen.update(keys)
    return True
''', tests=["(['53..7....', '6..195...', '.98....6.', '8...6...3', '4..8.3..1', '7...2...6', '.6....28.', '...419..5', '....8..79'],)",
            "(['83..7....', '6..195...', '.98....6.', '8...6...3', '4..8.3..1', '7...2...6', '.6....28.', '...419..5', '....8..79'],)",
            "(['.........'] * 9,)", "(['1........', '.........', '..1......', '.........', '.........', '.........', '.........', '.........', '.........'],)",
            "(['123456789', '.........', '.........', '.........', '.........', '.........', '.........', '.........', '........1'],)",
            "(['1........', '.........', '.........', '.........', '.........', '.........', '.........', '.........', '1........'],)"],
mutants=[("(\"b\", r // 3, c // 3, d)", "(\"b\", r // 3, d)"), ("(\"c\", c, d)", "(\"r\", c, d)")]))

P.append(dict(id="medium_062", entry="deepest_bracket_content", prompt='''def deepest_bracket_content(s: str) -> str:
    """s contains properly nested brackets of the kinds (), [] and {} mixed with other characters. Return the text strictly
    inside the most deeply nested bracket pair; if several pairs reach the maximum depth, the leftmost one. Return "" if s
    has no brackets.
    >>> deepest_bracket_content("a(b[c{d}e]f)g{h}")
    'd'
    >>> deepest_bracket_content("(x)(y(z))")
    'z'
    """
''', solution='''    depth = best = 0; res = ""; opens = []
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1; opens.append(i)
        elif ch in ")]}":
            j = opens.pop()
            if depth > best:
                best = depth; res = s[j + 1:i]
            depth -= 1
    return res
''', tests=["('a(b[c{d}e]f)g{h}',)", "('(x)(y(z))',)", "('',)", "('abc',)", "('()',)", "('[a][b]',)", "('{(a)(b)}',)", "('((1)(2(3)(4)))',)"],
mutants=[("if depth > best:", "if depth >= best:"), ("best = depth; res = s[j + 1:i]", "best = depth; res = s[j:i + 1]")]))

P.append(dict(id="medium_063", entry="kth_permutation", prompt='''def kth_permutation(n: int, k: int) -> str:
    """The k-th (1-based) permutation, in lexicographic order, of the digits 1..n (1 <= n <= 9, 1 <= k <= n!).
    >>> kth_permutation(3, 3)
    '213'
    >>> kth_permutation(4, 9)
    '2314'
    """
''', solution='''    from math import factorial
    digits = [str(i) for i in range(1, n + 1)]
    k -= 1; out = []
    for i in range(n, 0, -1):
        f = factorial(i - 1)
        idx, k = divmod(k, f)
        out.append(digits.pop(idx))
    return "".join(out)
''', tests=["(3, 3)", "(4, 9)", "(1, 1)", "(3, 1)", "(3, 6)", "(5, 120)", "(9, 1)", "(9, 362880)", "(6, 400)"],
mutants=[("k -= 1; out = []", "out = []"), ("f = factorial(i - 1)", "f = factorial(i)")]))

P.append(dict(id="medium_064", entry="safe_intervals", prompt='''from typing import List, Tuple


def safe_intervals(busy: List[Tuple[int, int]], day_start: int, day_end: int, minimum: int) -> List[Tuple[int, int]]:
    """busy holds half-open meetings [s, e), possibly overlapping and unsorted. Return the free intervals [a, b) inside
    [day_start, day_end) that are at least `minimum` long, in time order.
    >>> safe_intervals([(10, 11), (12, 14), (13, 15)], 9, 17, 1)
    [(9, 10), (11, 12), (15, 17)]
    """
''', solution='''    out = []; t = day_start
    for s, e in sorted(busy):
        s, e = max(s, day_start), min(e, day_end)
        if s >= e:
            continue
        if s - t >= minimum:
            out.append((t, s))
        t = max(t, e)
    if day_end - t >= minimum:
        out.append((t, day_end))
    return out
''', tests=["([(10, 11), (12, 14), (13, 15)], 9, 17, 1)", "([], 9, 17, 1)", "([(9, 17)], 9, 17, 1)", "([(8, 10), (16, 20)], 9, 17, 2)",
            "([(10, 11), (11, 12)], 9, 13, 1)", "([(12, 13), (9, 10)], 9, 14, 2)", "([(10, 11), (11, 12), (14, 15)], 9, 16, 2)", "([(1, 3)], 5, 8, 1)", "([(10, 14), (11, 12)], 9, 17, 1)"],
mutants=[("t = max(t, e)", "t = e"), ("if s - t >= minimum:", "if s - t > minimum:")]))

P.append(dict(id="medium_065", entry="matrix_path_sum", prompt='''from typing import List


def matrix_path_sum(grid: List[List[int]]) -> int:
    """Minimum sum of a path from the top-left to the bottom-right cell of a non-empty grid, moving only right or down
    (both end cells are included in the sum; values may be negative).
    >>> matrix_path_sum([[1, 3, 1], [1, 5, 1], [4, 2, 1]])
    7
    """
''', solution='''    R, C = len(grid), len(grid[0])
    dp = [0] * C
    for r in range(R):
        for c in range(C):
            if r == 0 and c == 0:
                dp[c] = grid[0][0]
            elif r == 0:
                dp[c] = dp[c - 1] + grid[r][c]
            elif c == 0:
                dp[c] = dp[c] + grid[r][c]
            else:
                dp[c] = min(dp[c], dp[c - 1]) + grid[r][c]
    return dp[-1]
''', tests=["([[1, 3, 1], [1, 5, 1], [4, 2, 1]],)", "([[5]],)", "([[1, 2, 3]],)", "([[1], [2], [3]],)", "([[1, -5], [3, 1]],)", "([[0, 0, 0], [0, 9, 0], [0, 0, 0]],)",
            "([[2, 9, 1, 1], [1, 9, 9, 1], [1, 1, 1, 1]],)"],
mutants=[("dp[c] = min(dp[c], dp[c - 1]) + grid[r][c]", "dp[c] = max(dp[c], dp[c - 1]) + grid[r][c]"), ("dp[c] = dp[c] + grid[r][c]", "dp[c] = grid[r][c]")]))

P.append(dict(id="medium_067", entry="flood_fill_count", prompt='''from typing import List


def flood_fill_count(grid: List[str], row: int, col: int) -> int:
    """Count the cells reachable from (row, col) by moving up, down, left or right through cells holding the same character
    as the start cell (the start cell counts).
    >>> flood_fill_count(["aab", "abb", "bba"], 0, 0)
    3
    """
''', solution='''    R, C = len(grid), len(grid[0]); ch = grid[row][col]
    seen = {(row, col)}; stack = [(row, col)]
    while stack:
        r, c = stack.pop()
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] == ch and (nr, nc) not in seen:
                seen.add((nr, nc)); stack.append((nr, nc))
    return len(seen)
''', tests=["(['aab', 'abb', 'bba'], 0, 0)", "(['aab', 'abb', 'bba'], 0, 2)", "(['x'], 0, 0)", "(['....', '.##.', '....'], 1, 1)", "(['....', '.##.', '....'], 0, 0)",
            "(['abab', 'baba'], 1, 1)"],
mutants=[("for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):", "for nr, nc in ((r + 1, c), (r, c + 1)):"), ("return len(seen)", "return len(seen) - 1")]))

P.append(dict(id="medium_068", entry="parse_csv_line", prompt='''from typing import List


def parse_csv_line(line: str) -> List[str]:
    """Split one CSV line into fields. Fields are separated by commas; a field may be wrapped in double quotes, in which case
    it may contain commas, and a doubled quote "" inside it stands for one quote character. Unquoted fields are taken
    as they are (no trimming). An empty line is one empty field.
    >>> parse_csv_line('a,"b,c",d')
    ['a', 'b,c', 'd']
    >>> parse_csv_line('"say ""hi"" now",x,')
    ['say "hi" now', 'x', '']
    """
''', solution='''    out = []; cur = []; i = 0; quoted = False
    while i < len(line):
        ch = line[i]
        if quoted:
            if ch == '"':
                if i + 1 < len(line) and line[i + 1] == '"':
                    cur.append('"'); i += 1
                else:
                    quoted = False
            else:
                cur.append(ch)
        elif ch == '"':
            quoted = True
        elif ch == ",":
            out.append("".join(cur)); cur = []
        else:
            cur.append(ch)
        i += 1
    out.append("".join(cur))
    return out
''', tests=["Q = chr(34)\nargs = ('a,' + Q + 'b,c' + Q + ',d',)", "Q = chr(34)\nargs = (Q + 'say ' + Q * 2 + 'hi' + Q * 3 + ',x,',)", "('',)", "('one',)",
            "(',,',)", "Q = chr(34)\nargs = (Q * 2 + ',' + Q + 'x' + Q,)", "('a b , c',)", "Q = chr(34)\nargs = (Q + 'a,b' + Q + ',' + Q + 'c' + Q * 2 + 'd' + Q,)", "Q = chr(34)\nargs = (Q + 'a' + Q * 2 + ',b' + Q,)"],
mutants=[("cur.append('\"'); i += 1", "cur.append('\"')"), ("out.append(\"\".join(cur))\n    return out", "if cur:\n        out.append(\"\".join(cur))\n    return out")]))

P.append(dict(id="medium_069", entry="min_window_sum_at_least", prompt='''from typing import List


def min_window_sum_at_least(nums: List[int], target: int) -> int:
    """nums are positive integers. Return the length of the shortest contiguous subarray whose sum is at least target,
    or 0 if there is none.
    >>> min_window_sum_at_least([2, 3, 1, 2, 4, 3], 7)
    2
    """
''', solution='''    best = float("inf"); lo = s = 0
    for hi, x in enumerate(nums):
        s += x
        while s >= target:
            best = min(best, hi - lo + 1); s -= nums[lo]; lo += 1
    return 0 if best == float("inf") else best
''', tests=["([2, 3, 1, 2, 4, 3], 7)", "([], 1)", "([1, 1, 1], 5)", "([5], 5)", "([1, 4, 4], 4)", "([1, 2, 3, 4, 5], 11)", "([1] * 30, 30)"],
mutants=[("while s >= target:", "while s > target:"), ("best = min(best, hi - lo + 1); s -= nums[lo]; lo += 1", "best = min(best, hi - lo); s -= nums[lo]; lo += 1")]))

P.append(dict(id="medium_070", entry="integer_partitions", prompt='''def integer_partitions(n: int, largest: int) -> int:
    """Number of ways to write n (n >= 0) as a sum of positive integers that are each at most `largest`, ignoring order.
    n = 0 has exactly one (empty) partition.
    >>> integer_partitions(5, 5)
    7
    >>> integer_partitions(5, 2)
    3
    """
''', solution='''    ways = [1] + [0] * n
    for part in range(1, largest + 1):
        for s in range(part, n + 1):
            ways[s] += ways[s - part]
    return ways[n]
''', tests=["(5, 5)", "(5, 2)", "(0, 3)", "(1, 1)", "(10, 10)", "(10, 3)", "(30, 30)", "(7, 100)"],
mutants=[("for part in range(1, largest + 1):", "for part in range(1, largest):"), ("ways = [1] + [0] * n", "ways = [0] * (n + 1)")]))

P.append(dict(id="medium_071", entry="hamming_closest", prompt='''from typing import List


def hamming_closest(words: List[str], query: str) -> str:
    """Among the words that have the same length as query, return the one with the fewest positions where it differs from
    query; ties go to the alphabetically smallest word. Return "" if no word has that length.
    >>> hamming_closest(["cart", "card", "bard", "cat"], "bars")
    'bard'
    """
''', solution='''    cands = [w for w in words if len(w) == len(query)]
    if not cands:
        return ""
    return min(cands, key=lambda w: (sum(a != b for a, b in zip(w, query)), w))
''', tests=["(['cart', 'card', 'bard', 'cat'], 'bars')", "([], 'a')", "(['ab', 'abc'], 'x')", "(['abc', 'abd', 'abe'], 'abz')", "(['zzz', 'aaa'], 'aza')",
            "(['hello', 'world', 'hellp'], 'hellx')", "(['dog', 'cog'], 'xog')"],
mutants=[("key=lambda w: (sum(a != b for a, b in zip(w, query)), w)", "key=lambda w: sum(a != b for a, b in zip(w, query))"),
         ("cands = [w for w in words if len(w) == len(query)]", "cands = list(words)")]))

P.append(dict(id="medium_072", entry="collapse_spaces_tokens", prompt='''from typing import List


def collapse_spaces_tokens(text: str) -> List[str]:
    """Split text into tokens: maximal runs of letters or digits are word tokens, and every other non-space character is a
    token on its own. Whitespace only separates tokens.
    >>> collapse_spaces_tokens("Hi, it's 9am!")
    ['Hi', ',', 'it', "'", 's', '9am', '!']
    """
''', solution='''    out = []; cur = []
    for ch in text:
        if ch.isalnum():
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur)); cur = []
            if not ch.isspace():
                out.append(ch)
    if cur:
        out.append("".join(cur))
    return out
''', tests=["(\"Hi, it's 9am!\",)", "('',)", "('   ',)", "('a+b=c',)", "('x  y',)", "('...',)", "('end.',)", "('C3PO & R2-D2',)"],
mutants=[("if cur:\n        out.append(\"\".join(cur))\n    return out", "return out"), ("if not ch.isspace():", "if True:")]))

P.append(dict(id="medium_073", entry="matrix_multiply", prompt='''from typing import List


def matrix_multiply(a: List[List[int]], b: List[List[int]]) -> List[List[int]]:
    """Product of an m x n matrix a and an n x p matrix b (all dimensions >= 1).
    >>> matrix_multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]])
    [[19, 22], [43, 50]]
    """
''', solution='''    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]
''', tests=["([[1, 2], [3, 4]], [[5, 6], [7, 8]])", "([[2]], [[3]])", "([[1, 2, 3]], [[1], [2], [3]])", "([[1], [2]], [[3, 4]])", "([[0, 1], [1, 0]], [[1, 2], [3, 4]])",
            "([[1, -1, 2], [0, 3, 1]], [[2, 1], [1, 0], [0, -2]])"],
mutants=[("a[i][k] * b[k][j]", "a[i][k] * b[j][k] if j < len(b) and k < len(b[0]) else 0"), ("for k in range(len(b))", "for k in range(len(b) - 1)")]))

P.append(dict(id="medium_074", entry="next_greater_circular", prompt='''from typing import List


def next_greater_circular(nums: List[int]) -> List[int]:
    """For each element, the first strictly greater element found by walking forward and wrapping around to the start;
    -1 if there is none.
    >>> next_greater_circular([1, 2, 1])
    [2, -1, 2]
    """
''', solution='''    n = len(nums); out = [-1] * n; st = []
    for i in range(2 * n):
        x = nums[i % n]
        while st and nums[st[-1]] < x:
            out[st.pop()] = x
        if i < n:
            st.append(i)
    return out
''', tests=["([1, 2, 1],)", "([],)", "([5],)", "([3, 3, 3],)", "([1, 2, 3, 4, 3],)", "([5, 4, 3, 2, 1],)", "([2, 1, 2, 4, 3],)"],
mutants=[("for i in range(2 * n):", "for i in range(n):"), ("while st and nums[st[-1]] < x:", "while st and nums[st[-1]] <= x:")]))

P.append(dict(id="medium_075", entry="dominant_window_char", prompt='''from typing import List


def dominant_window_char(s: str, k: int) -> List[str]:
    """For every window of k consecutive characters (k >= 1), report the character that occurs most often in the window;
    ties go to the character that appears first in the window. Returns len(s) - k + 1 characters ([] if k > len(s)).
    >>> dominant_window_char("aabbc", 3)
    ['a', 'b', 'b']
    """
''', solution='''    out = []
    for i in range(len(s) - k + 1):
        w = s[i:i + k]
        best = max(range(len(w)), key=lambda j: (w.count(w[j]), -j))
        out.append(w[best])
    return out
''', tests=["('aabbc', 3)", "('', 1)", "('abc', 5)", "('abc', 1)", "('abab', 2)", "('zzyyyx', 4)", "('mississippi', 4)"],
mutants=[("key=lambda j: (w.count(w[j]), -j)", "key=lambda j: (w.count(w[j]), j)"), ("for i in range(len(s) - k + 1):", "for i in range(len(s) - k):")]))
