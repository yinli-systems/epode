# EpodeCode medium 001-025 (2026-12-04). Original problems; format: see build_codegen.py.
P = []

P.append(dict(id="medium_001", entry="merge_intervals", prompt='''from typing import List


def merge_intervals(intervals: List[List[int]]) -> List[List[int]]:
    """Merge overlapping or touching closed intervals [start, end] (start <= end) and return them sorted by start.
    Intervals that share an endpoint, like [1, 3] and [3, 5], are merged.
    >>> merge_intervals([[8, 10], [1, 3], [2, 6], [15, 18], [18, 20]])
    [[1, 6], [8, 10], [15, 20]]
    """
''', solution='''    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
''', tests=["([[8, 10], [1, 3], [2, 6], [15, 18], [18, 20]],)", "([],)", "([[1, 1]],)", "([[1, 4], [2, 3]],)", "([[5, 6], [1, 2], [3, 4]],)",
            "([[1, 10], [2, 3], [4, 5], [11, 12]],)", "([[0, 0], [0, 0], [-5, -1]],)"],
mutants=[("s <= out[-1][1]", "s < out[-1][1]"), ("out[-1][1] = max(out[-1][1], e)", "out[-1][1] = e")]))

P.append(dict(id="medium_002", entry="group_anagrams", prompt='''from typing import List


def group_anagrams(words: List[str]) -> List[List[str]]:
    """Group words that are anagrams of each other (same letters, same counts, case-sensitive).
    Each group is sorted alphabetically, and the groups are sorted by their first word. Duplicates are kept.
    >>> group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"])
    [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]
    """
''', solution='''    groups = {}
    for w in words:
        groups.setdefault("".join(sorted(w)), []).append(w)
    return sorted(sorted(g) for g in groups.values())
''', tests=["(['eat', 'tea', 'tan', 'ate', 'nat', 'bat'],)", "([],)", "([''],)", "(['a', 'a', 'b'],)", "(['ab', 'Ba', 'ba'],)",
            "(['listen', 'silent', 'enlist', 'google', 'gogole'],)", "(['aab', 'abb', 'ab', 'ba'],)"],
mutants=[("\"\".join(sorted(w))", "\"\".join(sorted(set(w)))"), ("\"\".join(sorted(w))", "\"\".join(sorted(w.lower()))")]))

P.append(dict(id="medium_003", entry="rle_encode", prompt='''def rle_encode(s: str) -> str:
    """Run-length encode s: each maximal run of one character becomes the run length followed by the character.
    >>> rle_encode("aaabccdddd")
    '3a1b2c4d'
    >>> rle_encode("")
    ''
    """
''', solution='''    out = []
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append(f"{j - i}{s[i]}")
        i = j
    return "".join(out)
''', tests=["('aaabccdddd',)", "('',)", "('a',)", "('abc',)", "('zzzzzzzzzzzz',)", "('aabbaa',)", "('  !!',)"],
mutants=[("f\"{j - i}{s[i]}\"", "f\"{s[i]}{j - i}\""), ("f\"{j - i}{s[i]}\"", "f\"{min(j - i, 9)}{s[i]}\"")]))

P.append(dict(id="medium_004", entry="rle_decode", prompt='''def rle_decode(code: str) -> str:
    """Decode a run-length code made of (count, character) pairs, where count is a positive decimal number that may
    have several digits and the character is any non-digit character.
    >>> rle_decode("3a1b12c")
    'aaabcccccccccccc'
    >>> rle_decode("")
    ''
    """
''', solution='''    out = []
    num = ""
    for c in code:
        if c.isdigit():
            num += c
        else:
            out.append(c * int(num))
            num = ""
    return "".join(out)
''', tests=["('3a1b12c',)", "('',)", "('1x',)", "('10z',)", "('2 3!1a',)", "('100q1w',)"],
mutants=[("num += c", "num = c"), ("out.append(c * int(num))", "out.append(c * int(num[-1]))")]))

P.append(dict(id="medium_005", entry="top_k_words", prompt='''from typing import List


def top_k_words(words: List[str], k: int) -> List[str]:
    """Return the k most frequent words, most frequent first; words with the same frequency are ordered alphabetically.
    If there are fewer than k distinct words, return all of them.
    >>> top_k_words(["b", "a", "c", "a", "b", "d"], 3)
    ['a', 'b', 'c']
    """
''', solution='''    counts = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    return sorted(counts, key=lambda w: (-counts[w], w))[:k]
''', tests=["(['b', 'a', 'c', 'a', 'b', 'd'], 3)", "([], 2)", "(['x'], 5)", "(['z', 'y', 'z', 'y', 'z'], 1)", "(['apple', 'bob', 'apple', 'cat', 'bob', 'apple'], 2)",
            "(['d', 'c', 'b', 'a'], 4)"],
mutants=[("(-counts[w], w)", "(counts[w], w)"), ("(-counts[w], w)", "-counts[w]")]))

P.append(dict(id="medium_007", entry="spiral_order", prompt='''from typing import List


def spiral_order(matrix: List[List[int]]) -> List[int]:
    """Return the elements of a rectangular matrix in clockwise spiral order, starting at the top-left corner.
    >>> spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    [1, 2, 3, 6, 9, 8, 7, 4, 5]
    """
''', solution='''    out = []
    if not matrix:
        return out
    top, bottom, left, right = 0, len(matrix) - 1, 0, len(matrix[0]) - 1
    while top <= bottom and left <= right:
        for j in range(left, right + 1):
            out.append(matrix[top][j])
        for i in range(top + 1, bottom + 1):
            out.append(matrix[i][right])
        if top < bottom:
            for j in range(right - 1, left - 1, -1):
                out.append(matrix[bottom][j])
        if left < right:
            for i in range(bottom - 1, top, -1):
                out.append(matrix[i][left])
        top, bottom, left, right = top + 1, bottom - 1, left + 1, right - 1
    return out
''', tests=["([[1, 2, 3], [4, 5, 6], [7, 8, 9]],)", "([],)", "([[1]],)", "([[1, 2, 3, 4]],)", "([[1], [2], [3]],)",
            "([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],)", "([[1, 2], [3, 4], [5, 6]],)"],
mutants=[("        if top < bottom:\n", "        if True:\n"), ("        if left < right:\n", "        if True:\n")]))

P.append(dict(id="medium_010", entry="wrap_text", prompt='''from typing import List


def wrap_text(text: str, width: int) -> List[str]:
    """Greedy word wrap: split text into whitespace-separated words and fill lines left to right, separating words by
    one space, so that no line is longer than width. A word longer than width goes on a line of its own.
    >>> wrap_text("the quick brown fox jumps over the lazy dog", 10)
    ['the quick', 'brown fox', 'jumps over', 'the lazy', 'dog']
    """
''', solution='''    lines = []
    cur = ""
    for w in text.split():
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines
''', tests=["('the quick brown fox jumps over the lazy dog', 10)", "('', 5)", "('hello', 2)", "('a b c d e', 3)", "('aa bb cc', 5)",
            "('supercalifragilistic is a word', 6)", "('one two', 7)", "('ab cd', 4)", "('a bb ccc', 4)"],
mutants=[("len(cur) + 1 + len(w) <= width", "len(cur) + len(w) <= width"), ("    if cur:\n        lines.append(cur)\n", "")]))

P.append(dict(id="medium_011", entry="parse_settings", prompt='''from typing import Dict, Union


def parse_settings(s: str) -> Dict[str, Union[int, str]]:
    """Parse "key=value" pairs separated by semicolons. Spaces around keys and values are ignored. Values made only
    of digits (optionally with a leading '-') become int, other values stay strings. Pieces without '=' or with an
    empty key are skipped. A later key overrides an earlier one.
    >>> parse_settings("a=1; b = two ;bad; c=-3; =x; a=4")
    {'a': 4, 'b': 'two', 'c': -3}
    """
''', solution='''    out = {}
    for piece in s.split(";"):
        if "=" not in piece:
            continue
        key, value = piece.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key:
            continue
        if value.lstrip("-").isdigit() and value.count("-") <= 1 and (not value.startswith("-") or len(value) > 1):
            out[key] = int(value)
        else:
            out[key] = value
    return out
''', tests=["('a=1; b = two ;bad; c=-3; =x; a=4',)", "('',)", "('x=',)", "('k=v=w',)", "('n= 007 ; m=-',)", "('neg=-12;pos=12;mix=1a',)"],
mutants=[("piece.split(\"=\", 1)", "piece.split(\"=\")[:2]"), ("value.lstrip(\"-\").isdigit()", "value.isdigit()")]))

P.append(dict(id="medium_012", entry="rotate_clockwise", prompt='''from typing import List


def rotate_clockwise(m: List[List[int]]) -> List[List[int]]:
    """Return a new matrix: the rectangular matrix m rotated 90 degrees clockwise.
    >>> rotate_clockwise([[1, 2, 3], [4, 5, 6]])
    [[4, 1], [5, 2], [6, 3]]
    """
''', solution='''    if not m:
        return []
    rows, cols = len(m), len(m[0])
    return [[m[rows - 1 - i][j] for i in range(rows)] for j in range(cols)]
''', tests=["([[1, 2, 3], [4, 5, 6]],)", "([],)", "([[1]],)", "([[1, 2], [3, 4]],)", "([[1], [2], [3]],)"],
mutants=[("m[rows - 1 - i][j]", "m[i][j]"), ("m[rows - 1 - i][j]", "m[rows - 1 - i][cols - 1 - j]")]))

P.append(dict(id="medium_013", entry="missing_ranges", prompt='''from typing import List


def missing_ranges(nums: List[int], lo: int, hi: int) -> List[str]:
    """nums is sorted, without duplicates, and every element lies in [lo, hi]. Return the gaps of [lo, hi] not covered
    by nums, as strings "a" for a single number or "a->b" for a range.
    >>> missing_ranges([0, 1, 3, 50, 75], 0, 99)
    ['2', '4->49', '51->74', '76->99']
    """
''', solution='''    out = []
    prev = lo - 1
    for x in nums + [hi + 1]:
        if x - prev >= 2:
            a, b = prev + 1, x - 1
            out.append(str(a) if a == b else f"{a}->{b}")
        prev = x
    return out
''', tests=["([0, 1, 3, 50, 75], 0, 99)", "([], 1, 1)", "([], 1, 5)", "([1, 2, 3], 1, 3)", "([5], 1, 9)", "([-3, 3], -5, 5)"],
mutants=[("x - prev >= 2", "x - prev > 2"), ("for x in nums + [hi + 1]:", "for x in nums + [hi]:")]))

P.append(dict(id="medium_014", entry="longest_increasing_run", prompt='''from typing import List


def longest_increasing_run(nums: List[int]) -> int:
    """Return the length of the longest contiguous strictly increasing run in nums (0 for an empty list).
    >>> longest_increasing_run([1, 3, 5, 4, 7, 8, 9, 2])
    4
    """
''', solution='''    if not nums:
        return 0
    best = cur = 1
    for a, b in zip(nums, nums[1:]):
        cur = cur + 1 if b > a else 1
        best = max(best, cur)
    return best
''', tests=["([1, 3, 5, 4, 7, 8, 9, 2],)", "([],)", "([5],)", "([3, 3, 3],)", "([1, 2, 3, 4],)", "([4, 3, 2, 1],)", "([1, 2, 2, 3, 4],)"],
mutants=[("b > a", "b >= a"), ("cur + 1 if b > a else 1", "cur + 1 if b > a else cur")]))

P.append(dict(id="medium_016", entry="pair_for_target", prompt='''from typing import List


def pair_for_target(nums: List[int], target: int) -> List[int]:
    """Return [i, j] with i < j and nums[i] + nums[j] == target, choosing the pair with the smallest j and, for that j,
    the smallest i. Return [] if there is no such pair.
    >>> pair_for_target([3, 2, 4, 3], 6)
    [1, 2]
    """
''', solution='''    first = {}
    for j, x in enumerate(nums):
        if target - x in first:
            return [first[target - x], j]
        first.setdefault(x, j)
    return []
''', tests=["([3, 2, 4, 3], 6)", "([], 1)", "([1, 2], 4)", "([5, 5], 10)", "([1, 1, 1], 2)", "([0, -1, 1], 0)", "([2, 7, 11, 15], 26)", "([3, 3, 1, 5], 8)", "([4, 4, 2, 4], 8)"],
mutants=[("first.setdefault(x, j)", "first[x] = j"), ("        if target - x in first:\n            return [first[target - x], j]\n        first.setdefault(x, j)",
                                                        "        first.setdefault(x, j)\n        if target - x in first:\n            return [first[target - x], j]")]))

P.append(dict(id="medium_017", entry="simplify_path", prompt='''def simplify_path(path: str) -> str:
    """Simplify an absolute Unix path: collapse repeated slashes, remove "." components, let ".." remove the previous
    component (".." at the root stays at the root) and drop a trailing slash. The root is "/".
    >>> simplify_path("/a/./b/../../c/")
    '/c'
    >>> simplify_path("/../x//y/")
    '/x/y'
    """
''', solution='''    stack = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if stack:
                stack.pop()
        else:
            stack.append(part)
    return "/" + "/".join(stack)
''', tests=["('/a/./b/../../c/',)", "('/../x//y/',)", "('/',)", "('///',)", "('/a/b/c',)", "('/a/../..',)", "('/...',)", "('/a/./././b',)"],
mutants=[("if part in (\"\", \".\"):", "if part == \"\":"), ("            if stack:\n                stack.pop()", "            stack.append(part)")]))

P.append(dict(id="medium_018", entry="count_islands", prompt='''from typing import List


def count_islands(grid: List[str]) -> int:
    """grid is a list of equal-length strings of '1' (land) and '0' (water). Count the islands: groups of land cells
    connected horizontally or vertically (not diagonally).
    >>> count_islands(["11000", "11000", "00100", "00011"])
    3
    """
''', solution='''    if not grid:
        return 0
    rows, cols = len(grid), len(grid[0])
    seen = set()
    count = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == "1" and (r, c) not in seen:
                count += 1
                stack = [(r, c)]
                seen.add((r, c))
                while stack:
                    y, x = stack.pop()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < rows and 0 <= nx < cols and grid[ny][nx] == "1" and (ny, nx) not in seen:
                            seen.add((ny, nx))
                            stack.append((ny, nx))
    return count
''', tests=["(['11000', '11000', '00100', '00011'],)", "([],)", "(['0'],)", "(['1'],)", "(['101', '010', '101'],)", "(['111', '101', '111'],)",
            "(['1100', '0110', '0011'],)", "(['01', '11'],)", "(['001', '011', '110'],)"],
mutants=[("((1, 0), (-1, 0), (0, 1), (0, -1))", "((1, 0), (0, 1))"), ("((1, 0), (-1, 0), (0, 1), (0, -1))", "((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))")]))

P.append(dict(id="medium_019", entry="pascal_row", prompt='''from typing import List


def pascal_row(n: int) -> List[int]:
    """Return row n (0-based) of Pascal's triangle.
    >>> pascal_row(4)
    [1, 4, 6, 4, 1]
    >>> pascal_row(0)
    [1]
    """
''', solution='''    row = [1]
    for _ in range(n):
        row = [1] + [a + b for a, b in zip(row, row[1:])] + [1]
    return row
''', tests=["(4,)", "(0,)", "(1,)", "(2,)", "(10,)", "(30,)"],
mutants=[("for _ in range(n):", "for _ in range(n - 1):"), ("[1] + [a + b for a, b in zip(row, row[1:])] + [1]", "[1] + [a + b for a, b in zip(row, row[1:])]")]))

P.append(dict(id="medium_021", entry="compress_ranges", prompt='''from typing import List


def compress_ranges(nums: List[int]) -> str:
    """nums is sorted ascending without duplicates. Describe it with comma-separated items: a run of 3 or more consecutive
    integers becomes "a-b", shorter runs are listed one by one.
    >>> compress_ranges([1, 2, 3, 5, 6, 8, 9, 10, 11])
    '1-3,5,6,8-11'
    """
''', solution='''    out = []
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            out.append(f"{nums[i]}-{nums[j]}")
        else:
            out.extend(str(nums[k]) for k in range(i, j + 1))
        i = j + 1
    return ",".join(out)
''', tests=["([1, 2, 3, 5, 6, 8, 9, 10, 11],)", "([],)", "([7],)", "([1, 2],)", "([1, 2, 3],)", "([-3, -2, -1, 1],)", "([0, 2, 4, 5, 6, 7],)"],
mutants=[("if j - i >= 2:", "if j - i >= 1:"), ("nums[j + 1] == nums[j] + 1", "nums[j + 1] <= nums[j] + 2")]))

P.append(dict(id="medium_022", entry="balance_index", prompt='''from typing import List


def balance_index(nums: List[int]) -> int:
    """Return the smallest index i such that the sum of the elements left of i equals the sum of the elements right of i
    (the element at i belongs to neither side). Return -1 if there is none.
    >>> balance_index([1, 7, 3, 6, 5, 6])
    3
    >>> balance_index([1, 2, 3])
    -1
    """
''', solution='''    total = sum(nums)
    left = 0
    for i, x in enumerate(nums):
        if left == total - left - x:
            return i
        left += x
    return -1
''', tests=["([1, 7, 3, 6, 5, 6],)", "([1, 2, 3],)", "([],)", "([0],)", "([2, 1, -1],)", "([-1, -1, 0, 1, 1, 0],)", "([5, 0, 5],)",
            "args = ([1] * 30001,)"],
mutants=[("left == total - left - x", "left == total - left"), ("        left += x\n", "        left += abs(x)\n")]))

P.append(dict(id="medium_023", entry="best_window_sum", prompt='''from typing import List


def best_window_sum(nums: List[int], k: int) -> int:
    """Return the largest sum of k consecutive elements of nums (1 <= k <= len(nums)).
    >>> best_window_sum([2, 1, 5, 1, 3, 2], 3)
    9
    """
''', solution='''    window = sum(nums[:k])
    best = window
    for i in range(k, len(nums)):
        window += nums[i] - nums[i - k]
        best = max(best, window)
    return best
''', tests=["([2, 1, 5, 1, 3, 2], 3)", "([5], 1)", "([-1, -2, -3], 2)", "([1, 2, 3], 3)", "([4, -10, 4, 4], 2)",
            "args = ([(i * 7919) % 1000 - 500 for i in range(50000)], 1000)"],
mutants=[("window += nums[i] - nums[i - k]", "window += nums[i] - nums[i - k + 1]"), ("    best = window\n", "    best = 0\n")]))

P.append(dict(id="medium_024", entry="sort_by_frequency", prompt='''def sort_by_frequency(s: str) -> str:
    """Return the characters of s sorted by how often they occur (most frequent first); characters with the same count
    are ordered by their code point, and equal characters are grouped together.
    >>> sort_by_frequency("tree")
    'eert'
    """
''', solution='''    counts = {}
    for c in s:
        counts[c] = counts.get(c, 0) + 1
    return "".join(c * counts[c] for c in sorted(counts, key=lambda c: (-counts[c], c)))
''', tests=["('tree',)", "('',)", "('a',)", "('Aabb',)", "('cccaaa',)", "('mississippi',)", "('  !!a',)"],
mutants=[("(-counts[c], c)", "(counts[c], c)"), ("(-counts[c], c)", "(-counts[c], -ord(c))")]))

P.append(dict(id="medium_025", entry="digits_to_words", prompt='''def digits_to_words(n: int) -> str:
    """Spell a non-negative integer below one million in English words, lower case, without "and" and without hyphens,
    e.g. 342 -> "three hundred forty two", 1005 -> "one thousand five", 0 -> "zero".
    >>> digits_to_words(342)
    'three hundred forty two'
    >>> digits_to_words(120015)
    'one hundred twenty thousand fifteen'
    """
''', solution='''    ones = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
            "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    def below_1000(x):
        words = []
        if x >= 100:
            words += [ones[x // 100], "hundred"]
            x %= 100
        if x >= 20:
            words.append(tens[x // 10])
            x %= 10
        if x:
            words.append(ones[x])
        return words
    if n == 0:
        return "zero"
    words = []
    if n >= 1000:
        words += below_1000(n // 1000) + ["thousand"]
        n %= 1000
    words += below_1000(n)
    return " ".join(words)
''', tests=["(342,)", "(120015,)", "(0,)", "(7,)", "(19,)", "(20,)", "(1005,)", "(999999,)", "(100000,)", "(1010,)"],
mutants=[("        if x >= 20:\n", "        if x > 20:\n"), ("            x %= 100\n", "")]))
