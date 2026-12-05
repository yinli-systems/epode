# EpodeCode easy 051-075 (2026-12-04). Original problems; format: see build_codegen.py.
P = []

P.append(dict(id="easy_051", entry="count_digit", prompt='''def count_digit(n: int, d: int) -> int:
    """Count how many times the digit d (0-9) appears in the decimal representation of n (sign ignored).
    >>> count_digit(1012, 1)
    2
    >>> count_digit(-505, 5)
    2
    """
''', solution='''    return str(abs(n)).count(str(d))
''', tests=["(1012, 1)", "(-505, 5)", "(0, 0)", "(0, 1)", "(777777, 7)", "(123456789, 0)", "(1000, 0)"],
mutants=[("str(abs(n))", "str(n).lstrip('0')"), ("str(abs(n)).count(str(d))", "str(abs(n)).count(str(d)) - (1 if d == 0 else 0)")]))

P.append(dict(id="easy_052", entry="abbreviate", prompt='''def abbreviate(word: str) -> str:
    """Abbreviate a long word as its first letter, the number of letters in between, and its last letter
    (e.g. "localization" -> "l10n"). Words of length 4 or less are returned unchanged.
    >>> abbreviate("localization")
    'l10n'
    >>> abbreviate("word")
    'word'
    """
''', solution='''    if len(word) <= 4:
        return word
    return word[0] + str(len(word) - 2) + word[-1]
''', tests=["('localization',)", "('word',)", "('',)", "('hello',)", "('a',)", "('accessibility',)", "('abcd',)"],
mutants=[("len(word) <= 4", "len(word) < 4"), ("len(word) - 2", "len(word) - 1")]))

P.append(dict(id="easy_053", entry="sum_in_range", prompt='''from typing import List


def sum_in_range(nums: List[int], low: int, high: int) -> int:
    """Return the sum of the elements x of nums with low <= x <= high.
    >>> sum_in_range([1, 5, 10, 15], 5, 10)
    15
    """
''', solution='''    return sum(x for x in nums if low <= x <= high)
''', tests=["([1, 5, 10, 15], 5, 10)", "([], 0, 10)", "([1, 2, 3], 4, 9)", "([-5, 0, 5], -5, 5)", "([7, 7, 7], 7, 7)", "([3, 8], 9, 1)"],
mutants=[("low <= x <= high", "low < x <= high"), ("low <= x <= high", "low <= x < high")]))

P.append(dict(id="easy_054", entry="count_one_groups", prompt='''from typing import List


def count_one_groups(bits: List[int]) -> int:
    """bits contains only 0 and 1. Count the maximal groups of consecutive 1s.
    >>> count_one_groups([1, 1, 0, 1, 0, 0, 1, 1, 1])
    3
    """
''', solution='''    groups = 0
    prev = 0
    for b in bits:
        if b == 1 and prev == 0:
            groups += 1
        prev = b
    return groups
''', tests=["([1, 1, 0, 1, 0, 0, 1, 1, 1],)", "([],)", "([0, 0],)", "([1],)", "([1, 1, 1, 1],)", "([0, 1, 0, 1, 0],)", "([1, 0, 1, 0, 1],)"],
mutants=[("    prev = 0\n", "    prev = 1\n"), ("b == 1 and prev == 0", "b == 1")]))

P.append(dict(id="easy_057", entry="quad_hex_label", prompt='''def quad_hex_label(n: int) -> str:
    """Return "QuadHex" if n is divisible by both 4 and 6, "Quad" if only by 4, "Hex" if only by 6,
    and otherwise the number itself as a string.
    >>> quad_hex_label(12)
    'QuadHex'
    >>> quad_hex_label(8)
    'Quad'
    >>> quad_hex_label(7)
    '7'
    """
''', solution='''    if n % 4 == 0 and n % 6 == 0:
        return "QuadHex"
    if n % 4 == 0:
        return "Quad"
    if n % 6 == 0:
        return "Hex"
    return str(n)
''', tests=["(12,)", "(8,)", "(7,)", "(18,)", "(0,)", "(24,)", "(-6,)", "(1,)", "(30,)"],
mutants=[("n % 4 == 0 and n % 6 == 0", "n % 24 == 0"), ("    if n % 6 == 0:\n        return \"Hex\"\n", "")]))

P.append(dict(id="easy_058", entry="percent_change", prompt='''def percent_change(old: int, new: int) -> int:
    """Return the percentage change from old to new, rounded DOWN to an integer (floor).
    old is never zero.
    >>> percent_change(50, 75)
    50
    >>> percent_change(3, 2)
    -34
    """
''', solution='''    return (new - old) * 100 // old
''', tests=["(50, 75)", "(3, 2)", "(10, 10)", "(7, 0)", "(1, 1000)", "(-4, -2)", "(200, 199)"],
mutants=[("(new - old) * 100 // old", "int((new - old) * 100 / old)"), ("(new - old) * 100 // old", "(new - old) * 100 // new if new else -100")]))

P.append(dict(id="easy_059", entry="same_first_last", prompt='''from typing import List


def same_first_last(words: List[str]) -> int:
    """Count the words with at least 2 characters whose first and last characters are equal (case-sensitive).
    >>> same_first_last(["level", "a", "abca", "Bob", "xx"])
    3
    """
''', solution='''    return sum(1 for w in words if len(w) >= 2 and w[0] == w[-1])
''', tests=["(['level', 'a', 'abca', 'Bob', 'xx'],)", "([],)", "(['', 'a', 'b'],)", "(['aa', 'ab', 'ba', 'bb'],)", "(['Anna', 'anna'],)"],
mutants=[("len(w) >= 2", "len(w) >= 1"), ("w[0] == w[-1]", "w[0].lower() == w[-1].lower()")]))

P.append(dict(id="easy_061", entry="longest_run_of_ones", prompt='''from typing import List


def longest_run_of_ones(bits: List[int]) -> int:
    """bits contains only 0 and 1. Return the length of the longest block of consecutive 1s.
    >>> longest_run_of_ones([1, 1, 0, 1, 1, 1, 0])
    3
    """
''', solution='''    best = cur = 0
    for b in bits:
        cur = cur + 1 if b == 1 else 0
        best = max(best, cur)
    return best
''', tests=["([1, 1, 0, 1, 1, 1, 0],)", "([],)", "([0, 0],)", "([1],)", "([1, 1, 1, 1],)", "([1, 0, 1, 1],)", "([0, 1, 1, 0, 1, 1, 1, 1],)"],
mutants=[("cur + 1 if b == 1 else 0", "cur + 1 if b == 1 else cur"), ("        best = max(best, cur)\n", "")]))

P.append(dict(id="easy_063", entry="drop_every_kth", prompt='''from typing import List


def drop_every_kth(items: List[int], k: int) -> List[int]:
    """Return items without the elements at positions k, 2k, 3k, ... (1-based). k >= 1.
    >>> drop_every_kth([1, 2, 3, 4, 5, 6, 7], 3)
    [1, 2, 4, 5, 7]
    """
''', solution='''    return [x for i, x in enumerate(items, start=1) if i % k != 0]
''', tests=["([1, 2, 3, 4, 5, 6, 7], 3)", "([], 2)", "([1, 2, 3], 1)", "([1, 2, 3], 5)", "([9, 8, 7, 6], 2)"],
mutants=[("enumerate(items, start=1)", "enumerate(items)"), ("i % k != 0", "i % k == 0")]))

P.append(dict(id="easy_064", entry="has_triple_run", prompt='''def has_triple_run(s: str) -> bool:
    """Return True if some character appears three (or more) times in a row in s.
    >>> has_triple_run("abbbc")
    True
    >>> has_triple_run("aabbaa")
    False
    """
''', solution='''    return any(s[i] == s[i + 1] == s[i + 2] for i in range(len(s) - 2))
''', tests=["('abbbc',)", "('aabbaa',)", "('',)", "('aaa',)", "('aa',)", "('xyzzz',)", "('ab ab ab',)", "('   ',)", "('aba',)", "('xyxyx',)"],
mutants=[("range(len(s) - 2)", "range(len(s) - 3)"), ("s[i] == s[i + 1] == s[i + 2]", "s[i] == s[i + 2]")]))

P.append(dict(id="easy_065", entry="next_multiple", prompt='''def next_multiple(n: int, m: int) -> int:
    """Return the smallest multiple of m that is greater than or equal to n. m is positive; n may be negative.
    >>> next_multiple(17, 5)
    20
    >>> next_multiple(-7, 3)
    -6
    """
''', solution='''    return -((-n) // m) * m
''', tests=["(17, 5)", "(-7, 3)", "(20, 5)", "(0, 4)", "(1, 1)", "(-1, 10)", "(101, 100)"],
mutants=[("-((-n) // m) * m", "(n // m + 1) * m"), ("-((-n) // m) * m", "(n // m) * m")]))

P.append(dict(id="easy_066", entry="leap_years_between", prompt='''def leap_years_between(a: int, b: int) -> int:
    """Count the leap years y with a <= y <= b in the Gregorian calendar (divisible by 4, except centuries that are
    not divisible by 400). If a > b, return 0.
    >>> leap_years_between(1896, 1904)
    2
    >>> leap_years_between(2000, 2000)
    1
    """
''', solution='''    def leap(y):
        return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
    return sum(1 for y in range(a, b + 1) if leap(y))
''', tests=["(1896, 1904)", "(2000, 2000)", "(1900, 1900)", "(2001, 2003)", "(1600, 2000)", "(2024, 2020)", "(1, 100)"],
mutants=[("(y % 100 != 0 or y % 400 == 0)", "y % 100 != 0"), ("range(a, b + 1)", "range(a, b)")]))

P.append(dict(id="easy_071", entry="dedupe_keep_last", prompt='''from typing import List


def dedupe_keep_last(items: List[int]) -> List[int]:
    """Remove duplicates, keeping only the LAST occurrence of each value; the result is ordered by those last
    occurrences.
    >>> dedupe_keep_last([1, 2, 1, 3, 2])
    [1, 3, 2]
    """
''', solution='''    seen = set()
    out = []
    for x in reversed(items):
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out[::-1]
''', tests=["([1, 2, 1, 3, 2],)", "([],)", "([5, 5, 5],)", "([1, 2, 3],)", "([3, 1, 3, 1, 2],)"],
mutants=[("for x in reversed(items):", "for x in items:"), ("return out[::-1]", "return out")]))

P.append(dict(id="easy_072", entry="sum_until_negative", prompt='''from typing import List


def sum_until_negative(nums: List[int]) -> int:
    """Sum the elements of nums from the start, stopping before the first negative number.
    >>> sum_until_negative([3, 4, -1, 10])
    7
    """
''', solution='''    total = 0
    for x in nums:
        if x < 0:
            break
        total += x
    return total
''', tests=["([3, 4, -1, 10],)", "([],)", "([-5, 1],)", "([1, 2, 3],)", "([0, 0, -1, 5],)", "([2, -1, -1, 4],)", "([0, 5, -1],)", "([1, 0, 2],)"],
mutants=[("if x < 0:\n            break", "if x < 0:\n            continue"), ("x < 0", "x <= 0")]))

P.append(dict(id="easy_073", entry="vowel_start_words", prompt='''def vowel_start_words(sentence: str) -> int:
    """Count the whitespace-separated words of sentence whose first character is a vowel (a, e, i, o, u, any case).
    >>> vowel_start_words("An apple is under every orange tree")
    6
    """
''', solution='''    return sum(1 for w in sentence.split() if w[0].lower() in "aeiou")
''', tests=["('An apple is under every orange tree',)", "('',)", "('the rhythm',)", "('E I O',)", "('  umbrella  yes  ',)"],
mutants=[("w[0].lower()", "w[0]"), ("w[0].lower() in \"aeiou\"", "w[-1].lower() in \"aeiou\"")]))

P.append(dict(id="easy_075", entry="seconds_to_clock", prompt='''def seconds_to_clock(seconds: int) -> str:
    """Format a non-negative number of seconds as "H:MM:SS" (hours not zero-padded and possibly larger than 24).
    >>> seconds_to_clock(3725)
    '1:02:05'
    >>> seconds_to_clock(59)
    '0:00:59'
    """
''', solution='''    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}"
''', tests=["(3725,)", "(59,)", "(0,)", "(3600,)", "(86399,)", "(90061,)", "(600,)"],
mutants=[("f\"{h}:{m:02d}:{s:02d}\"", "f\"{h}:{m}:{s}\""), ("divmod(rest, 60)", "divmod(seconds, 60)")]))
