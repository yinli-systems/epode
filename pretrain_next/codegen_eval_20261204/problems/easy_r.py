# EpodeCode easy replacements (2026-12-05): these ids replace problems retired after the HumanEval/MBPP decon review
# (record: problems_retired/retired_20261205.txt). Original specifications; format: see build_codegen.py.
P = []

P.append(dict(id="easy_001", entry="weekday_after", prompt='''def weekday_after(day: str, n: int) -> str:
    """day is one of "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun". Return the weekday n days later (n may be negative or
    large).
    >>> weekday_after("Fri", 3)
    'Mon'
    >>> weekday_after("Mon", -1)
    'Sun'
    """
''', solution='''    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return days[(days.index(day) + n) % 7]
''', tests=["('Fri', 3)", "('Mon', -1)", "('Sun', 0)", "('Wed', 700)", "('Tue', -15)", "('Sat', 1)", "('Thu', 365)"],
mutants=[("return days[(days.index(day) + n) % 7]", "return days[(days.index(day) - n) % 7]"), ("return days[(days.index(day) + n) % 7]", "return days[(days.index(day) + n) % 8 % 7]")]))

P.append(dict(id="easy_002", entry="mask_email", prompt='''def mask_email(email: str) -> str:
    """Mask an address local@domain (split at the last '@'): keep the first character of the local part, then "***", then
    its last character if the local part has more than two characters; lower-case the domain.
    >>> mask_email("John.Doe@Example.COM")
    'J***e@example.com'
    >>> mask_email("ab@x.io")
    'a***@x.io'
    """
''', solution='''    local, domain = email.rsplit("@", 1)
    return local[0] + "***" + (local[-1] if len(local) > 2 else "") + "@" + domain.lower()
''', tests=["('John.Doe@Example.COM',)", "('ab@x.io',)", "('a@b.c',)", "('abc@D.E',)", "('first.last+tag@Mail.Example.org',)", "('x@y@z.com',)"],
mutants=[("(local[-1] if len(local) > 2 else \"\")", "(local[-1] if len(local) >= 2 else \"\")"), ("domain.lower()", "domain")]))

P.append(dict(id="easy_004", entry="format_license_key", prompt='''def format_license_key(s: str, k: int) -> str:
    """Remove the dashes from s, upper-case it, and regroup the characters into groups of k joined by "-", where only the
    first group may be shorter (but not empty). Return "" if nothing is left.
    >>> format_license_key("5F3Z-2e-9-w", 4)
    '5F3Z-2E9W'
    >>> format_license_key("2-5g-3-J", 2)
    '2-5G-3J'
    """
''', solution='''    t = s.replace("-", "").upper()
    first = len(t) % k or k
    parts = [t[:first]] + [t[i:i + k] for i in range(first, len(t), k)]
    return "-".join(p for p in parts if p)
''', tests=["('5F3Z-2e-9-w', 4)", "('2-5g-3-J', 2)", "('---', 3)", "('a', 1)", "('abcdef', 3)", "('abcdefg', 3)", "('r-2-d-2', 10)"],
mutants=[("first = len(t) % k or k", "first = min(k, len(t))"), ("t = s.replace(\"-\", \"\").upper()", "t = s.replace(\"-\", \"\")")]))

P.append(dict(id="easy_005", entry="apply_backspaces", prompt='''def apply_backspaces(s: str) -> str:
    """Type s character by character, where '#' is a backspace that deletes the last remaining character (if any).
    Return the final text.
    >>> apply_backspaces("ab#c")
    'ac'
    >>> apply_backspaces("a##b#")
    ''
    """
''', solution='''    out = []
    for ch in s:
        if ch == "#":
            if out:
                out.pop()
        else:
            out.append(ch)
    return "".join(out)
''', tests=["('ab#c',)", "('a##b#',)", "('',)", "('###',)", "('abc##d#e',)", "('x#y#z',)", "('#a#b',)"],
mutants=[("if ch == \"#\":", "if ch == \"#\" and out:"), ("out.pop()", "out.pop(0)")]))

P.append(dict(id="easy_006", entry="is_mountain", prompt='''from typing import List


def is_mountain(nums: List[int]) -> bool:
    """True if nums strictly rises to a single peak and then strictly falls, with at least one element on each side of
    the peak.
    >>> is_mountain([0, 3, 2, 1])
    True
    >>> is_mountain([3, 5, 5])
    False
    """
''', solution='''    n = len(nums); i = 0
    while i + 1 < n and nums[i] < nums[i + 1]:
        i += 1
    if i == 0 or i == n - 1:
        return False
    while i + 1 < n and nums[i] > nums[i + 1]:
        i += 1
    return i == n - 1
''', tests=["([0, 3, 2, 1],)", "([3, 5, 5],)", "([],)", "([1],)", "([1, 2],)", "([1, 2, 3],)", "([3, 2, 1],)", "([1, 3, 2],)", "([0, 1, 2, 3, 2, 1, 0],)", "([1, 2, 2, 1],)", "([1, 2, 1, 2],)"],
mutants=[("if i == 0 or i == n - 1:", "if i == n - 1:"), ("while i + 1 < n and nums[i] > nums[i + 1]:", "while i + 1 < n and nums[i] >= nums[i + 1]:")]))

P.append(dict(id="easy_008", entry="lucky_number", prompt='''from typing import List


def lucky_number(nums: List[int]) -> int:
    """A value is lucky if it occurs in nums exactly as many times as the value itself. Return the largest lucky value,
    or -1 if there is none.
    >>> lucky_number([1, 2, 2, 3, 3, 3])
    3
    >>> lucky_number([2, 2, 2, 3, 3])
    -1
    """
''', solution='''    from collections import Counter
    c = Counter(nums)
    return max((v for v, k in c.items() if v == k), default=-1)
''', tests=["([1, 2, 2, 3, 3, 3],)", "([2, 2, 2, 3, 3],)", "([2, 2, 3, 4],)", "([],)", "([1],)", "([5, 5, 5, 5, 5],)", "([4, 4, 4, 4, 1, 2, 2],)", "([7] * 6,)"],
mutants=[("return max((v for v, k in c.items() if v == k), default=-1)", "return min((v for v, k in c.items() if v == k), default=-1)"), ("if v == k", "if v <= k")]))

P.append(dict(id="easy_009", entry="defang_url", prompt='''def defang_url(url: str) -> str:
    """Make a URL safe to paste: if it starts with "http://" or "https://" (any case), write that scheme as "hxxp://" or
    "hxxps://"; then replace every '.' with "[.]". Everything else is unchanged.
    >>> defang_url("https://evil.example.com/a.b")
    'hxxps://evil[.]example[.]com/a[.]b'
    >>> defang_url("1.2.3.4")
    '1[.]2[.]3[.]4'
    """
''', solution='''    low = url.lower()
    if low.startswith("http://"):
        url = "hxxp://" + url[7:]
    elif low.startswith("https://"):
        url = "hxxps://" + url[8:]
    return url.replace(".", "[.]")
''', tests=["('https://evil.example.com/a.b',)", "('1.2.3.4',)", "('HTTP://X.Y',)", "('ftp://a.b',)", "('',)", "('httpx://a.b',)", "('http://',)", "('HtTpS://x..y',)"],
mutants=[("return url.replace(\".\", \"[.]\")", "return url.replace(\".\", \"[.]\", 1)"), ("    elif low.startswith(\"https://\"):\n        url = \"hxxps://\" + url[8:]\n", "")]))

P.append(dict(id="easy_013", entry="distance_to_char", prompt='''from typing import List


def distance_to_char(s: str, c: str) -> List[int]:
    """For every position of s, the distance (in positions) to the nearest occurrence of the character c, which occurs at
    least once in s.
    >>> distance_to_char("loveleetcode", "e")
    [3, 2, 1, 0, 1, 0, 0, 1, 2, 2, 1, 0]
    """
''', solution='''    n = len(s); res = [n] * n; prev = -n
    for i in range(n):
        if s[i] == c:
            prev = i
        res[i] = i - prev
    prev = 2 * n
    for i in range(n - 1, -1, -1):
        if s[i] == c:
            prev = i
        res[i] = min(res[i], prev - i)
    return res
''', tests=["('loveleetcode', 'e')", "('aaab', 'b')", "('baaa', 'b')", "('b', 'b')", "('abba', 'a')", "('xyzxyz', 'z')"],
mutants=[("        res[i] = min(res[i], prev - i)", "        res[i] = res[i]"), ("res = [n] * n; prev = -n", "res = [n] * n; prev = 0")]))

P.append(dict(id="easy_016", entry="count_consistent", prompt='''from typing import List


def count_consistent(words: List[str], allowed: str) -> int:
    """Count the words all of whose characters appear in allowed (the empty word counts).
    >>> count_consistent(["ad", "bd", "aaab", "baa", "badab"], "ab")
    2
    """
''', solution='''    ok = set(allowed)
    return sum(1 for w in words if set(w) <= ok)
''', tests=["(['ad', 'bd', 'aaab', 'baa', 'badab'], 'ab')", "([], 'a')", "([''], '')", "(['abc', 'cab', 'x'], 'abc')", "(['a', 'b'], '')", "(['Ab', 'ab'], 'ab')"],
mutants=[("if set(w) <= ok", "if set(w) < ok"), ("if set(w) <= ok", "if w[:1] in ok")]))

P.append(dict(id="easy_017", entry="capital_usage_ok", prompt='''def capital_usage_ok(word: str) -> bool:
    """word is non-empty and made of letters. Return True if it is all upper case, all lower case, or only its first
    letter is upper case.
    >>> capital_usage_ok("USA")
    True
    >>> capital_usage_ok("FlaG")
    False
    """
''', solution='''    return word.isupper() or word.islower() or (word[:1].isupper() and word[1:].islower())
''', tests=["('USA',)", "('FlaG',)", "('leetcode',)", "('Google',)", "('gOOGLE',)", "('a',)", "('Ab',)", "('aB',)", "('AB',)"],
mutants=[("return word.isupper() or word.islower() or", "return word.isupper() or"), ("(word[:1].isupper() and word[1:].islower())", "(word[:1].isupper())")]))

P.append(dict(id="easy_020", entry="attendance_ok", prompt='''def attendance_ok(record: str) -> bool:
    """record uses 'A' (absent), 'L' (late) and 'P' (present) for consecutive days. It is acceptable if there are fewer
    than two absences in total and never three or more late days in a row.
    >>> attendance_ok("PPALLP")
    True
    >>> attendance_ok("PPALLL")
    False
    """
''', solution='''    return record.count("A") < 2 and "LLL" not in record
''', tests=["('PPALLP',)", "('PPALLL',)", "('',)", "('AA',)", "('LALL',)", "('LLALL',)", "('PLLPLLP',)", "('ALLL',)", "('A',)"],
mutants=[("record.count(\"A\") < 2", "record.count(\"A\") <= 2"), ("\"LLL\" not in record", "\"LL\" not in record")]))

P.append(dict(id="easy_021", entry="reverse_only_letters", prompt='''def reverse_only_letters(s: str) -> str:
    """Reverse the order of the letters of s while every non-letter character stays at its position.
    >>> reverse_only_letters("ab-cd")
    'dc-ba'
    >>> reverse_only_letters("a-bC-dEf-ghIj")
    'j-Ih-gfE-dCba'
    """
''', solution='''    letters = [c for c in s if c.isalpha()]
    return "".join(letters.pop() if c.isalpha() else c for c in s)
''', tests=["('ab-cd',)", "('a-bC-dEf-ghIj',)", "('',)", "('123',)", "('Test1ng-Leet=code-Q!',)", "('a',)", "('ab c',)"],
mutants=[("letters.pop() if c.isalpha() else c", "letters.pop(0) if c.isalpha() else c"), ("letters.pop() if c.isalpha() else c", "letters.pop() if c.isalnum() else c")]))

P.append(dict(id="easy_022", entry="can_plant", prompt='''from typing import List


def can_plant(bed: List[int], n: int) -> bool:
    """bed holds 0 (empty plot) and 1 (planted), with no two adjacent 1s. Return True if n more flowers can be planted
    without any two flowers being adjacent.
    >>> can_plant([1, 0, 0, 0, 1], 1)
    True
    >>> can_plant([1, 0, 0, 0, 1], 2)
    False
    """
''', solution='''    bed = list(bed); count = 0
    for i in range(len(bed)):
        if bed[i] == 0 and (i == 0 or bed[i - 1] == 0) and (i == len(bed) - 1 or bed[i + 1] == 0):
            bed[i] = 1; count += 1
    return count >= n
''', tests=["([1, 0, 0, 0, 1], 1)", "([1, 0, 0, 0, 1], 2)", "([], 0)", "([0], 1)", "([0, 0], 2)", "([0, 0, 1, 0, 0], 2)", "([1, 0, 1, 0, 1], 1)", "([0, 0, 0, 0, 0], 3)", "([0, 0, 0, 0, 0], 4)"],
mutants=[("bed[i] = 1; count += 1", "count += 1"), ("return count >= n", "return count > n")]))

P.append(dict(id="easy_023", entry="latest_time", prompt='''def latest_time(t: str) -> str:
    """t is "hh:mm" in which some digits are '?'. Replace every '?' to obtain the latest valid 24-hour time between
    00:00 and 23:59 (one always exists).
    >>> latest_time("2?:?0")
    '23:50'
    >>> latest_time("0?:3?")
    '09:39'
    """
''', solution='''    h1, h2, _, m1, m2 = t
    if h1 == "?":
        h1 = "2" if h2 in "?0123" else "1"
    if h2 == "?":
        h2 = "3" if h1 == "2" else "9"
    if m1 == "?":
        m1 = "5"
    if m2 == "?":
        m2 = "9"
    return h1 + h2 + ":" + m1 + m2
''', tests=["('2?:?0',)", "('0?:3?',)", "('1?:22',)", "('??:??',)", "('?4:5?',)", "('?3:00',)", "('2?:??',)", "('?9:?9',)"],
mutants=[("h1 = \"2\" if h2 in \"?0123\" else \"1\"", "h1 = \"2\" if h2 in \"?012\" else \"1\""), ("h2 = \"3\" if h1 == \"2\" else \"9\"", "h2 = \"3\" if h1 in \"12\" else \"9\"")]))

P.append(dict(id="easy_024", entry="most_common_unbanned", prompt='''from typing import List


def most_common_unbanned(paragraph: str, banned: List[str]) -> str:
    """Words are the maximal runs of letters a-z in the lower-cased paragraph. Return the most frequent word that is not
    in banned (lower-case words); on a tie, the one that appears first. Such a word always exists.
    >>> most_common_unbanned("Bob hit a ball, the hit BALL flew far after it was hit.", ["hit"])
    'ball'
    """
''', solution='''    import re
    words = re.findall(r"[a-z]+", paragraph.lower()); ban = set(banned); counts = {}
    for w in words:
        if w not in ban:
            counts[w] = counts.get(w, 0) + 1
    best = max(counts.values())
    return next(w for w in words if counts.get(w) == best)
''', tests=["('Bob hit a ball, the hit BALL flew far after it was hit.', ['hit'])", "('a.', [])", "('a, a, a, a, b,b,b,c, c', ['a'])", "('Tie tie TIE x y y Y', [])",
            "('one two two three three', ['two'])", "('x9y z', [])"],
mutants=[("return next(w for w in words if counts.get(w) == best)", "return next(w for w in reversed(words) if counts.get(w) == best)"), ("if w not in ban:", "if True:")]))

P.append(dict(id="easy_026", entry="bottles_drunk", prompt='''def bottles_drunk(full: int, exchange: int) -> int:
    """You have `full` full bottles and can trade `exchange` (>= 2) empty bottles for one full bottle, as often as you
    like. Return the total number of bottles you can drink.
    >>> bottles_drunk(9, 3)
    13
    >>> bottles_drunk(15, 4)
    19
    """
''', solution='''    total = empty = full
    while empty >= exchange:
        new = empty // exchange; total += new; empty = empty % exchange + new
    return total
''', tests=["(9, 3)", "(15, 4)", "(0, 2)", "(1, 2)", "(2, 2)", "(5, 5)", "(100, 3)", "(7, 10)"],
mutants=[("new = empty // exchange; total += new; empty = empty % exchange + new", "new = empty // exchange; total += new; empty = new"), ("while empty >= exchange:", "while empty > exchange:")]))

P.append(dict(id="easy_027", entry="slugify", prompt='''def slugify(title: str) -> str:
    """Make a URL slug: lower-case title, keep ASCII letters and digits, turn every run of other characters into a single
    '-', and drop any '-' at the start or end.
    >>> slugify("Hello, World!")
    'hello-world'
    >>> slugify("  Déjà vu 2  ")
    'd-j-vu-2'
    """
''', solution='''    out = []; dash = False
    for ch in title.lower():
        if ch.isascii() and ch.isalnum():
            out.append(ch); dash = False
        elif out and not dash:
            out.append("-"); dash = True
    return "".join(out).rstrip("-")
''', tests=["('Hello, World!',)", "('  Déjà vu 2  ',)", "('',)", "('---',)", "('A--B',)", "('Already-a-slug',)", "('C++ & Python 3.12',)", "('__init__',)"],
mutants=[("if ch.isascii() and ch.isalnum():", "if ch.isalnum():"), ("return \"\".join(out).rstrip(\"-\")", "return \"\".join(out)")]))

P.append(dict(id="easy_028", entry="count_odd_between", prompt='''def count_odd_between(lo: int, hi: int) -> int:
    """Count the odd integers x with lo <= x <= hi (0 <= lo <= hi <= 10**18).
    >>> count_odd_between(3, 7)
    3
    >>> count_odd_between(8, 10)
    1
    """
''', solution='''    return (hi + 1) // 2 - lo // 2
''', tests=["(3, 7)", "(8, 10)", "(0, 0)", "(1, 1)", "(2, 2)", "(5, 6)", "(0, 10 ** 18)", "(10 ** 17 + 1, 10 ** 18)"],
mutants=[("return (hi + 1) // 2 - lo // 2", "return (hi - lo) // 2"), ("return (hi + 1) // 2 - lo // 2", "return hi // 2 - lo // 2")]))

P.append(dict(id="easy_029", entry="final_destination", prompt='''from typing import List, Tuple


def final_destination(paths: List[Tuple[str, str]]) -> str:
    """paths are direct trips (from, to) that together form one route without branches or loops. Return the city where
    the route ends (the one with no trip leaving it).
    >>> final_destination([("London", "New York"), ("New York", "Lima"), ("Lima", "Sao Paulo")])
    'Sao Paulo'
    """
''', solution='''    starts = {a for a, _ in paths}
    return next(b for _, b in paths if b not in starts)
''', tests=["([('London', 'New York'), ('New York', 'Lima'), ('Lima', 'Sao Paulo')],)", "([('A', 'Z')],)", "([('B', 'C'), ('D', 'B'), ('C', 'A')],)", "([('x', 'y'), ('y', 'x2')],)"],
mutants=[("return next(b for _, b in paths if b not in starts)", "return next(b for _, b in paths if b in starts)"), ("starts = {a for a, _ in paths}", "starts = {a for a, _ in paths[1:]}")]))

P.append(dict(id="easy_033", entry="single_block_of_ones", prompt='''def single_block_of_ones(bits: str) -> bool:
    """bits is a string of '0' and '1'. Return True if all its '1' characters form at most one contiguous block.
    >>> single_block_of_ones("1001")
    False
    >>> single_block_of_ones("0110")
    True
    """
''', solution='''    return "01" not in bits.strip("0")
''', tests=["('1001',)", "('0110',)", "('',)", "('0',)", "('1',)", "('10101',)", "('0011100',)", "('1111',)", "('100000001',)"],
mutants=[("return \"01\" not in bits.strip(\"0\")", "return \"010\" not in bits.strip(\"0\")"), ("return \"01\" not in bits.strip(\"0\")", "return \"01\" not in bits")]))

P.append(dict(id="easy_038", entry="goat_latin", prompt='''def goat_latin(sentence: str) -> str:
    """Words are separated by single spaces. For the i-th word (1-based): if it starts with a vowel (a, e, i, o, u, any
    case) append "ma"; otherwise move its first letter to the end and then append "ma"; finally append i letters 'a'.
    >>> goat_latin("I speak Goat Latin")
    'Imaa peaksmaaa oatGmaaaa atinLmaaaaa'
    """
''', solution='''    out = []
    for i, w in enumerate(sentence.split(" "), 1):
        if w[0].lower() not in "aeiou":
            w = w[1:] + w[0]
        out.append(w + "ma" + "a" * i)
    return " ".join(out)
''', tests=["('I speak Goat Latin',)", "('a',)", "('b',)", "('The quick brown fox',)", "('Each word',)", "('Up up Up',)"],
mutants=[("out.append(w + \"ma\" + \"a\" * i)", "out.append(w + \"ma\" + \"a\" * (i - 1))"), ("if w[0].lower() not in \"aeiou\":", "if w[0] not in \"aeiou\":")]))

P.append(dict(id="easy_041", entry="sum_of_unique", prompt='''from typing import List


def sum_of_unique(nums: List[int]) -> int:
    """Return the sum of the values that occur exactly once in nums.
    >>> sum_of_unique([1, 2, 3, 2])
    4
    >>> sum_of_unique([1, 1, 1])
    0
    """
''', solution='''    from collections import Counter
    c = Counter(nums)
    return sum(v for v, k in c.items() if k == 1)
''', tests=["([1, 2, 3, 2],)", "([1, 1, 1],)", "([],)", "([5],)", "([1, 2, 3, 4],)", "([-1, -1, 2],)", "([3, 3, 4, 4, 5],)"],
mutants=[("if k == 1", "if k >= 1"), ("return sum(v for v, k in c.items() if k == 1)", "return sum(v * k for v, k in c.items() if k == 1) + sum(1 for v, k in c.items() if k == 2)")]))

P.append(dict(id="easy_045", entry="one_swap_equal", prompt='''def one_swap_equal(a: str, b: str) -> bool:
    """True if swapping the characters at exactly two different positions of a gives b.
    >>> one_swap_equal("ab", "ba")
    True
    >>> one_swap_equal("ab", "ab")
    False
    >>> one_swap_equal("aa", "aa")
    True
    """
''', solution='''    if len(a) != len(b):
        return False
    if a == b:
        return len(set(a)) < len(a)
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    return len(diff) == 2 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
''', tests=["('ab', 'ba')", "('ab', 'ab')", "('aa', 'aa')", "('abcd', 'abcd')", "('abcaa', 'abcbb')", "('abcd', 'badc')", "('', '')", "('ab', 'abc')", "('abab', 'abab')", "('xyz', 'zyx')"],
mutants=[("return len(set(a)) < len(a)", "return True"), ("return len(diff) == 2 and", "return len(diff) >= 2 and")]))

P.append(dict(id="easy_048", entry="can_have_most", prompt='''from typing import List


def can_have_most(candies: List[int], extra: int) -> List[bool]:
    """For each child, report whether giving it all `extra` candies would make its count at least as large as the
    largest count among all children.
    >>> can_have_most([2, 3, 5, 1, 3], 3)
    [True, True, True, False, True]
    """
''', solution='''    if not candies:
        return []
    top = max(candies)
    return [c + extra >= top for c in candies]
''', tests=["([2, 3, 5, 1, 3], 3)", "([1], 0)", "([4, 2, 1, 1, 2], 1)", "([12, 1, 12], 10)", "([], 5)"],
mutants=[("return [c + extra >= top for c in candies]", "return [c + extra > top for c in candies]"), ("top = max(candies)", "top = max(candies) + 1")]))

P.append(dict(id="easy_055", entry="truncate_words", prompt='''def truncate_words(text: str, k: int) -> str:
    """Split text into whitespace-separated words. If it has at most k words, return them joined by single spaces;
    otherwise return the first k words joined by single spaces followed by "..." (k >= 0).
    >>> truncate_words("Hello there, how are you", 3)
    'Hello there, how...'
    >>> truncate_words("short one", 5)
    'short one'
    """
''', solution='''    words = text.split()
    if len(words) <= k:
        return " ".join(words)
    return " ".join(words[:k]) + "..."
''', tests=["('Hello there, how are you', 3)", "('short one', 5)", "('', 0)", "('a b', 0)", "('  spaced   out  words ', 2)", "('one', 1)", "('x y z', 3)"],
mutants=[("if len(words) <= k:", "if len(words) < k:"), ("return \" \".join(words[:k]) + \"...\"", "return \" \".join(words[:k + 1]) + \"...\"")]))

P.append(dict(id="easy_056", entry="max_ascending_sum", prompt='''from typing import List


def max_ascending_sum(nums: List[int]) -> int:
    """nums holds positive integers. Return the largest sum of a contiguous piece in which every element is strictly
    larger than the one before it (0 for an empty list).
    >>> max_ascending_sum([10, 20, 30, 5, 10, 50])
    65
    >>> max_ascending_sum([12, 17, 15, 13, 10, 11, 12])
    33
    """
''', solution='''    best = cur = 0; prev = None
    for x in nums:
        cur = cur + x if prev is not None and x > prev else x
        best = max(best, cur); prev = x
    return best
''', tests=["([10, 20, 30, 5, 10, 50],)", "([12, 17, 15, 13, 10, 11, 12],)", "([],)", "([7],)", "([3, 3, 3],)", "([1, 2, 3, 4],)", "([5, 4, 3, 2, 1],)", "([100, 10, 1, 2, 3, 4, 5],)"],
mutants=[("if prev is not None and x > prev else x", "if prev is not None and x >= prev else x"), ("cur = cur + x if prev is not None and x > prev else x", "cur = cur + x if prev is not None and x > prev else 0")]))

P.append(dict(id="easy_060", entry="max_to_the_right", prompt='''from typing import List


def max_to_the_right(nums: List[int]) -> List[int]:
    """nums holds non-negative integers. Replace every element by the largest element strictly to its right, and the last
    element by -1.
    >>> max_to_the_right([17, 18, 5, 4, 6, 1])
    [18, 6, 6, 6, 1, -1]
    """
''', solution='''    out = [0] * len(nums); m = -1
    for i in range(len(nums) - 1, -1, -1):
        out[i] = m; m = max(m, nums[i])
    return out
''', tests=["([17, 18, 5, 4, 6, 1],)", "([],)", "([400],)", "([1, 2, 3],)", "([3, 2, 1],)", "([5, 5, 5],)", "([0, 0],)"],
mutants=[("out[i] = m; m = max(m, nums[i])", "m = max(m, nums[i]); out[i] = m"), ("out = [0] * len(nums); m = -1", "out = [0] * len(nums); m = 0")]))

P.append(dict(id="easy_062", entry="fullest_digit_sum_box", prompt='''def fullest_digit_sum_box(lo: int, hi: int) -> int:
    """Balls numbered lo..hi (1 <= lo <= hi <= 100_000) are put into boxes labelled by the digit sum of the ball's number.
    Return how many balls the fullest box receives.
    >>> fullest_digit_sum_box(1, 10)
    2
    >>> fullest_digit_sum_box(19, 28)
    2
    """
''', solution='''    from collections import Counter
    c = Counter(sum(map(int, str(x))) for x in range(lo, hi + 1))
    return max(c.values())
''', tests=["(1, 10)", "(19, 28)", "(5, 15)", "(1, 1)", "(11, 104)", "(999, 1001)", "(10, 10)", "(1, 100000)"],
mutants=[("range(lo, hi + 1)", "range(lo, hi)"), ("return max(c.values())", "return len(c)")]))

P.append(dict(id="easy_067", entry="reformat_date", prompt='''def reformat_date(date: str) -> str:
    """date looks like "20th Oct 2052": a day with an English ordinal suffix (st, nd, rd, th), a three-letter month
    (Jan ... Dec) and a four-digit year. Return it as "YYYY-MM-DD".
    >>> reformat_date("20th Oct 2052")
    '2052-10-20'
    >>> reformat_date("1st Jan 1999")
    '1999-01-01'
    """
''', solution='''    day, mon, year = date.split()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return "%s-%02d-%02d" % (year, months.index(mon) + 1, int(day[:-2]))
''', tests=["('20th Oct 2052',)", "('1st Jan 1999',)", "('31st Dec 2100',)", "('2nd Feb 1900',)", "('23rd Mar 2023',)", "('11th Nov 2011',)"],
mutants=[("int(day[:-2])", "int(day[:-3] or 0)"), ("months.index(mon) + 1", "months.index(mon)")]))

P.append(dict(id="easy_068", entry="day_of_year", prompt='''def day_of_year(date: str) -> int:
    """date is "YYYY-MM-DD" in the Gregorian calendar. Return its day number within the year (January 1st is 1).
    >>> day_of_year("2019-02-10")
    41
    >>> day_of_year("2004-03-01")
    61
    """
''', solution='''    y, m, d = map(int, date.split("-"))
    leap = (y % 4 == 0 and y % 100 != 0) or y % 400 == 0
    days = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return sum(days[:m - 1]) + d
''', tests=["('2019-02-10',)", "('2004-03-01',)", "('1900-03-01',)", "('2000-12-31',)", "('2023-01-01',)", "('2100-12-31',)"],
mutants=[("leap = (y % 4 == 0 and y % 100 != 0) or y % 400 == 0", "leap = y % 4 == 0"), ("return sum(days[:m - 1]) + d", "return sum(days[:m]) + d")]))

P.append(dict(id="easy_069", entry="max_six_nine", prompt='''def max_six_nine(n: int) -> int:
    """n is a positive integer whose digits are all 6 or 9. Change at most one digit (6 to 9 or 9 to 6) to make the number
    as large as possible and return it.
    >>> max_six_nine(9669)
    9969
    >>> max_six_nine(9999)
    9999
    """
''', solution='''    return int(str(n).replace("6", "9", 1))
''', tests=["(9669,)", "(9999,)", "(6,)", "(9,)", "(666,)", "(96,)", "(69696,)"],
mutants=[("return int(str(n).replace(\"6\", \"9\", 1))", "return int(str(n).replace(\"6\", \"9\"))"), ("return int(str(n).replace(\"6\", \"9\", 1))", "return int(str(n)[::-1].replace(\"6\", \"9\", 1)[::-1])")]))

P.append(dict(id="easy_070", entry="thousand_dots", prompt='''def thousand_dots(n: int) -> str:
    """Write the non-negative integer n with '.' between groups of three digits counted from the right.
    >>> thousand_dots(1234567)
    '1.234.567'
    >>> thousand_dots(987)
    '987'
    """
''', solution='''    s = str(n); out = []
    while len(s) > 3:
        out.append(s[-3:]); s = s[:-3]
    out.append(s)
    return ".".join(reversed(out))
''', tests=["(1234567,)", "(987,)", "(0,)", "(1000,)", "(100000,)", "(12345,)", "(10 ** 12,)"],
mutants=[("while len(s) > 3:", "while len(s) >= 3:"), ("return \".\".join(reversed(out))", "return \".\".join(out)")]))

P.append(dict(id="easy_074", entry="long_pressed", prompt='''def long_pressed(name: str, typed: str) -> bool:
    """While typing name, some keys may have been held so that their character appeared one or more extra times in a row.
    Return True if typed could have been produced this way from name.
    >>> long_pressed("alex", "aaleex")
    True
    >>> long_pressed("saeed", "ssaaedd")
    False
    """
''', solution='''    i = 0
    for j, ch in enumerate(typed):
        if i < len(name) and name[i] == ch:
            i += 1
        elif j == 0 or ch != typed[j - 1]:
            return False
    return i == len(name)
''', tests=["('alex', 'aaleex')", "('saeed', 'ssaaedd')", "('', '')", "('a', '')", "('', 'a')", "('abc', 'abcc')", "('vtkgn', 'vttkgnn')", "('aa', 'a')", "('xy', 'xxyyx')"],
mutants=[("    return i == len(name)", "    return True"), ("elif j == 0 or ch != typed[j - 1]:", "elif j == 0:")]))

P.append(dict(id="easy_078", entry="goal_parser", prompt='''def goal_parser(command: str) -> str:
    """command is made of the pieces "G", "()" and "(al)". Interpret "G" as "G", "()" as "o" and "(al)" as "al" and
    return the concatenation.
    >>> goal_parser("G()(al)")
    'Goal'
    >>> goal_parser("G()()()()(al)")
    'Gooooal'
    """
''', solution='''    return command.replace("()", "o").replace("(al)", "al")
''', tests=["('G()(al)',)", "('G()()()()(al)',)", "('',)", "('(al)G(al)()()G',)", "('G',)", "('()',)"],
mutants=[(".replace(\"()\", \"o\")", ".replace(\"()\", \"0\")"), (".replace(\"(al)\", \"al\")", ".replace(\"(al)\", \"a\")")]))

P.append(dict(id="easy_080", entry="star_center", prompt='''from typing import List, Tuple


def star_center(edges: List[Tuple[int, int]]) -> int:
    """edges (at least one) form a star: one centre node joined to every other node. Return the centre; with a single
    edge, return the smaller of its two nodes.
    >>> star_center([(1, 2), (2, 3), (4, 2)])
    2
    >>> star_center([(5, 9)])
    5
    """
''', solution='''    a, b = edges[0]
    if len(edges) == 1:
        return min(a, b)
    return a if a in edges[1] else b
''', tests=["([(1, 2), (2, 3), (4, 2)],)", "([(5, 9)],)", "([(1, 2), (5, 1), (1, 3), (1, 4)],)", "([(10, 3), (3, 7)],)", "([(9, 1)],)"],
mutants=[("return min(a, b)", "return max(a, b)"), ("return a if a in edges[1] else b", "return a")]))

P.append(dict(id="easy_086", entry="busy_at", prompt='''from typing import List


def busy_at(start: List[int], end: List[int], t: int) -> int:
    """Person i is busy from start[i] to end[i] inclusive. Count the people busy at time t.
    >>> busy_at([1, 2, 3], [3, 2, 7], 4)
    1
    """
''', solution='''    return sum(1 for s, e in zip(start, end) if s <= t <= e)
''', tests=["([1, 2, 3], [3, 2, 7], 4)", "([], [], 5)", "([4], [4], 4)", "([1, 1, 1], [1, 3, 2], 2)", "([9, 8, 7], [10, 10, 10], 7)", "([1, 5], [5, 9], 5)"],
mutants=[("if s <= t <= e", "if s < t <= e"), ("if s <= t <= e", "if s <= t < e")]))

P.append(dict(id="easy_088", entry="substrings_of_others", prompt='''from typing import List


def substrings_of_others(words: List[str]) -> List[str]:
    """words are distinct. Return, sorted, the words that are a substring of some other word in the list.
    >>> substrings_of_others(["mass", "as", "hero", "superhero"])
    ['as', 'hero']
    """
''', solution='''    return sorted({w for w in words if any(w != o and w in o for o in words)})
''', tests=["(['mass', 'as', 'hero', 'superhero'],)", "([],)", "(['a'],)", "(['leetcode', 'et', 'code'],)", "(['blue', 'green', 'bu'],)", "(['abc', 'b', 'bc', 'c'],)"],
mutants=[("if any(w != o and w in o for o in words)", "if any(w in o for o in words)"), ("if any(w != o and w in o for o in words)", "if any(w != o and o in w for o in words)")]))

P.append(dict(id="easy_092", entry="complement_bits", prompt='''def complement_bits(n: int) -> int:
    """Flip every bit of the binary representation of the non-negative n (without leading zeros) and return the value;
    the representation of 0 is "0", so 0 gives 1.
    >>> complement_bits(5)
    2
    >>> complement_bits(1)
    0
    """
''', solution='''    if n == 0:
        return 1
    return n ^ ((1 << n.bit_length()) - 1)
''', tests=["(5,)", "(1,)", "(0,)", "(7,)", "(10,)", "(2 ** 40,)", "(123456789,)"],
mutants=[("    if n == 0:\n        return 1\n", ""), ("return n ^ ((1 << n.bit_length()) - 1)", "return n ^ ((1 << (n.bit_length() + 1)) - 1)")]))

P.append(dict(id="easy_100", entry="highest_altitude", prompt='''from typing import List


def highest_altitude(gains: List[int]) -> int:
    """A hike starts at altitude 0 and gains[i] is the change of altitude on leg i. Return the highest altitude reached,
    the start included.
    >>> highest_altitude([-5, 1, 5, 0, -7])
    1
    >>> highest_altitude([-4, -3, -2])
    0
    """
''', solution='''    alt = best = 0
    for g in gains:
        alt += g; best = max(best, alt)
    return best
''', tests=["([-5, 1, 5, 0, -7],)", "([-4, -3, -2],)", "([],)", "([3],)", "([1, -1, 1, -1, 5],)", "([-1, 10, -20, 15],)"],
mutants=[("alt = best = 0", "alt = 0; best = -10 ** 9"), ("alt += g; best = max(best, alt)", "alt += g; best = alt")]))
