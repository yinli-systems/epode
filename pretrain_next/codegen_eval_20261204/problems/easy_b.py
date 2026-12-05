# EpodeCode easy 026-050 (2026-12-04). Original problems; format: see build_codegen.py.
P = []

P.append(dict(id="easy_030", entry="clamp_all", prompt='''from typing import List


def clamp_all(nums: List[int], low: int, high: int) -> List[int]:
    """Return a new list where every value below low becomes low and every value above high becomes high.
    low <= high.
    >>> clamp_all([-5, 3, 12], 0, 10)
    [0, 3, 10]
    """
''', solution='''    return [min(max(x, low), high) for x in nums]
''', tests=["([-5, 3, 12], 0, 10)", "([], 1, 2)", "([5, 5, 5], 5, 5)", "([1, 2, 3], 2, 2)", "([-10, -20], -15, -12)", "([100, 0, 50], 0, 100)"],
mutants=[("min(max(x, low), high)", "max(min(x, low), high)"), ("min(max(x, low), high)", "min(x, high)")]))

P.append(dict(id="easy_031", entry="vowel_positions", prompt='''from typing import List


def vowel_positions(word: str) -> List[int]:
    """Return the 0-based positions of the vowels (a, e, i, o, u, either case) in word.
    >>> vowel_positions("Education")
    [0, 2, 4, 6, 7]
    """
''', solution='''    return [i for i, c in enumerate(word) if c.lower() in "aeiou"]
''', tests=["('Education',)", "('',)", "('rhythm',)", "('AEIOU',)", "('queue',)", "('bcdfa',)"],
mutants=[("c.lower() in \"aeiou\"", "c in \"aeiou\""), ("[i for i, c in enumerate(word)", "[i + 1 for i, c in enumerate(word)")]))

P.append(dict(id="easy_032", entry="halve_evens", prompt='''from typing import List


def halve_evens(nums: List[int]) -> List[int]:
    """Return a list where even numbers are divided by 2 (integer result) and odd numbers are left unchanged.
    >>> halve_evens([4, 3, -6, 0])
    [2, 3, -3, 0]
    """
''', solution='''    return [x // 2 if x % 2 == 0 else x for x in nums]
''', tests=["([4, 3, -6, 0],)", "([],)", "([1, 3, 5],)", "([2, 4, 8],)", "([-1, -2, -3],)", "([100],)"],
mutants=[("x % 2 == 0", "x % 2 == 1"), ("x // 2", "abs(x) // 2")]))

P.append(dict(id="easy_034", entry="sort_by_last_char", prompt='''from typing import List


def sort_by_last_char(words: List[str]) -> List[str]:
    """Sort non-empty words by their last character; words with the same last character keep their original order.
    >>> sort_by_last_char(["cab", "bee", "dad", "ace"])
    ['cab', 'dad', 'bee', 'ace']
    """
''', solution='''    return sorted(words, key=lambda w: w[-1])
''', tests=["(['cab', 'bee', 'dad', 'ace'],)", "([],)", "(['z', 'y', 'x'],)", "(['ab', 'cb', 'bb'],)", "(['hello', 'world', 'python', 'code'],)"],
mutants=[("w[-1]", "w[0]"), ("sorted(words, key=lambda w: w[-1])", "sorted(words, key=lambda w: (w[-1], w))")]))

P.append(dict(id="easy_035", entry="nth_word_upper", prompt='''def nth_word_upper(sentence: str, n: int) -> str:
    """Return sentence with its n-th word (1-based, words separated by single spaces) in upper case.
    If there is no n-th word, return sentence unchanged.
    >>> nth_word_upper("one two three", 2)
    'one TWO three'
    >>> nth_word_upper("solo", 3)
    'solo'
    """
''', solution='''    words = sentence.split(" ")
    if 1 <= n <= len(words):
        words[n - 1] = words[n - 1].upper()
    return " ".join(words)
''', tests=["('one two three', 2)", "('solo', 3)", "('a b c', 1)", "('a b c', 3)", "('a b c', 0)", "('', 1)", "('mixed Case here', 2)"],
mutants=[("words[n - 1] = words[n - 1].upper()", "words[n] = words[n].upper()"), ("1 <= n <= len(words)", "0 <= n <= len(words)")]))

P.append(dict(id="easy_036", entry="average_floor", prompt='''from typing import List


def average_floor(nums: List[int]) -> int:
    """Return the average of nums rounded down to an integer (floor), or 0 for an empty list.
    >>> average_floor([1, 2, 4])
    2
    >>> average_floor([-1, -2])
    -2
    """
''', solution='''    if not nums:
        return 0
    return sum(nums) // len(nums)
''', tests=["([1, 2, 4],)", "([-1, -2],)", "([],)", "([5],)", "([1, 2],)", "([-3, 3, 1],)", "([100, 200, 301],)"],
mutants=[("sum(nums) // len(nums)", "int(sum(nums) / len(nums))"), ("sum(nums) // len(nums)", "round(sum(nums) / len(nums))")]))

P.append(dict(id="easy_037", entry="alternating_signs", prompt='''from typing import List


def alternating_signs(nums: List[int]) -> bool:
    """Return True if the signs of consecutive elements alternate (positive, negative, positive, ... or the reverse).
    Zero is neither positive nor negative, so any zero makes the answer False. Empty and one-element lists
    without zero return True.
    >>> alternating_signs([1, -2, 3, -4])
    True
    >>> alternating_signs([1, 2])
    False
    """
''', solution='''    if any(x == 0 for x in nums):
        return False
    return all((a > 0) != (b > 0) for a, b in zip(nums, nums[1:]))
''', tests=["([1, -2, 3, -4],)", "([1, 2],)", "([],)", "([5],)", "([0],)", "([-1, 1, -1],)", "([1, -1, 0],)", "([-3, -3],)", "([2, -1, 3, 4],)", "([1, 0, 1],)", "([3, 0],)"],
mutants=[("if any(x == 0 for x in nums):", "if nums and nums[0] == 0:"), ("(a > 0) != (b > 0)", "(a > 0) == (b > 0)")]))

P.append(dict(id="easy_039", entry="count_increases", prompt='''from typing import List


def count_increases(nums: List[int]) -> int:
    """Count how many elements are strictly larger than the element just before them.
    >>> count_increases([1, 3, 2, 5, 5, 6])
    3
    """
''', solution='''    return sum(1 for a, b in zip(nums, nums[1:]) if b > a)
''', tests=["([1, 3, 2, 5, 5, 6],)", "([],)", "([1],)", "([5, 4, 3],)", "([1, 2, 3, 4],)", "([2, 2, 2],)", "([-1, 0, -1, 0],)"],
mutants=[("b > a", "b >= a"), ("b > a", "b < a")]))

P.append(dict(id="easy_040", entry="pad_center", prompt='''def pad_center(s: str, width: int, fill: str) -> str:
    """Center s in a string of the given width using the single character fill. If the padding cannot be split
    evenly, the extra fill character goes on the RIGHT. If s is already at least width long, return s.
    >>> pad_center("ab", 5, "*")
    '*ab**'
    >>> pad_center("abc", 2, "-")
    'abc'
    """
''', solution='''    total = width - len(s)
    if total <= 0:
        return s
    left = total // 2
    return fill * left + s + fill * (total - left)
''', tests=["('ab', 5, '*')", "('abc', 2, '-')", "('', 4, '.')", "('x', 2, '#')", "('mid', 9, '=')", "('even', 6, ' ')"],
mutants=[("left = total // 2", "left = (total + 1) // 2"), ("return fill * left + s + fill * (total - left)", "return fill * (total - left) + s + fill * left")]))

P.append(dict(id="easy_042", entry="tag_wrap", prompt='''def tag_wrap(text: str, tag: str) -> str:
    """Wrap text in an HTML-like tag pair, e.g. tag "b" gives "<b>text</b>". An empty tag returns text unchanged.
    >>> tag_wrap("hi", "em")
    '<em>hi</em>'
    >>> tag_wrap("hi", "")
    'hi'
    """
''', solution='''    if not tag:
        return text
    return f"<{tag}>{text}</{tag}>"
''', tests=["('hi', 'em')", "('hi', '')", "('', 'p')", "('a b', 'span')", "('<x>', 'i')"],
mutants=[("f\"<{tag}>{text}</{tag}>\"", "f\"<{tag}>{text}<{tag}>\""), ("if not tag:\n        return text\n", "")]))

P.append(dict(id="easy_043", entry="consonant_count", prompt='''def consonant_count(s: str) -> int:
    """Count the consonants in s: English letters that are not vowels (a, e, i, o, u); case is ignored and
    non-letters are not counted.
    >>> consonant_count("Hello, World!")
    7
    """
''', solution='''    return sum(1 for c in s.lower() if "a" <= c <= "z" and c not in "aeiou")
''', tests=["('Hello, World!',)", "('',)", "('aeiou',)", "('BCDF',)", "('123 xyz',)", "('Rhythm and blues',)"],
mutants=[("\"a\" <= c <= \"z\" and ", ""), ("s.lower()", "s")]))

P.append(dict(id="easy_044", entry="pairwise_sums", prompt='''from typing import List


def pairwise_sums(nums: List[int]) -> List[int]:
    """Return the list of sums of each pair of neighbours: [nums[0] + nums[1], nums[1] + nums[2], ...].
    >>> pairwise_sums([1, 2, 3, 4])
    [3, 5, 7]
    >>> pairwise_sums([5])
    []
    """
''', solution='''    return [a + b for a, b in zip(nums, nums[1:])]
''', tests=["([1, 2, 3, 4],)", "([5],)", "([],)", "([-1, 1],)", "([0, 0, 0],)", "([10, -20, 30, -40],)"],
mutants=[("zip(nums, nums[1:])", "zip(nums, nums[2:])"), ("a + b", "a - b")]))

P.append(dict(id="easy_046", entry="count_true_flags", prompt='''from typing import List


def count_true_flags(flags: List[str]) -> int:
    """flags contains strings such as "yes", "No", "TRUE", "0", "1", "false". Count the ones that mean true:
    "yes", "true" or "1", compared case-insensitively after stripping surrounding whitespace.
    >>> count_true_flags(["Yes", " no", "1", "TRUE ", "y"])
    3
    """
''', solution='''    return sum(1 for f in flags if f.strip().lower() in ("yes", "true", "1"))
''', tests=["(['Yes', ' no', '1', 'TRUE ', 'y'],)", "([],)", "(['0', 'false', 'no'],)", "(['  yes  ', 'True', '1'],)", "(['11', 'yess', 'tru'],)"],
mutants=[("f.strip().lower()", "f.lower()"), ("(\"yes\", \"true\", \"1\")", "(\"yes\", \"true\", \"1\", \"y\")")]))

P.append(dict(id="easy_047", entry="last_digit_sum", prompt='''from typing import List


def last_digit_sum(nums: List[int]) -> int:
    """Return the sum of the last decimal digits of the numbers in nums. The last digit of a negative number
    is taken from its absolute value (the last digit of -17 is 7).
    >>> last_digit_sum([12, 7, -35])
    14
    """
''', solution='''    return sum(abs(x) % 10 for x in nums)
''', tests=["([12, 7, -35],)", "([],)", "([0],)", "([-1, -11, -111],)", "([10, 20, 30],)", "([99, 199],)"],
mutants=[("abs(x) % 10", "x % 10"), ("abs(x) % 10", "abs(x) // 10")]))

P.append(dict(id="easy_049", entry="every_other_word", prompt='''def every_other_word(sentence: str) -> str:
    """Return the 1st, 3rd, 5th, ... words of sentence (whitespace-separated), joined by single spaces.
    >>> every_other_word("the cat sat on the mat")
    'the sat the'
    """
''', solution='''    return " ".join(sentence.split()[::2])
''', tests=["('the cat sat on the mat',)", "('',)", "('one',)", "('one two',)", "('  a  b  c  ',)", "('1 2 3 4 5 6 7',)"],
mutants=[("[::2]", "[1::2]"), ("sentence.split()", "sentence.split(' ')")]))

P.append(dict(id="easy_050", entry="balance_after", prompt='''from typing import List


def balance_after(start: int, moves: List[str]) -> int:
    """Start with the balance start. Each move is "+N" (deposit N) or "-N" (withdraw N). A withdrawal that would
    make the balance negative is ignored. Return the final balance.
    >>> balance_after(10, ["+5", "-20", "-15"])
    0
    """
''', solution='''    bal = start
    for m in moves:
        amount = int(m[1:])
        if m[0] == "+":
            bal += amount
        elif bal - amount >= 0:
            bal -= amount
    return bal
''', tests=["(10, ['+5', '-20', '-15'])", "(0, [])", "(0, ['-1'])", "(5, ['-5', '+3', '-4'])", "(100, ['+0', '-100', '+1'])", "(7, ['-3', '-3', '-3'])"],
mutants=[("bal - amount >= 0", "bal - amount > 0"), ("        elif bal - amount >= 0:\n            bal -= amount", "        else:\n            bal -= amount")]))
