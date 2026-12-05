# EpodeCode easy 001-025 (2026-12-04). Original problems; format: see build_codegen.py.
P = []

P.append(dict(id="easy_003", entry="upper_every_third", prompt='''def upper_every_third(s: str) -> str:
    """Return s with every third character (positions 3, 6, 9, ... counting from 1) converted to upper case.
    The other characters are unchanged.
    >>> upper_every_third("abcdefgh")
    'abCdeFgh'
    >>> upper_every_third("ab")
    'ab'
    """
''', solution='''    return "".join(c.upper() if (i + 1) % 3 == 0 else c for i, c in enumerate(s))
''', tests=["('abcdefgh',)", "('ab',)", "('',)", "('abc',)", "('xyz xyz xyz',)", "('ABCdef',)", "('12345678',)", "('aaaaaaaaaaaa',)"],
mutants=[("(i + 1) % 3 == 0", "i % 3 == 0"), ("c.upper()", "c.swapcase()")]))

P.append(dict(id="easy_007", entry="count_words_starting_with", prompt='''def count_words_starting_with(sentence: str, letter: str) -> int:
    """Count the whitespace-separated words of sentence that start with letter, ignoring case.
    letter is a single character.
    >>> count_words_starting_with("Big brown Bears bite", "b")
    4
    >>> count_words_starting_with("apple banana", "c")
    0
    """
''', solution='''    letter = letter.lower()
    return sum(1 for w in sentence.split() if w[0].lower() == letter)
''', tests=["('Big brown Bears bite', 'b')", "('apple banana', 'c')", "('', 'a')", "('Ant ant ANT aunt', 'A')", "('xylophone', 'x')",
            "('a b c a b c', 'c')", "('  spaced   out  sentence ', 's')", "('Zebra zoo', 'z')"],
mutants=[("w[0].lower() == letter", "w[0] == letter"), ("letter = letter.lower()", "letter = letter.upper()")]))

P.append(dict(id="easy_010", entry="round_to_five", prompt='''def round_to_five(n: int) -> int:
    """Round the integer n to the nearest multiple of 5. Exact halves (remainder 2.5 cannot occur), so:
    a remainder of 0, 1 or 2 rounds down, a remainder of 3 or 4 rounds up (remainder = n mod 5, Python semantics).
    >>> round_to_five(12)
    10
    >>> round_to_five(13)
    15
    >>> round_to_five(-3)
    -5
    """
''', solution='''    r = n % 5
    return n - r if r <= 2 else n + (5 - r)
''', tests=["(12,)", "(13,)", "(-3,)", "(0,)", "(5,)", "(7,)", "(8,)", "(-1,)", "(-7,)", "(1002,)"],
mutants=[("r <= 2", "r < 2"), ("n + (5 - r)", "n + r")]))

P.append(dict(id="easy_011", entry="initials", prompt='''def initials(name: str) -> str:
    """Return the initials of a full name: the first letter of every word in upper case, each followed by a dot.
    >>> initials("ada king lovelace")
    'A.K.L.'
    >>> initials("  grace   hopper ")
    'G.H.'
    """
''', solution='''    return "".join(w[0].upper() + "." for w in name.split())
''', tests=["('ada king lovelace',)", "('  grace   hopper ',)", "('',)", "('alan',)", "('Edsger W Dijkstra',)", "('mary-jane watson',)", "('x y z',)"],
mutants=[("w[0].upper() + \".\"", "w[0].upper()"), ("name.split()", "name.split(' ')")]))

P.append(dict(id="easy_012", entry="negatives_after_first_zero", prompt='''from typing import List


def negatives_after_first_zero(nums: List[int]) -> int:
    """Count the negative numbers that appear after the first 0 in nums. If there is no 0, return 0.
    >>> negatives_after_first_zero([-1, 0, -2, 3, -4])
    2
    >>> negatives_after_first_zero([-1, -2])
    0
    """
''', solution='''    if 0 not in nums:
        return 0
    start = nums.index(0)
    return sum(1 for x in nums[start + 1:] if x < 0)
''', tests=["([-1, 0, -2, 3, -4],)", "([-1, -2],)", "([],)", "([0],)", "([0, -1, 0, -1],)", "([5, 0, 1, 2],)", "([-9, -9, 0],)", "([0, -5, -5, -5],)"],
mutants=[("nums[start + 1:]", "nums"), ("x < 0", "x <= 0")]))

P.append(dict(id="easy_014", entry="digital_root", prompt='''def digital_root(n: int) -> int:
    """Repeatedly replace the non-negative integer n by the sum of its decimal digits until a single digit remains,
    and return that digit.
    >>> digital_root(9875)
    2
    >>> digital_root(0)
    0
    """
''', solution='''    while n >= 10:
        n = sum(int(c) for c in str(n))
    return n
''', tests=["(9875,)", "(0,)", "(5,)", "(10,)", "(99,)", "(123456789,)", "(1000000,)", "(38,)"],
mutants=[("while n >= 10:", "if n >= 10:"), ("n >= 10", "n > 10")]))

P.append(dict(id="easy_015", entry="words_of_length", prompt='''from typing import List


def words_of_length(words: List[str], k: int) -> List[str]:
    """Return the words whose length is exactly k, in their original order (duplicates kept).
    >>> words_of_length(["cat", "horse", "dog", "ox", "cat"], 3)
    ['cat', 'dog', 'cat']
    """
''', solution='''    return [w for w in words if len(w) == k]
''', tests=["(['cat', 'horse', 'dog', 'ox', 'cat'], 3)", "([], 2)", "(['a', 'bb', 'ccc'], 4)", "(['', 'a', ''], 0)", "(['xy', 'yx', 'xyz'], 2)", "(['same'], 4)"],
mutants=[("len(w) == k", "len(w) >= k"), ("[w for w in words if len(w) == k]", "sorted(w for w in words if len(w) == k)")]))

P.append(dict(id="easy_018", entry="headline_case", prompt='''def headline_case(s: str) -> str:
    """Capitalize the first letter of each word and lower-case the rest of it, except for the small words
    "a", "an", "the", "of", "and", which stay fully lower case unless they are the first word.
    Words are separated by single spaces.
    >>> headline_case("the lord OF the rings")
    'The Lord of the Rings'
    """
''', solution='''    small = {"a", "an", "the", "of", "and"}
    out = []
    for i, w in enumerate(s.split(" ")):
        lw = w.lower()
        out.append(lw if i > 0 and lw in small else lw[:1].upper() + lw[1:])
    return " ".join(out)
''', tests=["('the lord OF the rings',)", "('a tale of two cities',)", "('',)", "('and',)", "('war AND peace',)", "('an apple a day',)", "('HELLO world',)"],
mutants=[("i > 0 and lw in small", "lw in small"), ("lw[:1].upper() + lw[1:]", "w[:1].upper() + w[1:]")]))

P.append(dict(id="easy_019", entry="max_step", prompt='''from typing import List


def max_step(nums: List[int]) -> int:
    """Return the largest absolute difference between two consecutive elements of nums (0 if fewer than 2 elements).
    >>> max_step([1, 4, 2, 10])
    8
    >>> max_step([3])
    0
    """
''', solution='''    return max((abs(b - a) for a, b in zip(nums, nums[1:])), default=0)
''', tests=["([1, 4, 2, 10],)", "([3],)", "([],)", "([10, 1],)", "([-5, 5, -5],)", "([2, 2, 2],)", "([1, 100, 99, 1000, 0],)"],
mutants=[("abs(b - a)", "b - a"), ("default=0", "default=-1")]))

P.append(dict(id="easy_025", entry="chunks", prompt='''from typing import List


def chunks(s: str, k: int) -> List[str]:
    """Split s into consecutive pieces of length k (k >= 1); the last piece may be shorter.
    >>> chunks("abcdefg", 3)
    ['abc', 'def', 'g']
    >>> chunks("", 2)
    []
    """
''', solution='''    return [s[i:i + k] for i in range(0, len(s), k)]
''', tests=["('abcdefg', 3)", "('', 2)", "('abc', 1)", "('abc', 3)", "('abc', 10)", "('abcdef', 2)", "('hello world', 4)"],
mutants=[("range(0, len(s), k)", "range(0, len(s) - k + 1, k)"), ("s[i:i + k]", "s[i:i + k - 1]")]))
