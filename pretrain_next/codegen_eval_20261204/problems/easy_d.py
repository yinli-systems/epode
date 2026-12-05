# EpodeCode easy 076-100 (2026-12-04). Original problems; format: see build_codegen.py.
P = []

P.append(dict(id="easy_076", entry="count_distinct_words", prompt='''def count_distinct_words(text: str) -> int:
    """Count the distinct words of text, ignoring case and ignoring the characters . , ! ? at the start or end of a
    word. Words are separated by whitespace; a token that becomes empty after stripping is not a word.
    >>> count_distinct_words("Go, go! GO? stop.")
    2
    """
''', solution='''    words = set()
    for tok in text.split():
        w = tok.strip(".,!?").lower()
        if w:
            words.add(w)
    return len(words)
''', tests=["('Go, go! GO? stop.',)", "('',)", "('... !!!',)", "('a b A B c',)", "('end. End, eNd!',)", "('one two three',)"],
mutants=[("tok.strip(\".,!?\").lower()", "tok.strip(\".,!?\")"), ("        if w:\n            words.add(w)", "        words.add(w)")]))

P.append(dict(id="easy_077", entry="invert_mapping", prompt='''from typing import Dict, List


def invert_mapping(d: Dict[str, int]) -> Dict[int, List[str]]:
    """Invert d: map each value to the sorted list of keys that have that value.
    >>> invert_mapping({"a": 1, "b": 2, "c": 1})
    {1: ['a', 'c'], 2: ['b']}
    """
''', solution='''    out = {}
    for k, v in d.items():
        out.setdefault(v, []).append(k)
    return {v: sorted(ks) for v, ks in out.items()}
''', tests=["({'a': 1, 'b': 2, 'c': 1},)", "({},)", "({'x': 0},)", "({'z': 5, 'y': 5, 'x': 5},)", "({'p': 1, 'q': 2, 'r': 3},)"],
mutants=[("{v: sorted(ks) for v, ks in out.items()}", "out"), ("out.setdefault(v, []).append(k)", "out[v] = [k]")]))

P.append(dict(id="easy_079", entry="digit_sums", prompt='''from typing import List


def digit_sums(nums: List[int]) -> List[int]:
    """Return the list of the digit sums of the numbers in nums (the sign is ignored).
    >>> digit_sums([12, -305, 0])
    [3, 8, 0]
    """
''', solution='''    return [sum(int(c) for c in str(abs(x))) for x in nums]
''', tests=["([12, -305, 0],)", "([],)", "([9, 99, 999],)", "([-1, -10, -100],)", "([123456789],)"],
mutants=[("str(abs(x))", "str(x).replace('-', '1')"), ("sum(int(c) for c in str(abs(x)))", "len(str(abs(x)))")]))

P.append(dict(id="easy_081", entry="remove_positions", prompt='''from typing import List


def remove_positions(s: str, positions: List[int]) -> str:
    """Return s without the characters at the given 0-based positions. Positions may repeat; positions outside
    the string are ignored.
    >>> remove_positions("abcdef", [0, 2, 2, 10])
    'bdef'
    """
''', solution='''    drop = set(positions)
    return "".join(c for i, c in enumerate(s) if i not in drop)
''', tests=["('abcdef', [0, 2, 2, 10])", "('', [0])", "('abc', [])", "('abc', [0, 1, 2])", "('hello', [-1, 4])", "('xyz', [1])"],
mutants=[("i not in drop", "i in drop"), ("enumerate(s)", "enumerate(s, start=1)")]))

P.append(dict(id="easy_082", entry="lengths_non_increasing", prompt='''from typing import List


def lengths_non_increasing(words: List[str]) -> bool:
    """Return True if every word is at most as long as the word before it.
    >>> lengths_non_increasing(["three", "two", "an", "a"])
    True
    >>> lengths_non_increasing(["ab", "abc"])
    False
    """
''', solution='''    return all(len(a) >= len(b) for a, b in zip(words, words[1:]))
''', tests=["(['three', 'two', 'an', 'a'],)", "(['ab', 'abc'],)", "([],)", "(['x'],)", "(['aa', 'bb', 'c'],)", "(['abc', 'ab', 'abcd'],)"],
mutants=[("len(a) >= len(b)", "len(a) > len(b)"), ("len(a) >= len(b)", "len(a) <= len(b)")]))

P.append(dict(id="easy_083", entry="count_shouted_words", prompt='''def count_shouted_words(sentence: str) -> int:
    """Count the whitespace-separated words that contain at least one letter and whose letters are all upper case
    (digits and punctuation inside the word are allowed).
    >>> count_shouted_words("STOP right NOW, OK? 42")
    3
    """
''', solution='''    return sum(1 for w in sentence.split() if any(c.isalpha() for c in w) and w == w.upper())
''', tests=["('STOP right NOW, OK? 42',)", "('',)", "('all lower case',)", "('A I O',)", "('Mixed CASE wOrd',)", "('R2D2 C3PO',)"],
mutants=[("any(c.isalpha() for c in w) and ", ""), ("w == w.upper()", "w[0].isupper()")]))

P.append(dict(id="easy_084", entry="expand_ranges", prompt='''from typing import List


def expand_ranges(spec: str) -> List[int]:
    """Expand a comma-separated list of integers and inclusive ranges "a-b" (a <= b, non-negative) into the full
    list of numbers, in the order given. An empty spec gives an empty list.
    >>> expand_ranges("1-3,7,10-11")
    [1, 2, 3, 7, 10, 11]
    """
''', solution='''    out = []
    if not spec:
        return out
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out
''', tests=["('1-3,7,10-11',)", "('',)", "('5',)", "('0-0',)", "('4-6,1-2',)", "('9,8,7',)", "('100-103',)"],
mutants=[("range(int(a), int(b) + 1)", "range(int(a), int(b))"), ("    if not spec:\n        return out\n", "")]))

P.append(dict(id="easy_085", entry="minutes_between", prompt='''def minutes_between(t1: str, t2: str) -> int:
    """t1 and t2 are times of the same day in 24-hour "HH:MM" format. Return the absolute number of minutes
    between them.
    >>> minutes_between("09:15", "11:00")
    105
    >>> minutes_between("23:59", "00:00")
    1439
    """
''', solution='''    def mins(t):
        h, m = t.split(":")
        return int(h) * 60 + int(m)
    return abs(mins(t2) - mins(t1))
''', tests=["('09:15', '11:00')", "('23:59', '00:00')", "('12:00', '12:00')", "('00:01', '00:00')", "('07:45', '19:30')"],
mutants=[("int(h) * 60 + int(m)", "int(h) * 100 + int(m)"), ("abs(mins(t2) - mins(t1))", "mins(t2) - mins(t1)")]))

P.append(dict(id="easy_087", entry="code_point_sum", prompt='''def code_point_sum(s: str) -> int:
    """Return the sum of the Unicode code points (ord values) of the characters of s.
    >>> code_point_sum("AB")
    131
    """
''', solution='''    return sum(ord(c) for c in s)
''', tests=["('AB',)", "('',)", "(' ',)", "('abc',)", "('Hello, World!',)", "('é',)"],
mutants=[("sum(ord(c) for c in s)", "sum(ord(c) for c in s.lower())"), ("sum(ord(c) for c in s)", "sum(ord(c) - 32 for c in s)")]))

P.append(dict(id="easy_089", entry="closest_to_zero", prompt='''from typing import List, Optional


def closest_to_zero(nums: List[int]) -> Optional[int]:
    """Return the value of nums closest to zero. If a positive and a negative value are equally close, return the
    positive one. Return None for an empty list.
    >>> closest_to_zero([7, -2, 4, 2])
    2
    >>> closest_to_zero([-3, 5])
    -3
    """
''', solution='''    if not nums:
        return None
    return min(nums, key=lambda x: (abs(x), -x))
''', tests=["([7, -2, 4, 2],)", "([-3, 5],)", "([],)", "([0, 1, -1],)", "([-5, -4],)", "([-2, 2],)", "([2, -2],)", "([10],)"],
mutants=[("(abs(x), -x)", "(abs(x), x)"), ("(abs(x), -x)", "abs(x)")]))

P.append(dict(id="easy_090", entry="capitalize_sentences", prompt='''def capitalize_sentences(text: str) -> str:
    """Upper-case the first character of text and every character that directly follows the two-character
    sequence ". " (a period and one space). Nothing else changes.
    >>> capitalize_sentences("hello. how are you. fine")
    'Hello. How are you. Fine'
    """
''', solution='''    chars = list(text)
    for i in range(len(chars)):
        if i == 0 or (i >= 2 and text[i - 2:i] == ". "):
            chars[i] = chars[i].upper()
    return "".join(chars)
''', tests=["('hello. how are you. fine',)", "('',)", "('a',)", "('already. Capital.',)", "('no period here',)", "('x.y. z',)", "('end. ',)"],
mutants=[("i == 0 or (i >= 2 and text[i - 2:i] == \". \")", "i >= 2 and text[i - 2:i] == \". \""), ("text[i - 2:i] == \". \"", "text[i - 1] == \" \"")]))

P.append(dict(id="easy_091", entry="count_long_runs", prompt='''def count_long_runs(s: str, k: int) -> int:
    """Count the maximal runs of one repeated character in s whose length is at least k (k >= 1).
    >>> count_long_runs("aaabbcdddd", 3)
    2
    """
''', solution='''    count = 0
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        if j - i >= k:
            count += 1
        i = j
    return count
''', tests=["('aaabbcdddd', 3)", "('', 1)", "('abc', 1)", "('abc', 2)", "('aabbaa', 2)", "('zzzzzz', 6)", "('zzzzzz', 7)", "('zzzzzz', 3)", "('aaaaaaab', 2)"],
mutants=[("j - i >= k", "j - i > k"), ("while j < len(s) and s[j] == s[i]:", "while j < len(s) and s[j] == s[i] and j - i < k:")]))

P.append(dict(id="easy_093", entry="pairs_to_dict", prompt='''from typing import Dict, List, Tuple


def pairs_to_dict(pairs: List[Tuple[str, int]]) -> Dict[str, int]:
    """Build a dict from (key, value) pairs; when a key appears several times, the values are added up.
    >>> pairs_to_dict([("a", 1), ("b", 2), ("a", 5)])
    {'a': 6, 'b': 2}
    """
''', solution='''    out = {}
    for k, v in pairs:
        out[k] = out.get(k, 0) + v
    return out
''', tests=["([('a', 1), ('b', 2), ('a', 5)],)", "([],)", "([('x', 0)],)", "([('k', -1), ('k', 1)],)", "([('a', 1), ('b', 1), ('c', 1)],)"],
mutants=[("out[k] = out.get(k, 0) + v", "out[k] = v"), ("out.get(k, 0) + v", "out.get(k, 0) + 1")]))

P.append(dict(id="easy_094", entry="trimmed", prompt='''from typing import List


def trimmed(nums: List[int], k: int) -> List[int]:
    """Sort nums, then drop its k smallest and k largest values and return what is left (sorted).
    If nothing is left, return an empty list. k >= 0.
    >>> trimmed([5, 1, 9, 3, 7], 1)
    [3, 5, 7]
    """
''', solution='''    s = sorted(nums)
    if 2 * k >= len(s):
        return []
    return s[k:len(s) - k]
''', tests=["([5, 1, 9, 3, 7], 1)", "([], 0)", "([1, 2, 3], 0)", "([1, 2, 3], 1)", "([1, 2], 1)", "([4, 4, 4, 1, 9], 2)", "([10, 20, 30, 40], 3)"],
mutants=[("s[k:len(s) - k]", "s[k:-k]"), ("s[k:len(s) - k]", "s[k + 1:len(s) - k]")]))

P.append(dict(id="easy_095", entry="word_lengths", prompt='''from typing import List


def word_lengths(sentence: str) -> List[int]:
    """Return the lengths of the whitespace-separated words of sentence, in order.
    >>> word_lengths("I like  green tea")
    [1, 4, 5, 3]
    """
''', solution='''    return [len(w) for w in sentence.split()]
''', tests=["('I like  green tea',)", "('',)", "('   ',)", "('word',)", "('a bb ccc dddd',)"],
mutants=[("sentence.split()", "sentence.split(' ')"), ("[len(w) for w in sentence.split()]", "sorted(len(w) for w in sentence.split())")]))

P.append(dict(id="easy_096", entry="diagonals_sum", prompt='''from typing import List


def diagonals_sum(m: List[List[int]]) -> int:
    """Return the sum of the main diagonal and the anti-diagonal of the square matrix m; when the size is odd,
    the centre element is counted only once.
    >>> diagonals_sum([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    25
    """
''', solution='''    n = len(m)
    total = 0
    for i in range(n):
        total += m[i][i]
        if i != n - 1 - i:
            total += m[i][n - 1 - i]
    return total
''', tests=["([[1, 2, 3], [4, 5, 6], [7, 8, 9]],)", "([],)", "([[5]],)", "([[1, 2], [3, 4]],)", "([[1, 0, 0, 2], [0, 3, 4, 0], [0, 5, 6, 0], [7, 0, 0, 8]],)", "([[1, 2, 3], [4, 5, 6], [7, 8, 10]],)", "([[2, 9], [1, 5]],)"],
mutants=[("        if i != n - 1 - i:\n            total += m[i][n - 1 - i]", "        total += m[i][n - 1 - i]"), ("m[i][n - 1 - i]", "m[n - 1 - i][n - 1 - i]")]))

P.append(dict(id="easy_097", entry="transpose", prompt='''from typing import List


def transpose(matrix: List[List[int]]) -> List[List[int]]:
    """Return the transpose of a rectangular matrix (rows become columns). An empty matrix stays empty.
    >>> transpose([[1, 2, 3], [4, 5, 6]])
    [[1, 4], [2, 5], [3, 6]]
    """
''', solution='''    if not matrix:
        return []
    return [[row[j] for row in matrix] for j in range(len(matrix[0]))]
''', tests=["([[1, 2, 3], [4, 5, 6]],)", "([],)", "([[7]],)", "([[1], [2], [3]],)", "([[1, 2]],)", "([[1, 2], [3, 4]],)"],
mutants=[("range(len(matrix[0]))", "range(len(matrix))"), ("[[row[j] for row in matrix] for j in range(len(matrix[0]))]", "[list(row) for row in matrix]")]))

P.append(dict(id="easy_098", entry="is_hex_color", prompt='''def is_hex_color(s: str) -> bool:
    """Return True if s is "#" followed by exactly 3 or exactly 6 hexadecimal digits (0-9, a-f, A-F).
    >>> is_hex_color("#1aF")
    True
    >>> is_hex_color("#12345g")
    False
    """
''', solution='''    if not s.startswith("#") or len(s) not in (4, 7):
        return False
    return all(c in "0123456789abcdefABCDEF" for c in s[1:])
''', tests=["('#1aF',)", "('#12345g',)", "('',)", "('#',)", "('123456',)", "('#abcdef',)", "('#ABCDEF0',)", "('#12',)", "('#00ff00',)", "('##12345',)"],
mutants=[("len(s) not in (4, 7)", "len(s) < 4"), ("\"0123456789abcdefABCDEF\"", "\"0123456789abcdef\"")]))

P.append(dict(id="easy_099", entry="count_peaks", prompt='''from typing import List


def count_peaks(nums: List[int]) -> int:
    """Count the elements that are strictly greater than both of their neighbours. The first and last elements
    are never peaks.
    >>> count_peaks([1, 3, 2, 4, 1, 1])
    2
    """
''', solution='''    return sum(1 for i in range(1, len(nums) - 1) if nums[i - 1] < nums[i] > nums[i + 1])
''', tests=["([1, 3, 2, 4, 1, 1],)", "([],)", "([5],)", "([1, 2],)", "([3, 1, 3],)", "([1, 2, 2, 1],)", "([0, 5, 0, 5, 0],)", "([5, 1, 2],)", "([9, 3, 4, 1],)"],
mutants=[("nums[i - 1] < nums[i] > nums[i + 1]", "nums[i - 1] <= nums[i] >= nums[i + 1]"), ("range(1, len(nums) - 1)", "range(0, len(nums) - 1)")]))

