# EpodeCode medium replacements (2026-12-05): these ids replace problems retired after the HumanEval/MBPP decon review
# (record: problems_retired/retired_20261205.txt). Original specifications; format: see build_codegen.py.
P = []

P.append(dict(id="medium_006", entry="min_insertions_double_close", prompt='''def min_insertions_double_close(s: str) -> int:
    """s contains only '(' and ')'. Here every '(' must be closed by two consecutive ')' characters that come after it
    ("())" is balanced, "()" and ")()" are not), and pairs nest as usual. Return the fewest '(' or ')' characters that
    must be inserted anywhere to make s balanced.
    >>> min_insertions_double_close("(()))")
    1
    >>> min_insertions_double_close("())")
    0
    >>> min_insertions_double_close("))())(")
    3
    """
''', solution='''    res = right = 0
    for ch in s:
        if ch == "(":
            if right % 2:
                right -= 1; res += 1
            right += 2
        else:
            right -= 1
            if right < 0:
                right += 2; res += 1
    return res + right
''', tests=["('(()))',)", "('())',)", "('))())(',)", "('',)", "('((((((',)", "(')))))))',)", "('()))((',)", "('(()))(()))()())))',)", "('()',)", "(')',)", "('(()()))',)"],
mutants=[("            if right % 2:\n                right -= 1; res += 1\n", ""), ("right += 2; res += 1", "right += 1; res += 1"), ("return res + right", "return res + right // 2")]))

P.append(dict(id="medium_008", entry="parse_time_of_day", prompt='''from typing import Optional


def parse_time_of_day(s: str) -> Optional[int]:
    """Parse a time of day and return the minutes after midnight, or None if s is not one of these forms (case and
    surrounding spaces do not matter):
      "noon" (720) or "midnight" (0);
      24-hour "H:MM" or "HH:MM" with hours 0-23 and minutes 00-59;
      12-hour "H" or "H:MM" (hours 1-12, one or two digits) followed directly or after one space by "am" or "pm";
      12am is midnight and 12pm is noon.
    >>> parse_time_of_day("7:05 pm")
    1145
    >>> parse_time_of_day("noon")
    720
    >>> parse_time_of_day("24:00") is None
    True
    """
''', solution='''    import re
    t = s.strip().lower()
    if t == "noon":
        return 720
    if t == "midnight":
        return 0
    m = re.fullmatch(r"(\\d{1,2}):(\\d{2})", t)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        return h * 60 + mi if h < 24 and mi < 60 else None
    m = re.fullmatch(r"(\\d{1,2})(?::(\\d{2}))? ?([ap]m)", t)
    if m:
        h = int(m.group(1)); mi = int(m.group(2) or 0)
        if not 1 <= h <= 12 or mi >= 60:
            return None
        return (h % 12 + (12 if m.group(3) == "pm" else 0)) * 60 + mi
    return None
''', tests=["('7:05 pm',)", "('noon',)", "('24:00',)", "('12am',)", "('12pm',)", "('12:15PM',)", "('0:00',)", "('23:59',)", "(' Midnight ',)", "('13pm',)", "('7:5',)",
            "('7 :05pm',)", "('007:00',)", "('9:60',)", "('11:59 am',)", "('1 pm',)", "('1  pm',)", "('0am',)", "('',)"],
mutants=[("return (h % 12 + (12 if m.group(3) == \"pm\" else 0)) * 60 + mi", "return (h + (12 if m.group(3) == \"pm\" else 0)) * 60 + mi"),
         ("(?::(\\d{2}))? ?([ap]m)", "(?::(\\d{2}))?([ap]m)"), ("return h * 60 + mi if h < 24 and mi < 60 else None", "return h * 60 + mi if h <= 24 and mi < 60 else None")]))

P.append(dict(id="medium_009", entry="spell_clock", prompt='''def spell_clock(h: int, m: int) -> str:
    """Say the time h:m (0 <= h <= 23, 0 <= m <= 59) the way a speaker of British English reads a 12-hour clock.
    Hours are words one to twelve (0 and 12 are "twelve"). With m == 0: "<hour> o'clock". With m == 15, 30, 45: "quarter
    past <hour>", "half past <hour>", "quarter to <next hour>". Otherwise for m < 30: "<amount> past <hour>", and for
    m > 30: "<amount> to <next hour>" with amount = 60 - m. The amount is a number word ("one" ... "twenty", then
    "twenty-one" ... "twenty-nine"); for amounts that are not multiples of five add " minute" (for one) or " minutes".
    >>> spell_clock(7, 0)
    "seven o'clock"
    >>> spell_clock(13, 25)
    'twenty-five past one'
    >>> spell_clock(23, 58)
    'two minutes to twelve'
    """
''', solution='''    W = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
         "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
    def num(k):
        return W[k] if k <= 20 else "twenty-" + W[k - 20]
    def hour(x):
        return W[(x % 12) or 12]
    def amount(k):
        return num(k) if k % 5 == 0 else num(k) + (" minute" if k == 1 else " minutes")
    if m == 0:
        return hour(h) + " o'clock"
    if m == 15:
        return "quarter past " + hour(h)
    if m == 30:
        return "half past " + hour(h)
    if m == 45:
        return "quarter to " + hour(h + 1)
    if m < 30:
        return amount(m) + " past " + hour(h)
    return amount(60 - m) + " to " + hour(h + 1)
''', tests=["(7, 0)", "(13, 25)", "(23, 58)", "(0, 0)", "(12, 1)", "(11, 45)", "(9, 15)", "(9, 30)", "(18, 7)", "(18, 53)", "(23, 59)", "(0, 31)", "(5, 40)", "(12, 21)", "(22, 34)"],
mutants=[("return amount(60 - m) + \" to \" + hour(h + 1)", "return amount(60 - m) + \" to \" + hour(h)"), ("(\" minute\" if k == 1 else \" minutes\")", "(\" minute\" if k == 0 else \" minutes\")"),
         ("return W[(x % 12) or 12]", "return W[x % 12]"), ("return W[k] if k <= 20 else \"twenty-\" + W[k - 20]", "return W[k] if k <= 20 else \"twenty \" + W[k - 20]")]))

P.append(dict(id="medium_015", entry="max_product_subarray", prompt='''from typing import List


def max_product_subarray(nums: List[int]) -> int:
    """Return the largest product of a non-empty contiguous subarray of the non-empty list of integers nums.
    >>> max_product_subarray([2, 3, -2, 4])
    6
    >>> max_product_subarray([-2, 0, -1])
    0
    """
''', solution='''    best = hi = lo = nums[0]
    for x in nums[1:]:
        cands = (x, hi * x, lo * x)
        hi, lo = max(cands), min(cands)
        best = max(best, hi)
    return best
''', tests=["([2, 3, -2, 4],)", "([-2, 0, -1],)", "([-2],)", "([-2, 3, -4],)", "([0, 2],)", "([-1, -2, -3],)", "([2, -5, -2, -4, 3],)", "([1, 0, -1, 2, 3, -5, -2],)", "([-3, -1, -1],)"],
mutants=[("hi, lo = max(cands), min(cands)", "hi, lo = max(cands), max(cands)"), ("cands = (x, hi * x, lo * x)", "cands = (hi * x, lo * x)"), ("best = max(best, hi)", "best = hi")]))

P.append(dict(id="medium_020", entry="valid_isbn10", prompt='''def valid_isbn10(s: str) -> bool:
    """Check an ISBN-10. Hyphens may appear anywhere and are ignored; what remains must be nine digits 0-9 followed by a
    digit or an upper-case 'X' (meaning 10). It is valid if 10*d1 + 9*d2 + ... + 2*d9 + 1*d10 is divisible by 11.
    >>> valid_isbn10("3-598-21508-8")
    True
    >>> valid_isbn10("3-598-21508-9")
    False
    >>> valid_isbn10("3-598-21507-X")
    True
    """
''', solution='''    t = s.replace("-", "")
    if len(t) != 10 or not all(c in "0123456789" for c in t[:9]) or not (t[9] in "0123456789" or t[9] == "X"):
        return False
    total = sum((10 - i) * int(c) for i, c in enumerate(t[:9])) + (10 if t[9] == "X" else int(t[9]))
    return total % 11 == 0
''', tests=["('3-598-21508-8',)", "('3-598-21508-9',)", "('3-598-21507-X',)", "('',)", "('359821507X',)", "('359821507x',)", "('3-598-2X507-9',)", "('3598215088',)",
            "('3-598-21508-88',)", "('0-306-40615-2',)", "('3-598-P1581-X',)", "('3-598-21508',)", "('X-598-21507-3',)", "('3598215O88',)"],
mutants=[("return total % 11 == 0", "return total % 10 == 0"), ("(t[9] in \"0123456789\" or t[9] == \"X\")", "(t[9] in \"0123456789\" or t[9] in \"Xx\")"),
         ("(10 if t[9] == \"X\" else int(t[9]))", "(10 if t[9] == \"X\" else int(t[9]) + 1)")]))

P.append(dict(id="medium_066", entry="longest_wiggle", prompt='''from typing import List


def longest_wiggle(nums: List[int]) -> int:
    """Length of the longest subsequence (not necessarily contiguous) whose consecutive differences are non-zero and
    alternate in sign (the first difference may have either sign). One element counts as 1; an empty list gives 0.
    >>> longest_wiggle([1, 7, 4, 9, 2, 5])
    6
    >>> longest_wiggle([1, 17, 5, 10, 13, 15, 10, 5, 16, 8])
    7
    >>> longest_wiggle([1, 2, 3, 4, 5, 6, 7, 8, 9])
    2
    """
''', solution='''    if not nums:
        return 0
    up = down = 1
    for a, b in zip(nums, nums[1:]):
        if b > a:
            up = down + 1
        elif b < a:
            down = up + 1
    return max(up, down)
''', tests=["([1, 7, 4, 9, 2, 5],)", "([1, 17, 5, 10, 13, 15, 10, 5, 16, 8],)", "([1, 2, 3, 4, 5, 6, 7, 8, 9],)", "([],)", "([5],)", "([3, 3, 3],)", "([0, 0, 1],)", "([2, 1],)",
            "([1, 5, 4, 4, 3, 8, 7],)", "([9, 8, 7, 7, 6],)"],
mutants=[("up = down + 1", "up = up + 1"), ("return max(up, down)", "return up"), ("elif b < a:", "else:")]))

P.append(dict(id="medium_082", entry="dice_sum_ways", prompt='''def dice_sum_ways(dice: int, faces: int, target: int) -> int:
    """Count the ordered outcomes of rolling `dice` dice (1 <= dice <= 30), each showing 1..faces (faces <= 30), whose
    values add up to target (target <= 1000), modulo 1_000_000_007.
    >>> dice_sum_ways(1, 6, 3)
    1
    >>> dice_sum_ways(2, 6, 7)
    6
    """
''', solution='''    MOD = 10 ** 9 + 7
    dp = [1] + [0] * target
    for _ in range(dice):
        nd = [0] * (target + 1); run = 0
        for t in range(1, target + 1):
            run += dp[t - 1]
            if t - faces - 1 >= 0:
                run -= dp[t - faces - 1]
            run %= MOD
            nd[t] = run
        dp = nd
    return dp[target]
''', tests=["(1, 6, 3)", "(2, 6, 7)", "(30, 30, 500)", "(1, 2, 3)", "(3, 4, 3)", "(2, 5, 10)", "(10, 6, 35)", "(30, 30, 30)", "(30, 30, 900)", "(5, 1, 5)", "(4, 6, 0)"],
mutants=[("if t - faces - 1 >= 0:\n                run -= dp[t - faces - 1]", "if t - faces >= 0:\n                run -= dp[t - faces]"), ("run += dp[t - 1]", "run += dp[t]"), ("for _ in range(dice):", "for _ in range(dice - 1):")]))
