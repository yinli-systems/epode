import re
def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0: return None
    j = i + 7; depth = 1; k = j
    while k < len(s) and depth:
        c = s[k]
        depth += (c == "{") - (c == "}"); k += 1
    return s[j:k - 1] if depth == 0 else None
def norm_ans(a):
    a = a.strip().replace("\\!", "").replace("\\,", "").replace(" ", "").replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a); a = a.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(",", "")
    a = a.rstrip(".")
    return a
def same(a, b):
    if a is None or b is None: return False
    na, nb = norm_ans(a), norm_ans(b)
    if na == nb: return True
    try: return abs(float(na) - float(nb)) < 1e-9 * max(1, abs(float(nb)))
    except Exception: return False
