import re
_DEBRIS = re.compile(r"^\s*\\(newcommand|renewcommand|def|newtheorem|usepackage|providecommand|DeclareMathOperator|newenvironment|let|setlength|makeatletter|makeatother|catcode)\b", re.M)
def tex_ratio(t):
    n = len(t) or 1
    return sum(t.count(c) for c in "\\$^_{}&") / n
def debris_lines(t, head=4000):
    return len(_DEBRIS.findall(t[:head]))
def bib_frac(t):
    return len(re.findall(r"\\bibitem", t)) * 150 / (len(t) or 1)
def trunc_end(t):
    tail = t[-300:].rstrip()
    return False
