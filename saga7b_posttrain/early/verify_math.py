"""Post-verification of math_worked samples from distill_gen2_en.py (2026-11-26): the teacher's last \\boxed answer is compared
with the gold by symbolic equivalence (Math-Verify 0.9, /opt/vllm-venv) instead of string equality, which rejected equivalent forms
(x = \\frac{2}{3} vs \\frac{2}{3}, \\text{C} vs (C), \\pi vs π, intervals). Multiple-choice golds compare the option letter.
Works on kept files (task math_worked) and on .drops files (why == 'wrong'/'nobox' are re-checked; nothing else is touched).
usage: verify_math.py IN OUT [--drops]     prints VERIFY_MATH {total, kept, by_src, examples of failures}"""
import json, re, sys
from collections import Counter, defaultdict
from math_verify import parse, verify
IN, OUT = sys.argv[1], sys.argv[2]; DROPS = '--drops' in sys.argv


def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d: d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1]


LET = re.compile(r'^\s*(?:\\text(?:bf)?\{)?\s*\(?\s*([A-E])\s*\)?\s*\}?(?:[\s\\:.,)]|$)')


def letter(g):
    g = g.replace('\\textbf{', '').replace('\\text{', '').replace('\\mathrm{', '').replace('}', ' ').strip()
    m = LET.match(g)
    return m.group(1) if m else None


def strip_lhs(g):
    return re.sub(r'^\s*[a-zA-Z](?:_\{?\w+\}?)?\s*=\s*(?!=)', '', g.strip())


def same(gold, pred):
    if pred is None: return False
    lg = letter(gold)
    if lg: return letter(pred) == lg
    g, p = strip_lhs(gold).replace('π', '\\pi'), strip_lhs(pred).replace('π', '\\pi')
    if g.replace(' ', '') == p.replace(' ', ''): return True
    try: return bool(verify(parse(f'${g}$'), parse(f'${p}$')))
    except Exception: return False


n = k = 0; by = defaultdict(lambda: [0, 0]); fails = []
with open(OUT, 'w') as fo:
    for l in open(IN):
        r = json.loads(l)
        if r.get('task') != 'math_worked': (None if DROPS else fo.write(l)); continue
        if DROPS and r.get('why') not in ('wrong', 'nobox'): continue
        t = r['text'] if DROPS else r['response']
        n += 1; src = r.get('src') or 'drop'; by[src][0] += 1
        if same(r['gold'], boxed(t.split('</think>')[-1])):
            k += 1; by[src][1] += 1; fo.write(l)
        elif len(fails) < 12: fails.append((r['gold'][:50], (boxed(t) or 'NO BOX')[:50]))
print('VERIFY_MATH', json.dumps(dict(total=n, kept=k, kept_pct=round(100 * k / max(1, n), 1),
                                     by_src={s: f'{v[1]}/{v[0]}' for s, v in by.items()}, fail_examples=fails), ensure_ascii=False), flush=True)
