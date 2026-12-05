# Epode-bench pilot math scoring (2026-12-05). Takes the LAST "The answer is ..." phrase of the response (the few-shot
# format teaches it), compares exactly with the gold: Fraction for numbers, element-wise for ordered results, as sets for
# solution sets. No phrase -> wrong (counted separately in the log as no_answer). Every response is appended to PILOT_LOG.
import json
import os
import re
from fractions import Fraction

_ANS = re.compile(r"answer is\s*:?\s*(.+)", re.I)


def _num(s):
    s = s.strip().strip('$').strip()
    s = s.replace('\u2212', '-').replace(' ', '')
    m = re.fullmatch(r"\\d?frac\{(-?\d+)\}\{(-?\d+)\}", s) or re.fullmatch(r"-\\d?frac\{(\d+)\}\{(\d+)\}", s)
    if m:
        v = Fraction(int(m.group(1)), int(m.group(2)))
        return -v if s.startswith('-\\') else v
    s = s.replace(',', '') if re.fullmatch(r"-?\d{1,3}(,\d{3})+", s) else s
    return Fraction(s)


def _items(s):
    s = s.strip()
    if s in ('{}', '\\{\\}', '\u2205', 'none', 'no solution', '[]', '()'):
        return []
    s = s.strip('()[]{}').replace('\\{', '').replace('\\}', '')
    return [_num(x) for x in s.split(',') if x.strip()]


def _clean(raw):
    raw = raw.strip().split('\n')[0].strip()
    raw = re.sub(r"\\boxed\{(.*)\}", r"\1", raw)
    raw = re.sub(r"[.\u3002]\s*$", "", raw).strip()
    if '=' in raw:  # an equality chain counts by its final right-hand side (same rule as the bench's own grader)
        raw = raw.rsplit('=', 1)[1].strip()
    return raw


def _equal(raw, kind, gold):
    try:
        if kind in ('integer', 'rational'):
            return _num(raw) == Fraction(gold)
        if kind == 'ordered_list':
            return _items(raw) == [Fraction(g) for g in gold]
        if kind == 'unordered_set':
            if raw.lower().startswith('no ') or raw.lower() in ('none', 'there is none'):
                got = []
            else:
                got = _items(raw)
            return sorted(set(got)) == sorted(set(Fraction(g) for g in gold)) and len(got) == len(set(got))
        if kind == 'expression':
            import sympy as sp
            return sp.simplify(sp.sympify(raw.replace('^', '**')) - sp.sympify(gold)) == 0
    except Exception:
        return False
    return False


def process_results(doc, results):
    resp = results[0]
    gold = json.loads(doc['gold'])  # stored as a JSON string: arrow cannot mix str and list columns
    ms = list(_ANS.finditer(resp))
    raw = _clean(ms[-1].group(1)) if ms else None
    ok = bool(raw is not None and _equal(raw, doc['kind'], gold))
    path = os.environ.get('PILOT_LOG')
    if path:
        with open(path, 'a') as f:
            f.write(json.dumps(dict(id=doc['id'], level=doc['level'], family=doc['family'], kind=doc['kind'], gold=gold,
                                    extracted=raw, correct=ok, resp=resp), ensure_ascii=False) + '\n')
    return {'exact': float(ok)}
