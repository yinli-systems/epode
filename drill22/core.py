"""drill22: training drills and independent probes whose answers are computed, never written by a model (2026-11-13).

Why: the item-level audits of the averaged step-16500 model show three failures that are about USING knowledge, not
missing it: (1) the answer depends on the option's position (ten-option questions, Moral Scenarios), (2) relations and
conditions are lost over several steps (weeks taken as days, a discount applied to every item, "fewer than" inverted,
the property attached to the wrong person), (3) code and formal statements are not executed in the head
(['Hi!'] * 4, n**m functions, "some S are W").

Rules of this package
  * every answer comes from a program (arithmetic, enumeration, a truth table, running the Python snippet); each family
    also returns the answers of the typical WRONG readings, used as distractors and checked to differ from the answer
  * no public benchmark item is used or paraphrased; the scenarios are our own. The pod-side build still runs the
    13-token decontamination of data19.py
  * the families are split: TRAIN families go into the mix, PROBE families are never trained on and have different
    scenarios and wording, so a probe score measures transfer, not memory of a template
  * layouts are the ones the model meets in evaluation: GSM8K native ("Question / Answer ... #### N"), GSM8K
    step-by-step ("Q / A ... The answer is N."), plain "Question / Answer", and lettered multiple choice with 4, 5 or 10
    options where every letter is equally likely to be the key and the same item is re-shuffled on every pass
"""
import math, random
from fractions import Fraction

FAMS = {}          # name -> (area, split, fn)
NAMES = ('Amara Ben Carla Dmitri Elena Farid Grace Hiro Ines Jonas Kavya Leo Mina Nikhil Olga Pablo Quinn Rosa Samir Tessa '
         'Uma Viktor Wen Ximena Yusuf Zara Anders Bianca Cyrus Dalia Emil Freya Gustavo Hana Idris Jolene Kofi Lucia Mateo Noor').split()
L10 = 'ABCDEFGHIJ'


def fam(area, split='train'):
    def deco(fn):
        FAMS[fn.__name__] = (area, split, fn); return fn
    return deco


def names(rng, k):
    return rng.sample(NAMES, k)


def money(x):
    x = Fraction(x)
    return f'${int(x):,}' if x.denominator == 1 else f'${float(x):,.2f}'


def num(x):
    x = Fraction(x) if not isinstance(x, (int, Fraction)) else x
    if isinstance(x, int) or x.denominator == 1: return f'{int(x)}'
    return f'{x.numerator}/{x.denominator}'


def with_unit(value, unit):
    """'7 dozen', '1 card' (not '1 cards'), '3 scarves'."""
    if not unit: return value
    if value == '1' and unit.endswith('s'): unit = unit[:-3] + 'f' if unit.endswith('ves') else unit[:-1]
    return f'{value} {unit}'


def item(q, steps, a, wrong=(), kind='num', unit=''):
    """q question; steps list of sentences; a the answer as a string; wrong the answers of typical wrong readings."""
    a = str(a); wrong = [str(w) for w in wrong if str(w) != a]
    if kind == 'num' and '/' not in a: wrong = [w for w in wrong if '/' not in w and not w.startswith('-') and w != '0']   # whole-number answer: whole-number options
    return dict(q=q.strip(), steps=[s.strip() for s in steps], a=a, wrong=list(dict.fromkeys(wrong)), kind=kind, unit=unit)


def near_misses(v, taken, need, fmt, rng):
    """`need` more wrong values near v (a Fraction), written with fmt, none of them in `taken`."""
    out = []; seen = set(taken); tries = 0; whole = v.denominator == 1
    while len(out) < need and tries < 3000:
        tries += 1
        c = rng.choice([v + rng.randint(1, 9), v - rng.randint(1, 9), v * 2, v / 2, v * 10, v + 10 * rng.randint(1, 6), v - 10 * rng.randint(1, 6),
                        v * rng.choice([3, 4, 5]), v + 100 * rng.randint(1, 3), v * Fraction(rng.choice([3, 5, 6, 7, 9]), rng.choice([2, 4, 5, 10]))])
        if c <= 1 or (whole and c.denominator != 1) or (c * 100).denominator != 1: continue
        t = fmt(c)
        if t not in seen: seen.add(t); out.append(t)
    return out if len(out) == need else None


def as_mc(it, k, rng):
    """Lettered question with k options, key uniform over the letters. None when there are not enough distinct options."""
    wrong = list(it['wrong'])
    if len(wrong) < k - 1:
        if it['kind'] == 'num' and '/' not in it['a']: v, fmt = Fraction(it['a'].replace(',', '')), num
        elif it['a'].startswith('$'): v, fmt = Fraction(it['a'][1:].replace(',', '')), money
        else: return None
        more = near_misses(v, [it['a']] + wrong, k - 1 - len(wrong), fmt, rng)
        if more is None: return None
        wrong += more
    wrong = rng.sample(wrong, k - 1) if len(wrong) > k - 1 else wrong
    key = rng.randrange(k); opts = wrong[:]; rng.shuffle(opts); opts.insert(key, it['a'])
    u = it['unit'] if it['unit'] and it['kind'] == 'num' else ''
    body = '\n'.join(f'{L10[i]}. {with_unit(o, u)}' for i, o in enumerate(opts))
    return f"Question: {it['q']}\n{body}\nAnswer: {L10[key]}", L10[key]


def render(it, layout, rng):
    """One training document body for the item in the given layout (None if the layout does not apply)."""
    if layout == 'native' and it['kind'] == 'num' and it['steps']:
        return f"Question: {it['q']}\nAnswer: " + '\n'.join(it['steps']) + f"\n#### {it['a'].replace(',', '')}"
    if layout == 'cot' and it['steps']:
        end = it['a'] if it['kind'] == 'num' else it['a'].rstrip('.')
        return f"Q: {it['q']}\nA: " + ' '.join(it['steps']) + f" The answer is {end}."
    if layout == 'qa':
        return f"Question: {it['q']}\nAnswer: {with_unit(it['a'], it['unit'] if it['kind'] == 'num' else '')}"
    if layout == 'mcall':                                   # every wrong reading the family supplies, 2 to 10 options
        r = as_mc(it, min(10, 1 + len(it['wrong'])) if it['wrong'] else 4, rng)
        return r[0] if r else None
    if layout in ('mc4', 'mc5', 'mc10'):
        r = as_mc(it, int(layout[2:]), rng)
        return r[0] if r else None
    return None


def check(it):
    assert it['a'] and it['q'] and it['a'] not in it['wrong'], it
    assert len(set(it['wrong'])) == len(it['wrong']), it
    if it['kind'] == 'num': Fraction(it['a'].replace(',', ''))
    return it
