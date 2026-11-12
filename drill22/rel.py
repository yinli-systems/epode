"""Relation and entity tracking: who is which, after several statements that have to be combined. The answer is derived
by simulating the story (an order, a family tree, the places of objects, a table of attributes), never from a template
that names it. Statements come in a random order and in both directions ("A is taller than B" / "B is shorter than A" /
"B is not as tall as A"), so the direction has to be read, not guessed from the position of a name."""
from core import fam, item, names, NAMES

SCALES = [('tall', 'taller', 'shorter', 'tallest', 'shortest'), ('old', 'older', 'younger', 'oldest', 'youngest'), ('fast', 'faster', 'slower', 'fastest', 'slowest'),
          ('heavy', 'heavier', 'lighter', 'heaviest', 'lightest'), ('strong', 'stronger', 'weaker', 'strongest', 'weakest'),
          ('busy', 'busier', 'less busy', 'busiest', 'least busy'), ('experienced', 'more experienced', 'less experienced', 'most experienced', 'least experienced')]
ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth']


def others(rng, used, k=9):
    pool = [n for n in NAMES if n not in used]; return rng.sample(pool, k)


def chain_statements(rng, order, sc):
    """order[0] is the most. Adjacent comparisons, shuffled, each in one of three wordings."""
    st = []
    for hi, lo in zip(order, order[1:]):
        w = rng.randrange(3)
        st.append(f'{hi} is {sc[1]} than {lo}.' if w == 0 else f'{lo} is {sc[2]} than {hi}.' if w == 1 else f'{lo} is not as {sc[0]} as {hi}.')
    rng.shuffle(st); return st


@fam('rel')
def order_chain(rng):
    k = rng.randint(3, 8); ppl = names(rng, k); sc = rng.choice(SCALES); st = chain_statements(rng, ppl, sc)
    mode = rng.choice(['top', 'bottom', 'kth', 'pair'])
    line = f'From {sc[3]} to {sc[4]} the order is ' + ', '.join(ppl) + '.'
    if mode == 'top': q, a = f'Who is the {sc[3]}?', ppl[0]
    elif mode == 'bottom': q, a = f'Who is the {sc[4]}?', ppl[-1]
    elif mode == 'kth':
        i = rng.randint(1, k - 1); q, a = f'Who is the {ORD[i]} {sc[3]}?' if i else f'Who is the {sc[3]}?', ppl[i]
    else:
        i, j = sorted(rng.sample(range(k), 2)); x, y = (ppl[i], ppl[j]) if rng.random() < .5 else (ppl[j], ppl[i])
        hi = rng.random() < .5; q = f'Who is {sc[1] if hi else sc[2]}, {x} or {y}?'; a = ppl[i] if hi else ppl[j]
        return item(' '.join(st) + ' ' + q, [line], a, [ppl[j] if hi else ppl[i]], kind='text')
    return item(' '.join(st) + ' ' + q, [line], a, [p for p in ppl if p != a], kind='text')


@fam('rel')
def counts_with_inversions(rng):
    k = rng.randint(3, 6); ppl = names(rng, k); t = rng.choice(['stamps', 'points', 'badges', 'tickets', 'books', 'medals'])
    val = {ppl[0]: rng.randint(15, 40)}; st = [f'{ppl[0]} has {val[ppl[0]]} {t}.']; steps = []
    for p in ppl[1:]:
        ref = rng.choice(list(val)); d = rng.randint(2, 9); more = rng.random() < .5
        while not more and val[ref] - d < 1: d -= 1
        val[p] = val[ref] + d if more else val[ref] - d
        w = rng.randrange(3)
        if w == 0: st.append(f'{p} has {d} {"more" if more else "fewer"} {t} than {ref}.')
        elif w == 1: st.append(f'{ref} has {d} {"fewer" if more else "more"} {t} than {p}.')
        else: st.append(f'{ref}\'s total is {d} {"below" if more else "above"} {p}\'s.')
        steps.append(f'{p} has {val[ref]} {"+" if more else "-"} {d} = {val[p]}.')
    if len(set(val.values())) < k: return counts_with_inversions(rng)
    hi = rng.random() < .5; a = max(val, key=val.get) if hi else min(val, key=val.get)
    if rng.random() < .5:
        return item(' '.join(st) + f' Who has the {"most" if hi else "fewest"} {t}?', steps + [f'{a} has the {"most" if hi else "fewest"}.'], a,
                    [p for p in ppl if p != a], kind='text')
    p = ppl[-1]
    return item(' '.join(st) + f' How many {t} does {p} have?', steps, val[p], [v for v in val.values() if v != val[p]], unit=t)


@fam('rel')
def event_timeline(rng):
    ev = rng.sample(['the delivery arrived', 'the power went out', 'the meeting started', 'the alarm rang', 'the rain began', 'the shop opened',
                     'the bus left', 'the phone call came', 'the guests arrived', 'the printer jammed'], rng.randint(3, 5)); st = []
    for a, b in zip(ev, ev[1:]):
        w = rng.randrange(3); A, B = a[0].upper() + a[1:], b[0].upper() + b[1:]
        st.append(f'{A} before {b}.' if w == 0 else f'{B} after {a}.' if w == 1 else f'By the time {b}, {a.replace(" arrived", " had arrived").replace(" went ", " had gone ").replace(" started", " had started").replace(" rang", " had rung").replace(" began", " had begun").replace(" opened", " had opened").replace(" left", " had left").replace(" came", " had come").replace(" jammed", " had jammed")}.')
    rng.shuffle(st); i = rng.randrange(len(ev)); which = 'first' if i == 0 else 'last' if i == len(ev) - 1 else ORD[i]
    return item(' '.join(st) + f' Which of these happened {which}?', ['In order: ' + ', then '.join(ev) + '.'], ev[i],
                [e for e in ev if e != ev[i]], kind='text')


KIN = [  # (A to B, B to C) -> A to C, by A's gender (f, m)
    ('parent', 'parent', ('grandmother', 'grandfather')), ('sibling', 'parent', ('aunt', 'uncle')), ('child', 'sibling', ('niece', 'nephew')),
    ('child', 'child', ('granddaughter', 'grandson')), ('spouse', 'child', ('daughter-in-law', 'son-in-law')), ('parent', 'spouse', ('mother-in-law', 'father-in-law')),
    ('sibling', 'spouse', ('sister-in-law', 'brother-in-law')), ('parent', 'sibling', ('mother', 'father')), ('sibling', 'child', ('daughter', 'son')), ('spouse', 'parent', ('mother', 'father'))]
WORD = dict(parent=('mother', 'father'), sibling=('sister', 'brother'), child=('daughter', 'son'), spouse=('wife', 'husband'))
FEM = set('Amara Carla Elena Grace Ines Kavya Mina Olga Rosa Tessa Uma Wen Ximena Zara Bianca Dalia Freya Hana Jolene Lucia Noor'.split())
MAL = set('Ben Dmitri Farid Hiro Jonas Leo Nikhil Pablo Samir Viktor Yusuf Anders Cyrus Emil Gustavo Idris Kofi Mateo'.split())


@fam('rel')
def kinship_two_steps(rng):
    r1, r2, res = rng.choice(KIN)
    while True:
        a, b, c = names(rng, 3)
        if all(x in FEM or x in MAL for x in (a, b, c)) and (r1 != 'spouse' or (a in FEM) != (b in FEM)): break
    g = lambda x: 0 if x in FEM else 1
    s1 = rng.choice([f'{a} is {b}\'s {WORD[r1][g(a)]}.', f'{b}\'s {WORD[r1][g(a)]} is {a}.'])
    s2 = rng.choice([f'{b} is {c}\'s {WORD[r2][g(b)]}.', f'{c}\'s {WORD[r2][g(b)]} is {b}.'])
    st = [s1, s2]; rng.shuffle(st); ans = res[g(a)]
    allw = sorted({w for _, _, r in KIN for w in r} | {'cousin', 'sister', 'brother', 'wife', 'husband'})
    why = f'{a} is the {WORD[r1][g(a)]} of {b}, and {b} is the {WORD[r2][g(b)]} of {c}, so {a} is {c}\'s {ans}.'
    return item(' '.join(st) + f' What is {a} to {c}?', [why], f'{c}\'s {ans}', [f'{c}\'s {w}' for w in allw if w != ans and (w in FEMW) == (g(a) == 0)], kind='text')


FEMW = {'grandmother', 'aunt', 'niece', 'granddaughter', 'daughter-in-law', 'mother-in-law', 'sister-in-law', 'mother', 'daughter', 'sister', 'wife', 'cousin'}
PLACES = ['in the drawer', 'on the shelf', 'in the backpack', 'in the toolbox', 'on the kitchen table', 'in the glove box', 'in the coat pocket', 'on the windowsill',
          'in the cupboard', 'on the desk', 'on the hallway bench', 'on the top bunk', 'in the laundry basket', 'on the garage shelf']
OBJS = ['the key', 'the passport', 'the charger', 'the wallet', 'the notebook', 'the flashlight', 'the remote', 'the ticket']
bare = lambda p: p.split(' ', 1)[1]


@fam('rel')
def object_moves(rng):
    objs = rng.sample(OBJS, rng.randint(2, 3)); ppl = names(rng, 3); pl = rng.sample(PLACES, 10); loc = {}; hist = {o: [] for o in objs}; st = []
    for o in objs:
        loc[o] = pl.pop(); hist[o].append(loc[o]); st.append(f'{rng.choice(ppl)} put {o} {loc[o]}.')
    for _ in range(rng.randint(3, 5)):
        o = rng.choice(objs); new = pl.pop(); p = rng.choice(ppl)
        st.append(rng.choice([f'{p} moved {o} from {bare(loc[o])} to {bare(new)}.', f'Later {p} took {o} from {bare(loc[o])} and put it {new}.', f'{p} carried {o} over and left it {new}.']))
        loc[o] = new; hist[o].append(new)
    o = max(objs, key=lambda x: len(hist[x]))
    if len(hist[o]) >= 3 and rng.random() < .4:
        q = f'Where was {o} just before it was put {hist[o][-1]}?'; a = hist[o][-2]
    else: q = f'Where is {o} now?'; a = loc[o]
    used = [x for h in hist.values() for x in h]
    return item(' '.join(st) + ' ' + q, [f'{o[0].upper() + o[1:]} was, in turn: ' + ', then '.join(hist[o]) + '.'], a, [x for x in dict.fromkeys(used) if x != a] + [x for x in PLACES if x not in used], kind='text')


an = lambda w: ('an ' if w[0] in 'aeiou' else 'a ') + w
JOBS = ['nurse', 'welder', 'baker', 'pilot', 'tailor', 'surveyor', 'florist', 'plumber', 'editor', 'chemist', 'farmer', 'dentist']
CITIES = ['Lisbon', 'Nairobi', 'Osaka', 'Quito', 'Tallinn', 'Hanoi', 'Bergen', 'Tunis', 'Perth', 'Lima', 'Riga', 'Accra']
PETS = ['a parrot', 'a rabbit', 'a tortoise', 'a ferret', 'a goldfish', 'a beagle', 'a cat', 'a gecko', 'a hamster', 'a canary']


@fam('rel')
def attribute_table(rng):
    k = rng.randint(3, 4); ppl = names(rng, k); job = rng.sample(JOBS, k); city = rng.sample(CITIES, k); pet = rng.sample(PETS, k); st = []
    for i, p in enumerate(ppl):
        st.append(rng.choice([f'{p} is {an(job[i])}.', f'The {job[i]} is {p}.']))
        st.append(rng.choice([f'The {job[i]} lives in {city[i]}.', f'{p} lives in {city[i]}.', f'The person who lives in {city[i]} works as {an(job[i])}.']))
        st.append(rng.choice([f'{p} keeps {pet[i]}.', f'The person who lives in {city[i]} keeps {pet[i]}.', f'The {job[i]} keeps {pet[i]}.']))
    rng.shuffle(st); i = rng.randrange(k); m = rng.randrange(4)
    row = f'{ppl[i]}: {job[i]}, {city[i]}, {pet[i]}.'
    if m == 0: q, a, w = f'Which pet does the person who lives in {city[i]} keep?', pet[i], [x for x in PETS if x != pet[i]]
    elif m == 1: q, a, w = f'In which city does the person who keeps {pet[i]} live?', city[i], [x for x in CITIES if x != city[i]]
    elif m == 2: q, a, w = f'What is the job of the person who keeps {pet[i]}?', job[i], [x for x in JOBS if x != job[i]]
    else: q, a, w = f'Who lives in {city[i]}?', ppl[i], [p for p in ppl if p != ppl[i]]
    return item(' '.join(st) + ' ' + q, [row], a, w, kind='text')


@fam('rel')
def passing_things_on(rng):
    ppl = names(rng, 3); t = rng.choice(['marbles', 'cards', 'coins', 'tokens', 'stickers']); have = {p: rng.randint(8, 20) for p in ppl}
    st = [', '.join(f'{p} has {have[p]}' for p in ppl[:-1]) + f' and {ppl[-1]} has {have[ppl[-1]]} {t}.']; steps = []
    for _ in range(rng.randint(2, 4)):
        a, b = rng.sample(ppl, 2)
        if have[a] < 2: a, b = b, a
        n = rng.randint(1, min(6, have[a] - 1)); w = rng.randrange(3)
        st.append(f'{a} gives {n} to {b}.' if w == 0 else f'{b} receives {n} from {a}.' if w == 1 else f'{b} is handed {n} of {a}\'s {t}.')
        have[a] -= n; have[b] += n; steps.append(f'{a} {have[a]}, {b} {have[b]}.')
    p = rng.choice(ppl)
    return item(' '.join(st) + f' How many {t} does {p} have at the end?', ['After each step: ' + ' '.join(steps)], have[p], [v for q_, v in have.items() if v != have[p]], unit=t)


# ---------------------------------------------------------------- probe families (never in the training mix)
@fam('rel', 'probe')
def seats_in_a_row(rng):
    k = rng.randint(4, 7); ppl = names(rng, k); st = []
    for l, r in zip(ppl, ppl[1:]):
        st.append(rng.choice([f'{l} sits immediately to the left of {r}.', f'{r} sits immediately to the right of {l}.', f'The seat on {r}\'s left is taken by {l}.']))
    rng.shuffle(st); m = rng.randrange(3)
    if m == 0: q, a = 'Who sits at the left end?', ppl[0]
    elif m == 1: q, a = 'Who sits at the right end?', ppl[-1]
    else:
        i = rng.randint(1, k - 2); q, a = f'Who sits between {ppl[i - 1]} and {ppl[i + 1]}?', ppl[i]
    return item(f'{k} people sit in one row, all facing the same way. ' + ' '.join(st) + ' ' + q, ['From left to right: ' + ', '.join(ppl) + '.'], a,
                [p for p in ppl if p != a], kind='text')


@fam('rel', 'probe')
def twice_and_half(rng):
    a, b, c = names(rng, 3); t = rng.choice(['apples', 'photos', 'laps', 'pages']); base = rng.choice([6, 8, 10, 12, 14, 18]); f1, f2 = rng.choice([2, 3]), rng.choice([2, 3])
    va, vb, vc = base * f1, base, base * f1 * f2
    s1 = rng.choice([f'{a} has {["", "", "twice", "three times"][f1]} as many {t} as {b}.', f'{b} has {["", "", "half", "a third"][f1]} as many {t} as {a}.'])
    s2 = rng.choice([f'{c} has {["", "", "twice", "three times"][f2]} as many {t} as {a}.', f'{a} has {["", "", "half", "a third"][f2]} as many {t} as {c}.'])
    st = [s1, s2, f'{b} has {vb} {t}.']; rng.shuffle(st)
    return item(' '.join(st) + f' How many {t} does {c} have?', [f'{a} has {f1} x {vb} = {va}.', f'{c} has {f2} x {va} = {vc}.'], vc,
                [va, vb, vb // f1 if vb % f1 == 0 else va + vb, va // f2 if va % f2 == 0 else vc + vb, vb * f2], unit=t)


@fam('rel', 'probe')
def cups_swapped(rng):
    pos = ['left', 'middle', 'right']; ball = rng.randrange(3); start = ball; st = []
    for _ in range(rng.randint(3, 5)):
        i, j = sorted(rng.sample(range(3), 2)); st.append(f'the {pos[i]} and {pos[j]} cups are swapped')
        ball = j if ball == i else i if ball == j else ball
    q = (f'Three cups stand in a row and a coin is under the {pos[start]} cup. Then, one after another, ' + ', then '.join(st) +
         '. Each swap exchanges the two cups together with whatever is under them. Under which position is the coin now?')
    return item(q, [f'The coin ends under the {pos[ball]} position.'], pos[ball], [p for p in pos if p != pos[ball]], kind='text')
