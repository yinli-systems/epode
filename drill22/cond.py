"""Multi-step condition tracking: quantities, time and unit conversions, percent bases, "fewer than" in both directions,
rules that apply to some items only. Each family builds the numbers backwards so that the answer is a whole number."""
from fractions import Fraction as Fr
from core import fam, item, names, money, math

FOOD = [('egg', 'eggs'), ('muffin', 'muffins'), ('bagel', 'bagels'), ('cookie', 'cookies'), ('roll', 'rolls'), ('donut', 'donuts')]
GOODS = [('mug', 'mugs'), ('notebook', 'notebooks'), ('candle', 'candles'), ('plate', 'plates'), ('towel', 'towels'), ('poster', 'posters'),
         ('basket', 'baskets'), ('lamp', 'lamps'), ('scarf', 'scarves'), ('puzzle', 'puzzles')]
THINGS = ['stickers', 'marbles', 'stamps', 'shells', 'coins', 'cards', 'beads', 'buttons', 'badges', 'pebbles']


@fam('cond')
def dozens_over_weeks(rng):
    n, = names(rng, 1); s, p = rng.choice(FOOD)
    while True:
        a, w = rng.randint(2, 9), rng.randint(2, 8)
        if a * 7 * w % 12 == 0: break
    tot = a * 7 * w
    q = rng.choice([f'{n} eats {a} {p} every day. How many dozen {p} does {n} eat in {w} weeks?',
                    f'A cafe uses {a} {p} each day for one of its dishes. How many dozen {p} does the dish need over {w} weeks?'])
    return item(q, [f'{w} weeks are {w} x 7 = {w * 7} days.', f'{a} {p} a day for {w * 7} days is {a} x {w * 7} = {tot} {p}.',
                    f'A dozen is 12, so that is {tot} / 12 = {tot // 12} dozen.'], tot // 12,
                [Fr(a * w, 12), tot, a * w, Fr(tot, 10)], unit='dozen')


@fam('cond')
def every_kth_discounted(rng):
    s, p = rng.choice(GOODS); k = rng.choice([2, 3, 4, 5]); n = k * rng.randint(2, 6) + rng.randint(0, k - 1)
    price = rng.choice([8, 10, 12, 16, 20, 24, 30, 40]); d = rng.choice([25, 50, 75])
    nd = n // k; low = Fr(price * (100 - d), 100); tot = (n - nd) * price + nd * low
    kth = {2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth'}[k]
    q = (f'A shop sells {p} for {money(price)} each, and every {kth} {s} in an order is {d}% off. '
         f'How much does an order of {n} {p} cost?')
    return item(q, [f'Every {kth} {s} is discounted, and {n} / {k} = {nd} remainder {n % k}, so {nd} of the {n} {p} are discounted and {n - nd} are full price.',
                    f'A discounted {s} costs {money(price)} x {100 - d}% = {money(low)}.',
                    f'Total: {n - nd} x {money(price)} + {nd} x {money(low)} = {money((n - nd) * price)} + {money(nd * low)} = {money(tot)}.'],
                money(tot), [money(n * low), money(n * price), money((n - nd) * price), money(nd * price + (n - nd) * low)], kind='text')


@fam('cond')
def percent_then_percent(rng):
    while True:
        p0 = rng.choice([80, 120, 150, 200, 250, 400, 500, 600, 800, 1200]); x, y = rng.choice([10, 20, 25, 30, 40, 50]), rng.choice([10, 20, 25, 30, 40, 50])
        up = Fr(p0 * (100 + x), 100); fin = up * (100 - y) / 100
        if up.denominator == 1 and fin.denominator == 1 and x != y: break
    thing = rng.choice(['bicycle', 'sofa', 'camera', 'tent', 'guitar', 'printer'])
    q = (f'A {thing} was priced at {money(p0)}. The price was raised by {x}%, and later the new price was cut by {y}%. '
         f'What is the price now?')
    return item(q, [f'After the {x}% rise the price is {money(p0)} x {100 + x}% = {money(up)}.',
                    f'The {y}% cut is taken from {money(up)}, not from the first price: {money(up)} x {100 - y}% = {money(fin)}.'],
                money(fin), [money(Fr(p0 * (100 + x - y), 100)), money(up), money(Fr(p0 * (100 - y), 100)), money(p0)], kind='text')


@fam('cond')
def speed_minutes(rng):
    n, = names(rng, 1)
    while True:
        v, m1, v2, m2 = rng.choice([12, 15, 18, 24, 30, 36, 45, 48, 60, 72, 90]), rng.choice([10, 20, 30, 40, 45, 50, 80]), rng.choice([6, 12, 18, 24, 30, 60]), rng.choice([10, 15, 20, 30, 40, 45])
        d1, d2 = Fr(v * m1, 60), Fr(v2 * m2, 60)
        if d1.denominator == 1 and d2.denominator == 1 and v != v2: break
    q = (f'{n} cycles at {v} km/h for {m1} minutes, then slows to {v2} km/h for another {m2} minutes. '
         f'How many kilometres does {n} cover in total?')
    return item(q, [f'{m1} minutes is {m1}/60 of an hour, so the first part is {v} x {m1}/60 = {d1} km.',
                    f'The second part is {v2} x {m2}/60 = {d2} km.', f'Total: {d1} + {d2} = {d1 + d2} km.'], d1 + d2,
                [v * m1 + v2 * m2, Fr((v + v2) * (m1 + m2), 60), d1, Fr(v * (m1 + m2), 60)], unit='km')


@fam('cond')
def fewer_more_chain(rng):
    a, b, c = names(rng, 3); t = rng.choice(THINGS); x = rng.randint(12, 60); d = rng.randint(3, 11); k = rng.choice([2, 3, 4])
    inv = rng.random() < 0.5
    if inv:      # "x, which is d fewer than B"  ->  B has MORE
        bb = x + d; s1 = f'{a} has {x} {t}, which is {d} fewer than {b} has.'; e1 = f'{a} has {d} fewer than {b}, so {b} has {x} + {d} = {bb}.'; wb = x - d
    else:
        bb = x - d; s1 = f'{a} has {x} {t}. {b} has {d} fewer {t} than {a}.'; e1 = f'{b} has {x} - {d} = {bb}.'; wb = x + d
    cc = k * bb; times = {2: 'twice', 3: 'three times', 4: 'four times'}[k]
    q = f'{s1} {c} has {times} as many {t} as {b}. How many {t} do the three have altogether?'
    return item(q, [e1, f'{c} has {k} x {bb} = {cc}.', f'Altogether: {x} + {bb} + {cc} = {x + bb + cc}.'], x + bb + cc,
                [x + wb + k * wb, x + bb + k * x, bb + cc, x + bb], unit=t)


@fam('cond')
def fraction_of_the_rest(rng):
    n, = names(rng, 1); a, b = rng.choice([(3, 4), (4, 3), (2, 5), (5, 2), (4, 5), (3, 2), (5, 4), (2, 3)]); m = a * b * rng.randint(4, 30)
    r1 = m - m // a; r2 = r1 - r1 // b
    th = {2: 'half', 3: 'a third', 4: 'a quarter', 5: 'a fifth'}
    q = (f'{n} had {money(m)}. {n} spent {th[a]} of it on books and then {th[b]} of what was left on a train ticket. '
         f'How much money does {n} have now?')
    return item(q, [f'Books: {money(m)} / {a} = {money(m // a)}, leaving {money(r1)}.',
                    f'The ticket is {th[b]} of the {money(r1)} that was left: {money(r1)} / {b} = {money(r1 // b)}.',
                    f'{money(r1)} - {money(r1 // b)} = {money(r2)}.'], money(r2),
                [money(Fr(m) - Fr(m, a) - Fr(m, b)), money(r1), money(r1 // b), money(m // a)], kind='text')


@fam('cond')
def overtime_pay(rng):
    n, = names(rng, 1); w = rng.choice([12, 14, 16, 18, 20, 22, 24, 30]); h = rng.randint(42, 56); base = rng.choice([35, 40])
    ot = h - base; pay = base * w + ot * w * 3 // 2
    q = (f'{n} earns {money(w)} an hour for the first {base} hours of a week and one and a half times that rate for every hour beyond {base}. '
         f'How much does {n} earn in a week with {h} hours of work?')
    return item(q, [f'The first {base} hours pay {base} x {money(w)} = {money(base * w)}.',
                    f'There are {h} - {base} = {ot} extra hours at {money(w)} x 1.5 = {money(Fr(3 * w, 2))} each: {money(ot * w * 3 // 2)}.',
                    f'Total: {money(base * w)} + {money(ot * w * 3 // 2)} = {money(pay)}.'], money(pay),
                [money(h * w), money(Fr(h * w * 3, 2)), money(base * w), money(base * w + ot * w)], kind='text')


@fam('cond')
def tiered_price(rng):
    k = rng.choice([40, 50, 60, 80, 100, 150, 200, 250]); p1, p2 = rng.choice([(30, 20), (25, 15), (40, 30), (12, 20), (10, 18), (15, 25), (20, 12), (35, 25), (8, 14), (45, 30)]); n = k + 5 * rng.randint(2, 30)
    cost = Fr(k * p1 + (n - k) * p2, 100); what = rng.choice(['units of electricity', 'text messages', 'pages printed', 'litres of water'])
    q = (f'A plan charges {p1} cents for each of the first {k} {what} in a month and {p2} cents for each one after that. '
         f'What is the charge, in dollars, for {n} {what}?')
    return item(q, [f'The first {k} cost {k} x {p1} = {k * p1} cents.', f'The other {n} - {k} = {n - k} cost {n - k} x {p2} = {(n - k) * p2} cents.',
                    f'Together that is {k * p1 + (n - k) * p2} cents = {money(cost)}.'], money(cost),
                [money(Fr(n * p1, 100)), money(Fr(n * p2, 100)), money(Fr(k * p1, 100)), money(Fr(k * p2 + (n - k) * p1, 100))], kind='text')


@fam('cond')
def weeks_to_goal(rng):
    n, = names(rng, 1); w = rng.choice([15, 20, 25, 30, 35, 40, 45]); have = rng.choice([40, 60, 75, 90, 110, 130]); g = have + w * rng.randint(3, 9) + rng.randint(1, w - 1)
    need = g - have; wk = math.ceil(need / w); what = rng.choice(['telescope', 'keyboard', 'drone', 'bike', 'tablet'])
    q = (f'{n} wants a {what} that costs {money(g)} and already has {money(have)}. {n} saves {money(w)} at the end of every week. '
         f'What is the smallest number of weeks of saving after which {n} has enough to buy it?')
    return item(q, [f'{n} still needs {money(g)} - {money(have)} = {money(need)}.',
                    f'{need} / {w} = {need // w} remainder {need % w}, so {need // w} weeks are not enough and it takes {wk} weeks.'], wk,
                [need // w, math.ceil(g / w), g // w, wk + 1], unit='weeks')


@fam('cond')
def buy_some_get_free(rng):
    s, p = rng.choice(GOODS); b, f = rng.choice([(2, 1), (3, 1), (4, 1), (3, 2), (5, 1)]); price = rng.choice([3, 4, 5, 6, 8, 9, 12])
    n = (b + f) * rng.randint(2, 5) + rng.randint(0, b); free = n // (b + f) * f; pay = (n - free) * price
    q = (f'A stall has an offer: for every {b} {p} bought, {f} more {"is" if f == 1 else "are"} free. Each {s} costs {money(price)}. '
         f'How much does a customer pay to take home {n} {p}?')
    return item(q, [f'A full group is {b} paid + {f} free = {b + f} {p}; {n} / {b + f} = {n // (b + f)} remainder {n % (b + f)}, so {n} {p} contain {n // (b + f)} full groups.',
                    f'So {free} {p} are free and {n} - {free} = {n - free} are paid for.', f'{n - free} x {money(price)} = {money(pay)}.'],
                money(pay), [money(n * price), money((n - n // b * f) * price), money(free * price), money((n - f) * price)], kind='text')


@fam('cond')
def ratio_difference(rng):
    a, b = names(rng, 2); r1, r2 = rng.choice([(2, 3), (3, 5), (1, 4), (2, 7), (3, 4), (5, 7), (4, 9)]); u = rng.randint(6, 40); tot = (r1 + r2) * u
    q = (f'{a} and {b} share {money(tot)} in the ratio {r1} : {r2}. How much more does {b} get than {a}?')
    return item(q, [f'There are {r1} + {r2} = {r1 + r2} parts, each worth {money(tot)} / {r1 + r2} = {money(u)}.',
                    f'{a} gets {r1} x {money(u)} = {money(r1 * u)} and {b} gets {r2} x {money(u)} = {money(r2 * u)}.',
                    f'The difference is {money((r2 - r1) * u)}.'], money((r2 - r1) * u),
                [money(r2 * u), money(r1 * u), money(Fr(tot, r1) - Fr(tot, r2)), money(u)], kind='text')


@fam('cond')
def new_average(rng):
    n = rng.randint(4, 9); m = rng.randint(60, 90); k = rng.randint(1, 6) * rng.choice([1, -1]); x = m + k * (n + 1)
    if not 0 <= x <= 150: x = m + abs(k) * (n + 1); k = abs(k)
    who, = names(rng, 1)
    q = (f'After {n} quizzes, {who} has an average score of {m}. On the next quiz {who} scores {x}. '
         f'What is the average over all {n + 1} quizzes?')
    return item(q, [f'The first {n} quizzes total {n} x {m} = {n * m} points.', f'With the new score the total is {n * m} + {x} = {n * m + x}.',
                    f'{n * m + x} / {n + 1} = {m + k}.'], m + k, [Fr(m + x, 2), x, m, Fr(n * m + x, n)])


@fam('cond')
def round_trip_time(rng):
    while True:
        d = rng.choice([12, 18, 24, 30, 36, 40, 45, 48, 54, 60, 72, 80, 90, 96, 108, 120, 144, 150, 180]); v1, v2 = rng.choice([20, 24, 30, 36, 40, 45, 48, 50, 60, 72, 90]), rng.choice([8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 30])
        t = Fr(d, v1) * 60 + Fr(d, v2) * 60
        if (Fr(d, v1) * 60).denominator == 1 and (Fr(d, v2) * 60).denominator == 1 and v1 != v2: break
    q = (f'A boat travels {d} km downstream at {v1} km/h and returns the same distance upstream at {v2} km/h. '
         f'How many minutes does the whole trip take?')
    return item(q, [f'Downstream: {d} / {v1} = {Fr(d, v1)} hours = {Fr(d, v1) * 60} minutes.', f'Upstream: {d} / {v2} = {Fr(d, v2)} hours = {Fr(d, v2) * 60} minutes.',
                    f'Total: {Fr(d, v1) * 60} + {Fr(d, v2) * 60} = {t} minutes.'], t,
                [Fr(4 * d * 60, v1 + v2), Fr(d, v1) * 60, Fr(d, v2) * 60, Fr(d, v1) + Fr(d, v2)], unit='minutes')


@fam('cond')
def stock_then_percent(rng):
    s, p = rng.choice(GOODS)
    while True:
        s0 = rng.choice([120, 150, 180, 200, 240, 300, 360]); sold, got = rng.randint(20, 90), rng.randint(20, 90); pc = rng.choice([10, 20, 25, 50]); cur = s0 - sold + got
        if cur * pc % 100 == 0 and sold != got: break
    bad = cur * pc // 100
    q = (f'A warehouse had {s0} {p} on Monday. It shipped {sold} of them on Tuesday and received {got} new ones on Wednesday. '
         f'On Thursday {pc}% of the {p} then in stock were found damaged and thrown away. How many {p} are left?')
    return item(q, [f'After Tuesday: {s0} - {sold} = {s0 - sold}. After Wednesday: {s0 - sold} + {got} = {cur}.',
                    f'{pc}% of the {cur} in stock is {bad}.', f'{cur} - {bad} = {cur - bad}.'], cur - bad,
                [Fr(cur * 100 - s0 * pc, 100), bad, cur, Fr((s0 - sold) * (100 - pc), 100) + got], unit=p)


@fam('cond')
def price_per_other_unit(rng):
    n, = names(rng, 1)
    what, small, big, per = rng.choice([('ribbon', 'feet', 'yard', 3), ('rope', 'feet', 'yard', 3), ('cheese', 'ounces', 'pound', 16),
                                        ('juice', 'pints', 'gallon', 8), ('wire', 'inches', 'foot', 12), ('milk', 'cups', 'quart', 4)])
    c = rng.choice([2, 3, 4, 5, 6, 8, 12]); k = rng.randint(2, 9); amt = per * k
    q = f'{what.capitalize()} costs {money(c)} per {big}. {n} buys {amt} {small} of {what}. How much does {n} pay? (1 {big} = {per} {small})'
    return item(q, [f'{amt} {small} is {amt} / {per} = {k} {big}s.' if big != 'foot' else f'{amt} {small} is {amt} / {per} = {k} feet.',
                    f'{k} x {money(c)} = {money(k * c)}.'], money(k * c), [money(amt * c), money(amt * per * c), money(Fr(amt * c, 10)), money(k)], kind='text')


@fam('cond')
def clock_after_tasks(rng):
    n, = names(rng, 1); h, m = rng.randint(7, 10), rng.choice([0, 10, 15, 20, 30, 40, 45, 50]); ds = [rng.choice([25, 35, 40, 45, 50, 55, 65, 75, 80, 95]) for _ in range(3)]
    tasks = rng.sample(['answers email', 'writes a report', 'sits in a meeting', 'reviews a contract', 'makes phone calls', 'updates a spreadsheet'], 3)
    tot = h * 60 + m + sum(ds); f = lambda t: f'{(t // 60 - 1) % 12 + 1}:{t % 60:02d} {"AM" if t // 60 < 12 else "PM"}'
    q = (f'{n} starts work at {f(h * 60 + m)}, {tasks[0]} for {ds[0]} minutes, {tasks[1]} for {ds[1]} minutes and {tasks[2]} for {ds[2]} minutes, '
         f'with no breaks. At what time does {n} finish?')
    return item(q, [f'The tasks take {ds[0]} + {ds[1]} + {ds[2]} = {sum(ds)} minutes, which is {sum(ds) // 60} h {sum(ds) % 60} min.',
                    f'{f(h * 60 + m)} plus {sum(ds) // 60} h {sum(ds) % 60} min is {f(tot)}.'], f(tot),
                [f(tot + o) for o in (60, -60, -ds[2], 30, -30, 15, -15, 10, -10, 45, -45, 20, -20, 5, -5, 120)], kind='text')


@fam('cond')
def older_by_then_twice(rng):
    a, b = names(rng, 2); d = rng.randint(14, 34); y = rng.randint(2, d - 6); bn = d - y
    q = f'{a} is {d} years older than {b}. In {y} years {a} will be exactly twice as old as {b}. How old is {b} now?'
    return item(q, [f'The gap of {d} years never changes. When {a} is twice as old as {b}, the gap equals {b}\'s age, so {b} will be {d} then.',
                    f'That is {y} years from now, so {b} is {d} - {y} = {bn} now.'], bn, [d, 2 * d, d + y, Fr(d, 2), bn + d], unit='years')


@fam('cond')
def equal_shares_left_over(rng):
    t = rng.choice(THINGS); k = rng.randint(5, 12); each = rng.randint(6, 30); left = rng.randint(1, k - 1); n = k * each + left
    q = (f'A teacher has {n} {t} and gives the same whole number to each of {k} children, handing out as many as possible. '
         f'How many more {t} would the teacher need so that every child could get one more?')
    return item(q, [f'{n} / {k} = {each} remainder {left}, so each child gets {each} and {left} are left over.',
                    f'One more each takes {k} {t}; {left} are already there, so {k} - {left} = {k - left} more are needed.'], k - left,
                [left, k, each, each + 1], unit=t)


# ---------------------------------------------------------------- probe families (never in the training mix)
@fam('cond', 'probe')
def recipe_spoons(rng):
    n, = names(rng, 1); per = rng.choice([4, 6, 8, 12]); b = rng.randint(3, 9); cups = Fr(per * b, 16)
    while cups.denominator != 1: b += 1; cups = Fr(per * b, 16)
    q = (f'One batch of a sauce needs {per} tablespoons of oil. {n} makes {b} batches. How many cups of oil is that? '
         f'(1 cup = 16 tablespoons)')
    return item(q, [f'{b} x {per} = {per * b} tablespoons.', f'{per * b} / 16 = {cups} cups.'], cups, [per * b, per * b * 16, Fr(per, 16), b], unit='cups')


@fam('cond', 'probe')
def fuel_cost(rng):
    while True:
        d = rng.choice([150, 200, 250, 300, 350, 400, 450, 600]); use = rng.choice([4, 5, 6, 8, 10, 12]); pr = rng.choice([Fr(3, 2), 2, Fr(5, 2), Fr(6, 5), Fr(9, 5)])
        lit = Fr(d * use, 100); cost = lit * pr
        if cost * 100 % 1 == 0 and lit.denominator == 1: break
    q = f'A van uses {use} litres of fuel per 100 km. Fuel costs {money(pr)} per litre. What does the fuel for a {d} km trip cost?'
    return item(q, [f'{d} km is {Fr(d, 100)} hundreds of km, so the trip needs {Fr(d, 100)} x {use} = {lit} litres.', f'{lit} x {money(pr)} = {money(cost)}.'],
                money(cost), [money(d * use * pr), money(lit), money(Fr(d, use) * pr), money(d * pr)], kind='text')


@fam('cond', 'probe')
def pass_or_tickets(rng):
    n, = names(rng, 1); t = rng.choice([4, 5, 6, 8]); fee = t * rng.randint(6, 14) + rng.randint(1, t - 1); v = fee // t + 1
    q = (f'A pool charges {money(t)} per visit, or {money(fee)} for a monthly pass with unlimited visits. '
         f'What is the smallest number of visits in a month for which the pass is cheaper for {n}?')
    return item(q, [f'{fee} / {t} = {fee // t} remainder {fee % t}: {fee // t} visits cost {money(fee // t * t)}, still less than the pass.',
                    f'{v} visits cost {money(v * t)}, more than {money(fee)}, so from {v} visits the pass is cheaper.'], v, [fee // t, v + 1, fee - t, fee // t - 1], unit='visits')


@fam('cond', 'probe')
def reading_with_rest_days(rng):
    n, = names(rng, 1); pg = rng.choice([20, 25, 30, 35, 40]); dw = rng.choice([4, 5, 6]); wk = rng.randint(3, 7); extra = rng.randint(1, dw - 1)
    total = pg * (dw * wk + extra) - rng.randint(0, pg - 1); days = math.ceil(total / pg); weeks = math.ceil(days / dw)
    q = (f'{n} reads {pg} pages on each reading day and reads on {dw} days of every week. '
         f'In which week does {n} finish a {total}-page book? Answer with the number of the week.')
    return item(q, [f'{total} / {pg} = {total // pg} remainder {total % pg}, so {days} reading days are needed.',
                    f'A week has {dw} reading days: {days} / {dw} = {days // dw} remainder {days % dw}, so the book is finished in week {weeks}.'], weeks,
                [days, math.ceil(days / 7), days // dw, weeks + 1])


@fam('cond', 'probe')
def bill_tip_split(rng):
    while True:
        bill = rng.choice([60, 80, 90, 120, 150, 180, 240]); tip = rng.choice([10, 15, 20, 25]); k = rng.randint(3, 6); tot = Fr(bill * (100 + tip), 100); each = tot / k
        if (each * 100).denominator == 1: break
    q = (f'{k} friends have a meal that costs {money(bill)}. They add a {tip}% tip and split the total equally. How much does each of them pay?')
    return item(q, [f'The tip is {money(Fr(bill * tip, 100))}, so the total is {money(tot)}.', f'{money(tot)} / {k} = {money(each)}.'], money(each),
                [money(Fr(bill, k)), money(Fr(bill, k) + tip), money(tot), money(Fr(bill * tip, 100 * k))], kind='text')
