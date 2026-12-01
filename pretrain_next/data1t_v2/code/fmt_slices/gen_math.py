#!/usr/bin/env python3
"""gen_math.py - programmatic MATH task generators (English + native Chinese) for the fmt_follow / concise_reason slices (2026-12-01).

Contract: fmt_item.py.  GENERATORS = {"math.<subtask>": dict(fn=f(rng, lang) -> Item | None, langs=("en", "zh"), weight=w)}.
Every gold is computed exactly (fractions.Fraction) and every step is rendered from the same computed values; fn uses only the
random.Random it is given.  Families: "math_grade" (word problems, easy arithmetic) and "math_comp" (algebra, number theory,
counting, probability, geometry, statistics).

Self-test:  nice -n 19 python3 gen_math.py --n 2000 --seed 1     (options: --only <substr>, --examples k, --mix N)
"""
import math
import os
import random
import re
import sys
import time
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fmt_item import item, validate  # noqa: E402

SRC = "gen_math"


# =============================================================================================================== helpers
def ch(rng, seq):
    return seq[rng.randrange(len(seq))]


def fmt(rng, opts, kw):
    """pick one template and fill it from kw (templates never contain literal braces; LaTeX is pre-rendered into kw)"""
    return opts[rng.randrange(len(opts))].format(**kw)


def num(x):
    """canonical decimal string of an exact finite decimal (int / Fraction): 42, -3.5, 0.125"""
    x = F(x)
    if x.denominator == 1:
        return str(x.numerator)
    k, y = 0, x
    while y.denominator != 1:
        y *= 10
        k += 1
        if k > 12:
            raise ValueError("not a finite decimal: %s" % x)
    n = y.numerator
    s = str(abs(n)).rjust(k + 1, "0")
    return ("-" if n < 0 else "") + s[:-k] + "." + s[-k:]


def is_dec(x, places=2):
    return (F(x) * 10 ** places).denominator == 1


def pn(x):
    """number, parenthesised when negative"""
    s = num(x)
    return "(" + s + ")" if F(x) < 0 else s


def fr(x):
    """plain-text fraction 5/36 (or integer)"""
    x = F(x)
    return str(x.numerator) if x.denominator == 1 else "%d/%d" % (x.numerator, x.denominator)


def tex(x):
    x = F(x)
    if x.denominator == 1:
        return str(x.numerator)
    return ("-" if x < 0 else "") + "\\frac{%d}{%d}" % (abs(x.numerator), x.denominator)


def texpow(x):
    """base for a power: parenthesised when negative or fractional"""
    x = F(x)
    s = tex(x)
    return "\\left(" + s + "\\right)" if (x < 0 or x.denominator != 1) else s


def texp(x):
    s = tex(x)
    return "(" + s + ")" if F(x) < 0 else s


def tex_pi(c):
    c = F(c)
    if c == 0:
        return "0"
    sg = "-" if c < 0 else ""
    c = abs(c)
    if c.denominator == 1:
        return sg + ("" if c == 1 else str(c.numerator)) + "\\pi"
    return sg + "\\frac{%s\\pi}{%d}" % ("" if c.numerator == 1 else str(c.numerator), c.denominator)


def sqrt_split(n):
    """n = k^2 * m with m squarefree -> (k, m)"""
    k, m, f = 1, n, 2
    while f * f <= m:
        while m % (f * f) == 0:
            m //= f * f
            k *= f
        f += 1
    return k, m


def tex_sqrt(n):
    k, m = sqrt_split(n)
    if m == 1:
        return str(k)
    return ("" if k == 1 else str(k)) + "\\sqrt{%d}" % m


def money_fmt(lang, vals):
    """en: $12 or $12.50 (two decimals for every amount once any amount has cents); zh: plain number (templates add 元)"""
    if lang == "zh":
        return num
    cents = any(F(v).denominator != 1 for v in vals)

    def f(x):
        c = F(x) * 100
        assert c.denominator == 1, x
        c = int(c)
        sg = "-" if c < 0 else ""
        c = abs(c)
        return sg + "$" + ("%d.%02d" % (c // 100, c % 100) if cents else str(c // 100))
    return f


def factor(n):
    out, p = [], 2
    while p * p <= n:
        e = 0
        while n % p == 0:
            n //= p
            e += 1
        if e:
            out.append((p, e))
        p += 1
    if n > 1:
        out.append((n, 1))
    return out


def tex_factor(fs):
    return " \\times ".join("%d^{%d}" % (p, e) if e > 1 else str(p) for p, e in fs)


def plain_factor(fs):
    return " × ".join("%d^%d" % (p, e) if e > 1 else str(p) for p, e in fs)


def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def lin(a, b, v="x"):
    """LaTeX of a*v + b with clean signs"""
    a, b = F(a), F(b)
    s = ""
    if a != 0:
        s = ("" if a == 1 else "-" if a == -1 else tex(a)) + v
    if b != 0 or not s:
        if s:
            s += (" + " if b > 0 else " - ") + tex(abs(b))
        else:
            s = tex(b)
    return s


def poly_tex(cs, v="x"):
    """cs = [c_n, ..., c_0] -> LaTeX polynomial"""
    deg = len(cs) - 1
    out = ""
    for i, c in enumerate(cs):
        c = F(c)
        e = deg - i
        if c == 0:
            continue
        mon = "" if e == 0 else v if e == 1 else "%s^%d" % (v, e) if e < 10 else "%s^{%d}" % (v, e)
        a = abs(c)
        coef = tex(a) if (a != 1 or e == 0) else ""
        term = coef + mon
        if not out:
            out = ("-" if c < 0 else "") + term
        else:
            out += (" - " if c < 0 else " + ") + term
    return out or "0"


def mk(task, fam, lang, q, atype, gold, steps, diff="medium", unit=None, choices=None, aliases=None, kind=None, val=None, **meta):
    if kind:
        meta["kind"] = kind
    if val is not None:
        meta["val"] = [float(v) for v in val] if isinstance(val, (list, tuple)) else float(val)
    steps = [s for s in steps if s]
    return item("math." + task, fam, lang, q, atype, gold, steps=steps, choices=choices, difficulty=diff, source=SRC,
                license="generated", unit=unit, aliases=aliases, meta=meta)


def rat_gold(x):
    """exact rational answer: integer -> ("num", "7"), else ("math", "\\frac{7}{2}")"""
    x = F(x)
    if x.denominator == 1:
        return "num", str(x.numerator)
    return "math", tex(x)


def make_mc(rng, correct, wrongs):
    """correct / wrongs are option strings; returns (choices, gold_index) or (None, None)"""
    pool = []
    for w in wrongs:
        if w != correct and w not in pool:
            pool.append(w)
    if len(pool) < 3:
        return None, None
    k = min(len(pool), ch(rng, (3, 3, 4)))
    opts = [correct] + rng.sample(pool, k)
    rng.shuffle(opts)
    return opts, opts.index(correct)


ORD_EN = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
          11: "eleventh", 12: "twelfth"}

# =============================================================================================================== name pools
EN_F = ("Emma Olivia Ava Sophia Mia Isabella Amelia Harper Evelyn Abigail Emily Ella Grace Chloe Lily Zoe Nora Hannah Leah Maya "
        "Priya Aisha Fatima Mei Yuki Sofia Lucia Elena Ana Rosa Nadia Ingrid Freya Clara Ruth Alice Julia Naomi Tara Keisha Imani "
        "Lena Hana Sara Diana Paula Wendy Joy Irene Beatriz Amara Zainab Leila Marta Greta Elif Daniela Camila Ines Rania Thandi "
        "Ming Ji-woo Anika Divya Kavya Noor Mariam Selin Astrid Maeve Siobhan Gwen Iris Hazel Violet Ruby Stella Lucy Molly").split()
EN_M = ("Liam Noah Oliver Elijah James William Benjamin Lucas Henry Leo Jack Daniel Samuel Owen Ethan Caleb Ryan Nathan Aaron "
        "Omar Ali Hassan Raj Arjun Kenji Hiro Mateo Diego Carlos Luis Marco Felix Hugo Oscar Victor Ivan Tomas Peter Simon Kofi "
        "Malik Andre Jamal Theo Max Sam Ben Isaac Adam Rahul Vikram Wei Jun Min-ho Sipho Emeka Tariq Yusuf Dmitri Lars Nils Pablo "
        "Rafael Joaquin Andrei Stefan Connor Declan Finn Miles Jasper Silas Ezra Ravi Kwame Desmond Gabriel").split()

ZH_SUR = list("王李张刘陈杨赵黄周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于董萧程曹袁邓许傅沈曾彭吕苏卢蒋蔡贾丁魏薛叶阎余潘杜戴夏钟汪田任姜范方石姚谭")
ZH_GIV = ("芳 敏 静 丽 强 磊 军 洋 勇 艳 杰 涛 明 超 霞 平 刚 浩 宇 欣怡 子涵 梓萱 雨桐 佳怡 一诺 浩然 宇轩 子豪 俊杰 思远 晓东 "
          "建华 文博 天佑 嘉怡 若曦 晨阳 志强 雅婷 诗涵 梦琪 子轩 皓轩 博文 鹏飞 海洋 春燕 秀兰 国庆 建国 丽娟 晓燕 振华 "
          "思琪 欣然 语嫣 一鸣 泽宇 明轩 嘉豪 佳琪 雨萱 心怡").split()
ZH_XIAO = "小明 小红 小刚 小丽 小华 小军 小芳 小亮 小雨 小林 小宇 小东 小美 小强 小杰 小琳 小勇 小敏 小雪 小月 小飞 小海 小蕾 小婷".split()


def en_person(rng):
    if rng.random() < 0.5:
        return ch(rng, EN_F), "she", "her"
    return ch(rng, EN_M), "he", "his"


def en_names(rng, k):
    pool = EN_F + EN_M
    return rng.sample(pool, k)


def zh_name(rng):
    if rng.random() < 0.3:
        return ch(rng, ZH_XIAO)
    return ch(rng, ZH_SUR) + ch(rng, ZH_GIV)


def zh_names(rng, k):
    out = []
    while len(out) < k:
        n = zh_name(rng)
        if n not in out and all((n[0] != o[0] or n[0] == "小") and n[1:] != o[1:] for o in out):
            out.append(n)
    return out


def zh_elder(rng):
    return ch(rng, ZH_SUR) + ch(rng, ("老师", "叔叔", "阿姨", "师傅", "大爷", "奶奶", "爷爷"))


# =============================================================================================================== 1. shopping / change
EN_SHOPS = [
    ("the stationery store", [("pens", 120, 350, 5), ("notebooks", 150, 600, 25), ("erasers", 40, 150, 5), ("rulers", 75, 250, 25),
                              ("markers", 90, 300, 10), ("folders", 50, 200, 10), ("glue sticks", 80, 250, 5)]),
    ("the bakery", [("muffins", 150, 400, 25), ("croissants", 175, 450, 25), ("bagels", 100, 250, 5), ("loaves of rye bread", 300, 700, 25),
                    ("cookies", 50, 200, 10), ("slices of cake", 250, 550, 25)]),
    ("the farmers' market", [("jars of honey", 500, 1200, 50), ("melons", 200, 500, 25), ("bunches of carrots", 125, 300, 25),
                             ("baskets of strawberries", 300, 650, 25), ("cartons of eggs", 250, 550, 25), ("heads of lettuce", 100, 300, 25)]),
    ("the hardware store", [("boxes of screws", 300, 800, 25), ("rolls of tape", 150, 450, 25), ("paintbrushes", 200, 900, 25),
                            ("pairs of work gloves", 400, 1000, 50), ("light bulbs", 150, 500, 25)]),
    ("the toy shop", [("yo-yos", 200, 500, 25), ("jigsaw puzzles", 600, 1500, 50), ("toy cars", 300, 900, 25), ("kites", 500, 1400, 50),
                      ("decks of cards", 150, 400, 25)]),
    ("the café", [("sandwiches", 450, 900, 25), ("smoothies", 350, 650, 25), ("bowls of soup", 300, 600, 25), ("iced teas", 150, 350, 25),
                  ("brownies", 200, 400, 25)]),
    ("the bookstore", [("paperbacks", 600, 1400, 50), ("comic books", 300, 700, 25), ("bookmarks", 50, 250, 25), ("magazines", 400, 900, 25),
                       ("posters", 500, 1200, 50)]),
    ("the garden center", [("flower pots", 300, 900, 25), ("packets of seeds", 100, 350, 25), ("bags of soil", 500, 1100, 50),
                           ("tomato plants", 250, 600, 25), ("watering cans", 700, 1500, 50)]),
    ("the pet store", [("cans of cat food", 100, 300, 25), ("chew toys", 300, 800, 25), ("bags of birdseed", 400, 900, 50),
                       ("tennis balls", 100, 250, 25), ("dog treats", 50, 200, 10)]),
]
ZH_SHOPS = [
    ("文具店", [("铅笔", "支", 5, 30, 5), ("笔记本", "本", 20, 80, 5), ("橡皮", "块", 5, 20, 5), ("直尺", "把", 10, 40, 5),
             ("水彩笔", "盒", 80, 250, 10), ("文件夹", "个", 10, 50, 5), ("胶棒", "支", 10, 40, 5)]),
    ("面包店", [("面包", "个", 30, 120, 5), ("蛋糕", "块", 80, 250, 10), ("饼干", "包", 40, 150, 5), ("牛角包", "个", 40, 100, 5),
             ("蛋挞", "个", 30, 80, 5)]),
    ("水果店", [("苹果", "千克", 40, 120, 5), ("香蕉", "千克", 30, 90, 5), ("西瓜", "个", 150, 400, 10), ("葡萄", "千克", 80, 200, 10),
             ("橙子", "千克", 50, 120, 5)]),
    ("超市", [("牛奶", "盒", 25, 80, 5), ("酸奶", "杯", 30, 90, 5), ("大米", "袋", 300, 900, 10), ("鸡蛋", "盒", 100, 250, 5),
            ("毛巾", "条", 100, 300, 10), ("洗衣液", "瓶", 200, 600, 10)]),
    ("书店", [("故事书", "本", 150, 450, 10), ("漫画书", "本", 100, 350, 10), ("字典", "本", 200, 600, 10), ("杂志", "本", 80, 200, 10),
            ("地图", "张", 50, 150, 5)]),
    ("五金店", [("螺丝刀", "把", 80, 250, 10), ("灯泡", "个", 30, 150, 5), ("胶带", "卷", 20, 80, 5), ("手套", "双", 50, 200, 10),
             ("钉子", "盒", 30, 120, 5)]),
    ("玩具店", [("玩具车", "辆", 150, 500, 10), ("拼图", "盒", 200, 600, 10), ("风筝", "只", 150, 450, 10), ("跳绳", "根", 50, 200, 10),
             ("皮球", "个", 80, 250, 10)]),
    ("花店", [("玫瑰", "枝", 30, 100, 5), ("百合", "枝", 50, 150, 5), ("向日葵", "枝", 40, 120, 5), ("花盆", "个", 80, 300, 10)]),
]


def g_shopping(rng, lang):
    n1, n2 = rng.randint(2, 9), rng.randint(2, 9)
    if lang == "en":
        shop, cat = ch(rng, EN_SHOPS)
        (a, l1, h1, s1), (b, l2, h2, s2) = rng.sample(cat, 2)
        p1, p2 = F(rng.randrange(l1, h1 + 1, s1), 100), F(rng.randrange(l2, h2 + 1, s2), 100)
    else:
        shop, cat = ch(rng, ZH_SHOPS)
        (a, m1, l1, h1, s1), (b, m2, l2, h2, s2) = rng.sample(cat, 2)
        p1, p2 = F(rng.randrange(l1, h1 + 1, s1), 10), F(rng.randrange(l2, h2 + 1, s2), 10)
    c1, c2 = n1 * p1, n2 * p2
    T = c1 + c2
    v = ch(rng, ("change", "change", "total", "left", "split", "coupon"))
    B = M = k = D = None
    if v == "change":
        bills = [x for x in (10, 20, 50, 100) if x > T]
        if not bills:
            return None
        B = bills[0] if (len(bills) == 1 or rng.random() < 0.7) else bills[1]
        ans = B - T
    elif v == "left":
        M = math.ceil(T) + rng.randint(1, 40)
        ans = M - T
    elif v == "split":
        k = rng.randint(2, 6)
        ans = T / k
        if not is_dec(ans, 2 if lang == "en" else 1):
            return None
    elif v == "coupon":
        D = ch(rng, (2, 3, 5, 10))
        if T < 2 * D:
            return None
        ans = T - D
    else:
        ans = T
    assert c1 + c2 == T
    if lang == "en":
        nm, he, his = en_person(rng)
        He = he.capitalize()
        fm = money_fmt("en", [p1, p2, c1, c2, T, ans])
        P1, P2, C1, C2, TT, A = fm(p1), fm(p2), fm(c1), fm(c2), fm(T), fm(ans)
        Bf, Mf, Df = (fm(B) if B else ""), (fm(M) if M else ""), (fm(D) if D else "")
        a_cap = a[0].upper() + a[1:]
        kw = dict(locals())
        if v == "change":
            q = fmt(rng, [
                "{nm} buys {n1} {a} at {P1} each and {n2} {b} at {P2} each at {shop}. {He} pays with a ${B} bill. How much change does {he} get back?",
                "At {shop}, {a} cost {P1} each and {b} cost {P2} each. {nm} takes {n1} {a} and {n2} {b} to the register and hands over a ${B} bill. How much change should {nm} receive?",
                "{nm} stops at {shop} with a ${B} bill and picks up {n1} {a} ({P1} each) and {n2} {b} ({P2} each). What change is {he} owed?",
                "{nm}'s shopping list has {n1} {a} and {n2} {b}. At {shop} the {a} are {P1} apiece and the {b} are {P2} apiece. If {he} pays with ${B}, how much money comes back?",
                "{nm} pays for {n1} {a} ({P1} each) and {n2} {b} ({P2} each) at {shop} using a single ${B} bill. Find the change.",
            ], kw)
        elif v == "total":
            q = fmt(rng, [
                "{nm} leaves {shop} with {n1} {a} priced at {P1} each and {n2} {b} priced at {P2} each. What is the total cost?",
                "A receipt from {shop} lists {n1} {a} at {P1} each and {n2} {b} at {P2} each. What is the total on the receipt?",
                "How much does {nm} spend at {shop} on {n1} {a} costing {P1} each and {n2} {b} costing {P2} each?",
                "At {shop}, {a} sell for {P1} each and {b} for {P2} each. Find the cost of {n1} {a} and {n2} {b} together.",
            ], kw)
        elif v == "left":
            q = fmt(rng, [
                "{nm} brings {Mf} to {shop} and buys {n1} {a} at {P1} each and {n2} {b} at {P2} each. How much money does {he} have left?",
                "{nm} has {Mf} in {his} wallet. After buying {n1} {a} ({P1} each) and {n2} {b} ({P2} each) at {shop}, how much is left?",
                "With {Mf} to spend, {nm} picks up {n1} {a} for {P1} each and {n2} {b} for {P2} each at {shop}. Determine how much money remains.",
            ], kw)
        elif v == "split":
            q = fmt(rng, [
                "{k} friends chip in equally for {n1} {a} at {P1} each and {n2} {b} at {P2} each from {shop}. How much does each friend pay?",
                "{nm} and {k1} friends buy {n1} {a} ({P1} each) and {n2} {b} ({P2} each) at {shop} and split the bill evenly. What is each person's share?",
                "A club of {k} members shares the cost of {n1} {a} at {P1} apiece and {n2} {b} at {P2} apiece equally. How much does each member pay?",
            ], dict(kw, k1=k - 1) if k > 2 else dict(kw, k1="a"))
            if k == 2:
                q = q.replace("and a friends", "and a friend")
        else:
            q = fmt(rng, [
                "{nm} buys {n1} {a} at {P1} each and {n2} {b} at {P2} each at {shop}, then uses a coupon for {Df} off the total. How much does {he} pay?",
                "At {shop}, {nm} picks up {n1} {a} ({P1} each) and {n2} {b} ({P2} each). A {Df}-off coupon is applied at checkout. What is the final amount?",
                "{nm} has a coupon worth {Df} off any purchase. {He} buys {n1} {a} for {P1} each and {n2} {b} for {P2} each at {shop}. How much does {he} pay after the coupon?",
            ], kw)
        steps = [fmt(rng, ["{n1} {a} cost {n1} × {P1} = {C1}.", "Cost of the {a}: {n1} × {P1} = {C1}.", "The {a} come to {n1} × {P1} = {C1}.",
                           "{a_cap}: {n1} × {P1} = {C1}."], kw),
                 fmt(rng, ["{n2} {b} cost {n2} × {P2} = {C2}.", "Cost of the {b}: {n2} × {P2} = {C2}.", "The {b} come to {n2} × {P2} = {C2}."], kw),
                 fmt(rng, ["Total: {C1} + {C2} = {TT}.", "Together: {C1} + {C2} = {TT}.", "The bill is {C1} + {C2} = {TT}.",
                           "Total cost: {C1} + {C2} = {TT}."], kw)]
        if v == "change":
            steps.append(fmt(rng, ["Change: {Bf} − {TT} = {A}.", "{Bf} − {TT} = {A} comes back.", "Change owed: {Bf} − {TT} = {A}."], kw))
        elif v == "left":
            steps.append(fmt(rng, ["Left over: {Mf} − {TT} = {A}.", "Remaining: {Mf} − {TT} = {A}.", "{nm} keeps {Mf} − {TT} = {A}."], kw))
        elif v == "split":
            steps.append(fmt(rng, ["Each share: {TT} ÷ {k} = {A}.", "Per person: {TT} ÷ {k} = {A}.", "Split {k} ways: {TT} ÷ {k} = {A}."], kw))
        elif v == "coupon":
            steps.append(fmt(rng, ["After the coupon: {TT} − {Df} = {A}.", "Subtract the coupon: {TT} − {Df} = {A}."], kw))
        unit = "dollars"
    else:
        nm = zh_name(rng)
        P1, P2, C1, C2, TT, A = num(p1), num(p2), num(c1), num(c2), num(T), num(ans)
        kw = dict(locals())
        if v == "change":
            q = fmt(rng, [
                "{nm}在{shop}买了{n1}{m1}{a}和{n2}{m2}{b}，{a}每{m1}{P1}元，{b}每{m2}{P2}元。{nm}付了{B}元，应找回多少元？",
                "{shop}里，{a}{P1}元一{m1}，{b}{P2}元一{m2}。{nm}买了{n1}{m1}{a}、{n2}{m2}{b}，给了收银员一张{B}元的钞票，应该找回多少钱？",
                "妈妈给了{nm}{B}元，让{nm}去{shop}买{n1}{m1}{a}和{n2}{m2}{b}。{a}每{m1}{P1}元，{b}每{m2}{P2}元，{nm}能找回多少元？",
                "{nm}拿着一张{B}元的钞票去{shop}，买了{n1}{m1}{a}（每{m1}{P1}元）和{n2}{m2}{b}（每{m2}{P2}元）。售货员应该找给{nm}多少元？",
                "{shop}的{a}每{m1}{P1}元，{b}每{m2}{P2}元。{nm}各买了{n1}{m1}{a}和{n2}{m2}{b}，付出{B}元，应找回多少元？",
            ], kw)
        elif v == "total":
            q = fmt(rng, [
                "{nm}在{shop}买了{n1}{m1}{a}，每{m1}{P1}元；又买了{n2}{m2}{b}，每{m2}{P2}元。一共花了多少元？",
                "班级要办活动，{nm}负责去{shop}采购：{a}{n1}{m1}，单价{P1}元；{b}{n2}{m2}，单价{P2}元。一共需要多少钱？",
                "一张{shop}的购物小票上写着：{a}{n1}{m1}，每{m1}{P1}元；{b}{n2}{m2}，每{m2}{P2}元。小票上的合计金额是多少元？",
                "{shop}里{a}每{m1}卖{P1}元，{b}每{m2}卖{P2}元。买{n1}{m1}{a}和{n2}{m2}{b}一共要付多少元？",
            ], kw)
        elif v == "left":
            q = fmt(rng, [
                "{nm}带了{M}元去{shop}，买了{n1}{m1}{a}（每{m1}{P1}元）和{n2}{m2}{b}（每{m2}{P2}元），还剩多少元？",
                "{nm}的钱包里有{M}元。在{shop}买了{n1}{m1}{a}和{n2}{m2}{b}后，钱包里还剩多少钱？已知{a}每{m1}{P1}元，{b}每{m2}{P2}元。",
                "{nm}有{M}元零花钱，在{shop}花钱买了{n1}{m1}{a}（单价{P1}元）和{n2}{m2}{b}（单价{P2}元）。{nm}还剩多少元？",
            ], kw)
        elif v == "split":
            q = fmt(rng, [
                "{k}个好朋友在{shop}合买了{n1}{m1}{a}和{n2}{m2}{b}，{a}每{m1}{P1}元，{b}每{m2}{P2}元。如果费用平均分摊，每人要付多少元？",
                "兴趣小组的{k}名同学一起去{shop}买了{n1}{m1}{a}（每{m1}{P1}元）和{n2}{m2}{b}（每{m2}{P2}元），费用由{k}人平摊。每人应付多少元？",
            ], kw)
        else:
            q = fmt(rng, [
                "{nm}在{shop}买了{n1}{m1}{a}（每{m1}{P1}元）和{n2}{m2}{b}（每{m2}{P2}元），结账时用了一张{D}元的代金券。{nm}实际要付多少元？",
                "{shop}搞活动，结账时可以用{D}元代金券抵扣。{nm}买了{n1}{m1}{a}和{n2}{m2}{b}，{a}每{m1}{P1}元，{b}每{m2}{P2}元，用券后要付多少元？",
            ], kw)
        steps = [fmt(rng, ["{a}的总价：{n1} × {P1} = {C1}（元）。", "买{a}花了 {n1} × {P1} = {C1}（元）。", "{n1}{m1}{a}：{n1} × {P1} = {C1}（元）。"], kw),
                 fmt(rng, ["{b}的总价：{n2} × {P2} = {C2}（元）。", "买{b}花了 {n2} × {P2} = {C2}（元）。", "{n2}{m2}{b}：{n2} × {P2} = {C2}（元）。"], kw),
                 fmt(rng, ["一共：{C1} + {C2} = {TT}（元）。", "合计 {C1} + {C2} = {TT}（元）。", "总价为 {C1} + {C2} = {TT}（元）。"], kw)]
        if v == "change":
            steps.append(fmt(rng, ["找回：{B} − {TT} = {A}（元）。", "应找 {B} − {TT} = {A}（元）。"], kw))
        elif v == "left":
            steps.append(fmt(rng, ["还剩：{M} − {TT} = {A}（元）。", "剩下 {M} − {TT} = {A}（元）。"], kw))
        elif v == "split":
            steps.append(fmt(rng, ["每人：{TT} ÷ {k} = {A}（元）。", "平均每人付 {TT} ÷ {k} = {A}（元）。"], kw))
        elif v == "coupon":
            steps.append(fmt(rng, ["用券后：{TT} − {D} = {A}（元）。", "减去代金券：{TT} − {D} = {A}（元）。"], kw))
        unit = "元"
    return mk("shopping", "math_grade", lang, q, "num", num(ans), steps, unit=unit, variant=v)


# =============================================================================================================== 2. unit price
EN_PACKS = [("bottles of water", "case"), ("granola bars", "box"), ("AA batteries", "pack"), ("tennis balls", "tube"), ("pencils", "box"),
            ("yogurt cups", "pack"), ("cans of sparkling water", "case"), ("light bulbs", "pack"), ("bars of soap", "pack"),
            ("juice boxes", "carton"), ("candles", "box"), ("markers", "set"), ("paper plates", "stack"), ("golf balls", "box")]
EN_BULK = [("rice", "kilogram", "kilograms"), ("flour", "kilogram", "kilograms"), ("coffee beans", "kilogram", "kilograms"),
           ("apples", "kilogram", "kilograms"), ("cheddar cheese", "pound", "pounds"), ("grapes", "pound", "pounds"),
           ("almonds", "pound", "pounds"), ("potatoes", "kilogram", "kilograms"), ("ground beef", "pound", "pounds")]
EN_STORE_PAIRS = [("Store A", "Store B"), ("the corner shop", "the supermarket"), ("the warehouse club", "the convenience store"),
                  ("Shop X", "Shop Y"), ("the online store", "the local market")]
ZH_PACKS = [("矿泉水", "瓶", "箱"), ("电池", "节", "板"), ("网球", "个", "筒"), ("铅笔", "支", "盒"), ("酸奶", "杯", "组"),
            ("可乐", "罐", "箱"), ("鸡蛋", "个", "盒"), ("面巾纸", "包", "提"), ("香皂", "块", "盒"), ("彩色粉笔", "支", "盒")]
ZH_BULK = [("大米", "千克"), ("面粉", "千克"), ("苹果", "千克"), ("猪肉", "千克"), ("白菜", "千克"), ("花生油", "升"), ("橘子", "千克"), ("土豆", "千克")]
ZH_STORE_PAIRS = [("甲超市", "乙超市"), ("学校小卖部", "街边超市"), ("网店", "实体店"), ("东门菜市场", "西门菜市场")]


def g_unit_price(rng, lang):
    v = ch(rng, ("scale", "scale", "bulk", "compare", "one", "howmany"))
    sizes = (4, 5, 6, 8, 10, 12, 15, 20, 24)
    n = ch(rng, sizes)
    m = rng.randint(3, 40)
    if lang == "en":
        u = F(rng.randrange(20, 400, 5), 100)
    else:
        u = F(rng.randrange(5, 60, 5), 10)
    P = u * n
    tot = u * m
    diff = "easy" if v == "one" else "medium"
    if lang == "en":
        nm, he, his = en_person(rng)
        it, pack = ch(rng, EN_PACKS)
        if v == "scale":
            if m == n:
                return None
            fm = money_fmt("en", [u, P, tot])
            Pf, uf, tf = fm(P), fm(u), fm(tot)
            kw = dict(locals())
            q = fmt(rng, ["A {pack} of {n} {it} costs {Pf}. At the same price per item, how much would {m} {it} cost?",
                          "{nm} sees a {pack} of {n} {it} selling for {Pf}. At that unit price, what would {m} {it} cost?",
                          "If {n} {it} cost {Pf}, find the cost of {m} {it} at the same rate.",
                          "A {pack} holding {n} {it} is priced at {Pf}. How much do {m} {it} cost at the same price each?"], kw)
            steps = [fmt(rng, ["Price per item: {Pf} ÷ {n} = {uf}.", "One costs {Pf} ÷ {n} = {uf}.", "Unit price: {Pf} ÷ {n} = {uf}."], kw),
                     fmt(rng, ["{m} items: {m} × {uf} = {tf}.", "For {m}: {m} × {uf} = {tf}.", "Cost of {m}: {m} × {uf} = {tf}."], kw)]
            return mk("unit_price", "math_grade", lang, q, "num", num(tot), steps, unit="dollars", variant=v)
        if v == "one":
            fm = money_fmt("en", [u, P])
            Pf, uf = fm(P), fm(u)
            kw = dict(locals())
            q = fmt(rng, ["A {pack} of {n} {it} costs {Pf}. What is the price of each one?",
                          "{n} {it} sell for {Pf} in total. How much is one?",
                          "What is the unit price if a {pack} of {n} {it} costs {Pf}?"], kw)
            steps = [] if rng.random() < 0.5 else [fmt(rng, ["{Pf} ÷ {n} = {uf}."], kw)]
            return mk("unit_price", "math_grade", lang, q, "num", num(u), steps, diff=diff, unit="dollars", variant=v)
        if v == "howmany":
            fm = money_fmt("en", [u, P, tot])
            Pf, uf, tf = fm(P), fm(u), fm(tot)
            kw = dict(locals())
            q = fmt(rng, ["{nm} paid {Pf} for {n} {it}. At the same price, how many {it} can {he} buy with {tf}?",
                          "A {pack} of {n} {it} costs {Pf}. How many {it} can be bought for {tf} at the same price each?",
                          "If {n} {it} cost {Pf}, how many can you get for {tf}?"], kw)
            steps = [fmt(rng, ["Price per item: {Pf} ÷ {n} = {uf}.", "Each costs {Pf} ÷ {n} = {uf}."], kw),
                     fmt(rng, ["{tf} ÷ {uf} = {m}.", "Number affordable: {tf} ÷ {uf} = {m}."], kw)]
            return mk("unit_price", "math_grade", lang, q, "num", str(m), steps, variant=v)
        if v == "bulk":
            x, us, upl = ch(rng, EN_BULK)
            w1, w2 = rng.randint(2, 6), rng.randint(2, 15)
            if w1 == w2:
                return None
            u = F(rng.randrange(50, 1200, 25), 100)
            P, tot = u * w1, u * w2
            fm = money_fmt("en", [u, P, tot])
            Pf, uf, tf = fm(P), fm(u), fm(tot)
            kw = dict(locals())
            q = fmt(rng, ["If {w1} {upl} of {x} cost {Pf}, how much do {w2} {upl} cost?",
                          "{nm} paid {Pf} for {w1} {upl} of {x}. At the same price, what would {w2} {upl} cost?",
                          "A shop charges {Pf} for {w1} {upl} of {x}. Find the price of {w2} {upl}.",
                          "{w1} {upl} of {x} sell for {Pf}. What is the cost of {w2} {upl} at that rate?"], kw)
            steps = [fmt(rng, ["Price per {us}: {Pf} ÷ {w1} = {uf}.", "One {us} costs {Pf} ÷ {w1} = {uf}."], kw),
                     fmt(rng, ["{w2} {upl}: {w2} × {uf} = {tf}.", "{w2} × {uf} = {tf}."], kw)]
            return mk("unit_price", "math_grade", lang, q, "num", num(tot), steps, unit="dollars", variant=v)
        # compare
        n1, n2 = rng.sample(sizes, 2)
        u1, u2 = F(rng.randrange(20, 300, 5), 100), F(rng.randrange(20, 300, 5), 100)
        if u1 == u2:
            return None
        P1, P2 = u1 * n1, u2 * n2
        d = abs(u1 - u2)
        s1, s2 = ch(rng, EN_STORE_PAIRS)
        fm = money_fmt("en", [u1, u2, P1, P2, d])
        P1f, P2f, u1f, u2f, df = fm(P1), fm(P2), fm(u1), fm(u2), fm(d)
        hi, lo = (u1f, u2f) if u1 > u2 else (u2f, u1f)
        S1 = s1[0].upper() + s1[1:]
        kw = dict(locals())
        q = fmt(rng, ["{S1} sells a {pack} of {n1} {it} for {P1f}, while {s2} sells a {pack} of {n2} for {P2f}. Comparing price per item, how much cheaper is the better deal per item?",
                      "{nm} compares two offers: {n1} {it} for {P1f} at {s1}, or {n2} {it} for {P2f} at {s2}. By how much per item does the cheaper offer win?",
                      "At {s1}, {n1} {it} cost {P1f}; at {s2}, {n2} {it} cost {P2f}. What is the difference in the price of one item?"], kw)
        steps = [fmt(rng, ["{S1}: {P1f} ÷ {n1} = {u1f} per item.", "Per item at {s1}: {P1f} ÷ {n1} = {u1f}."], kw),
                 fmt(rng, ["{s2}: {P2f} ÷ {n2} = {u2f} per item.", "Per item at {s2}: {P2f} ÷ {n2} = {u2f}."], kw),
                 fmt(rng, ["Difference: {hi} − {lo} = {df}.", "{hi} − {lo} = {df} per item."], kw)]
        return mk("unit_price", "math_grade", lang, q, "num", num(d), steps, unit="dollars", variant=v)
    # ---- zh
    nm = zh_name(rng)
    it, mw, pack = ch(rng, ZH_PACKS)
    if v == "scale":
        if m == n:
            return None
        Pf, uf, tf = num(P), num(u), num(tot)
        kw = dict(locals())
        q = fmt(rng, ["一{pack}{it}有{n}{mw}，售价{Pf}元。照这样的价格，买{m}{mw}需要多少元？",
                      "超市把{n}{mw}{it}装成一{pack}，卖{Pf}元。{nm}想买{m}{mw}，按同样的单价要付多少元？",
                      "{nm}发现一{pack}{it}（{n}{mw}装）卖{Pf}元。按这个单价，{m}{mw}{it}要多少钱？",
                      "{n}{mw}{it}一共{Pf}元，照这样计算，{m}{mw}{it}多少元？"], kw)
        steps = [fmt(rng, ["每{mw}的价钱：{Pf} ÷ {n} = {uf}（元）。", "单价：{Pf} ÷ {n} = {uf}（元）。"], kw),
                 fmt(rng, ["{m}{mw}的价钱：{uf} × {m} = {tf}（元）。", "{uf} × {m} = {tf}（元）。"], kw)]
        return mk("unit_price", "math_grade", lang, q, "num", num(tot), steps, unit="元", variant=v)
    if v == "one":
        Pf, uf = num(P), num(u)
        kw = dict(locals())
        q = fmt(rng, ["一{pack}{it}共{n}{mw}，售价{Pf}元，平均每{mw}多少元？", "{n}{mw}{it}一共卖{Pf}元，每{mw}{it}多少元？",
                      "{nm}花{Pf}元买了{n}{mw}{it}，每{mw}多少钱？"], kw)
        steps = [] if rng.random() < 0.5 else [fmt(rng, ["{Pf} ÷ {n} = {uf}（元）。"], kw)]
        return mk("unit_price", "math_grade", lang, q, "num", num(u), steps, diff=diff, unit="元", variant=v)
    if v == "howmany":
        Pf, uf, tf = num(P), num(u), num(tot)
        kw = dict(locals())
        q = fmt(rng, ["{nm}花{Pf}元买了{n}{mw}{it}。照这样的价格，{tf}元可以买多少{mw}？",
                      "一{pack}{it}有{n}{mw}，卖{Pf}元。用{tf}元按同样的单价能买几{mw}？",
                      "{n}{mw}{it}要{Pf}元，{tf}元能买多少{mw}这样的{it}？"], kw)
        steps = [fmt(rng, ["每{mw}：{Pf} ÷ {n} = {uf}（元）。", "单价是 {Pf} ÷ {n} = {uf}（元）。"], kw),
                 fmt(rng, ["能买：{tf} ÷ {uf} = {m}（{mw}）。", "{tf} ÷ {uf} = {m}（{mw}）。"], kw)]
        return mk("unit_price", "math_grade", lang, q, "num", str(m), steps, unit=mw, variant=v)
    if v == "bulk":
        x, uu = ch(rng, ZH_BULK)
        w1, w2 = rng.randint(2, 6), rng.randint(2, 15)
        if w1 == w2:
            return None
        u = F(rng.randrange(10, 400, 5), 10)
        P, tot = u * w1, u * w2
        Pf, uf, tf = num(P), num(u), num(tot)
        kw = dict(locals())
        q = fmt(rng, ["{w1}{uu}{x}卖{Pf}元，照这样计算，{w2}{uu}{x}要多少元？",
                      "妈妈买{w1}{uu}{x}花了{Pf}元。{nm}也要买{w2}{uu}，需要多少元？",
                      "菜市场上，{x}{w1}{uu}共{Pf}元。买{w2}{uu}这样的{x}需要多少钱？",
                      "{nm}家买了{w1}{uu}{x}，付了{Pf}元。如果买{w2}{uu}，要付多少元？"], kw)
        steps = [fmt(rng, ["每{uu}：{Pf} ÷ {w1} = {uf}（元）。", "单价：{Pf} ÷ {w1} = {uf}（元）。"], kw),
                 fmt(rng, ["{w2}{uu}：{uf} × {w2} = {tf}（元）。", "{uf} × {w2} = {tf}（元）。"], kw)]
        return mk("unit_price", "math_grade", lang, q, "num", num(tot), steps, unit="元", variant=v)
    n1, n2 = rng.sample(sizes, 2)
    u1, u2 = F(rng.randrange(5, 60, 5), 10), F(rng.randrange(5, 60, 5), 10)
    if u1 == u2:
        return None
    P1, P2 = u1 * n1, u2 * n2
    d = abs(u1 - u2)
    s1, s2 = ch(rng, ZH_STORE_PAIRS)
    P1f, P2f, u1f, u2f, df = num(P1), num(P2), num(u1), num(u2), num(d)
    hi, lo = (u1f, u2f) if u1 > u2 else (u2f, u1f)
    kw = dict(locals())
    q = fmt(rng, ["{s1}{n1}{mw}{it}卖{P1f}元，{s2}{n2}{mw}{it}卖{P2f}元。按单价计算，便宜的那家每{mw}比另一家便宜多少元？",
                  "同样的{it}，{s1}卖{P1f}元{n1}{mw}，{s2}卖{P2f}元{n2}{mw}。两家的单价相差多少元？"], kw)
    steps = [fmt(rng, ["{s1}每{mw}：{P1f} ÷ {n1} = {u1f}（元）。", "{s1}单价：{P1f} ÷ {n1} = {u1f}（元）。"], kw),
             fmt(rng, ["{s2}每{mw}：{P2f} ÷ {n2} = {u2f}（元）。", "{s2}单价：{P2f} ÷ {n2} = {u2f}（元）。"], kw),
             fmt(rng, ["相差：{hi} − {lo} = {df}（元）。", "{hi} − {lo} = {df}（元）。"], kw)]
    return mk("unit_price", "math_grade", lang, q, "num", num(d), steps, unit="元", variant=v)


# =============================================================================================================== 3. speed / distance / time
EN_MOVERS = [("a freight train", 50, 120, 5), ("a high-speed train", 180, 300, 10), ("a delivery van", 40, 90, 5), ("a city bus", 20, 50, 5),
             ("a ferry", 15, 40, 5), ("a small plane", 150, 300, 10), ("a truck", 50, 90, 5), ("a motor scooter", 25, 50, 5),
             ("a tour boat", 10, 30, 2), ("a coach", 50, 100, 5)]
EN_PMOVE = [("cycles", 12, 30, 1), ("runs", 8, 15, 1), ("walks", 3, 6, 1), ("drives", 40, 110, 5), ("skates", 10, 20, 1), ("rides a scooter", 12, 25, 1)]
ZH_MOVERS = [("一列火车", 60, 160, 10), ("一列高铁", 200, 350, 10), ("一辆货车", 40, 90, 5), ("一辆公交车", 20, 50, 5), ("一艘轮船", 15, 40, 5),
             ("一辆客车", 50, 100, 5), ("一辆摩托车", 30, 70, 5), ("一辆旅游大巴", 50, 90, 5)]
ZH_PMOVE = [("骑自行车", "骑", 10, 25, 1), ("步行", "走", 3, 6, 1), ("开车", "开", 40, 100, 5), ("跑步", "跑", 8, 14, 1), ("骑电动车", "骑", 15, 30, 1)]
QUARTERS = [F(k, 4) for k in range(2, 25)]


def en_dur(t, rng=None):
    """Fraction hours -> English phrase (decimal hours sometimes)"""
    t = F(t)
    h = int(t)
    mi = int((t - h) * 60)
    if rng is not None and mi and h and rng.random() < 0.4 and is_dec(t, 2):
        return "%s hours" % num(t)
    if mi == 0:
        return "%d hour%s" % (h, "" if h == 1 else "s")
    if h == 0:
        return "%d minutes" % mi
    return "%d hour%s %d minutes" % (h, "" if h == 1 else "s", mi)


def zh_dur(t, rng=None):
    t = F(t)
    h = int(t)
    mi = int((t - h) * 60)
    if rng is not None and mi and h and rng.random() < 0.4 and is_dec(t, 1):
        return "%s小时" % num(t)
    if mi == 0:
        return "%d小时" % h
    if h == 0:
        return "%d分钟" % mi
    return "%d小时%d分钟" % (h, mi)


def g_speed(rng, lang):
    v_ = ch(rng, ("dist", "dist", "time", "speed", "avg", "meet", "catch", "round"))
    en = lang == "en"
    if en:
        U, sp = ("km", "km/h") if rng.random() < 0.6 else ("miles", "mph")
        U1 = "km" if U == "km" else "mile"
        nm, he, his = en_person(rng)
    else:
        U, sp = "千米", "千米/时"
        nm = zh_name(rng)
    person = rng.random() < 0.45 and v_ in ("dist", "time", "speed")
    if person:
        if en:
            verb, lo, hi, st = ch(rng, EN_PMOVE)
        else:
            act, verb, lo, hi, st = ch(rng, ZH_PMOVE)
    else:
        if en:
            ag, lo, hi, st = ch(rng, EN_MOVERS)
            Ag = ag[0].upper() + ag[1:]
        else:
            ag, lo, hi, st = ch(rng, ZH_MOVERS)
    v = rng.randrange(lo, hi + 1, st)
    steps = []
    if v_ in ("dist", "time", "speed"):
        t = ch(rng, QUARTERS[:14] if lo < 10 else QUARTERS)
        d = v * t
        if not is_dec(d, 1):
            return None
        tq = en_dur(t, rng) if en else zh_dur(t, rng)
        td, df = num(t), num(d)
        mins = t * 60
        conv = ""
        if (en and "minutes" in tq) or (not en and "分钟" in tq):
            conv = ("{tq} = {td} hours." if en else "{tq} = {td}小时。").format(tq=tq, td=td)
        kw = dict(locals())
        if v_ == "dist":
            if en:
                if person:
                    q = fmt(rng, ["{nm} {verb} at a steady {v} {sp} for {tq}. How far does {he} go?",
                                  "If {nm} {verb} at {v} {sp}, how many {U} will {he} cover in {tq}?",
                                  "{nm} {verb} for {tq} at an average speed of {v} {sp}. What distance does {he} cover?"], kw)
                else:
                    q = fmt(rng, ["{Ag} travels at {v} {sp} for {tq}. How far does it go?",
                                  "How many {U} does {ag} cover in {tq} at an average speed of {v} {sp}?",
                                  "Moving at a steady {v} {sp}, {ag} keeps going for {tq}. What distance does it cover?",
                                  "{Ag} averages {v} {sp}. How far does it travel in {tq}?"], kw)
                steps = [conv, fmt(rng, ["Distance: {v} × {td} = {df} {U}.", "{v} {sp} × {td} h = {df} {U}.", "Distance = speed × time = {v} × {td} = {df} {U}."], kw)]
            else:
                if person:
                    q = fmt(rng, ["{nm}{act}，每小时{verb}{v}千米，{verb}了{tq}，一共{verb}了多少千米？",
                                  "{nm}{act}的速度是每小时{v}千米，照这样的速度，{tq}能{verb}多少千米？"], kw)
                else:
                    q = fmt(rng, ["{ag}每小时行驶{v}千米，{tq}能行驶多少千米？", "{ag}以每小时{v}千米的速度行驶了{tq}，一共行驶了多少千米？",
                                  "{ag}的速度是{v}千米/时，照这样计算，{tq}行驶多少千米？"], kw)
                steps = [conv, fmt(rng, ["路程：{v} × {td} = {df}（千米）。", "速度 × 时间 = 路程：{v} × {td} = {df}（千米）。"], kw)]
            return mk("speed", "math_grade", lang, q, "num", df, steps, unit=U, variant=v_)
        if v_ == "time":
            ask_min = t.denominator != 1 or rng.random() < 0.3
            ans = mins if ask_min else t
            if ans.denominator != 1:
                return None
            mf = num(mins)
            kw = dict(locals())
            if en:
                unit_word = "minutes" if ask_min else "hours"
                kw["unit_word"] = unit_word
                if person:
                    q = fmt(rng, ["{nm} {verb} at {v} {sp}. How many {unit_word} does it take {nm} to cover {df} {U}?",
                                  "At a steady {v} {sp}, how many {unit_word} does {nm} need to cover {df} {U}?"], kw)
                else:
                    q = fmt(rng, ["How many {unit_word} does it take {ag} moving at {v} {sp} to cover {df} {U}?",
                                  "{Ag} averages {v} {sp}. How many {unit_word} does a {df}-{U1} trip take?",
                                  "A route is {df} {U} long. If {ag} keeps a speed of {v} {sp}, how many {unit_word} will the trip last?"], kw)
                steps = [fmt(rng, ["Time: {df} ÷ {v} = {td} hours.", "{df} {U} ÷ {v} {sp} = {td} h."], kw)]
                if ask_min:
                    steps.append(fmt(rng, ["{td} hours = {td} × 60 = {mf} minutes.", "In minutes: {td} × 60 = {mf}."], kw))
                unit = unit_word
            else:
                kw["uw"] = "分钟" if ask_min else "小时"
                if person:
                    q = fmt(rng, ["{nm}{act}，每小时{verb}{v}千米。{verb}完{df}千米需要多少{uw}？",
                                  "{nm}从家出发{act}去{df}千米外的公园，速度是每小时{v}千米，路上要用多少{uw}？"], kw)
                else:
                    q = fmt(rng, ["甲、乙两地相距{df}千米，{ag}每小时行驶{v}千米，从甲地到乙地需要多少{uw}？",
                                  "{ag}以每小时{v}千米的速度行驶{df}千米，需要多少{uw}？"], kw)
                steps = [fmt(rng, ["时间：{df} ÷ {v} = {td}（小时）。", "路程 ÷ 速度 = 时间：{df} ÷ {v} = {td}（小时）。"], kw)]
                if ask_min:
                    steps.append(fmt(rng, ["{td}小时 = {td} × 60 = {mf}（分钟）。", "换算成分钟：{td} × 60 = {mf}（分钟）。"], kw))
                unit = kw["uw"]
            return mk("speed", "math_grade", lang, q, "num", num(ans), steps, unit=unit, variant=v_)
        # speed
        if en:
            q = fmt(rng, ["{nm} covers {df} {U} in {tq}. What is {his} average speed?" if person else
                          "{Ag} covers {df} {U} in {tq}. What is its average speed?",
                          ("{nm} " + verb + " {df} {U} in {tq}. Find {his} average speed.") if person else
                          "It takes {ag} {tq} to travel {df} {U}. Find its average speed."], kw)
            steps = [conv, fmt(rng, ["Speed: {df} ÷ {td} = {v} {sp}.", "{df} {U} ÷ {td} h = {v} {sp}."], kw)]
        else:
            q = fmt(rng, ["{nm}{act}，{tq}{verb}了{df}千米，平均每小时{verb}多少千米？" if person else
                          "{ag}{tq}行驶了{df}千米，平均每小时行驶多少千米？",
                          "{nm}{act}{df}千米用了{tq}，平均速度是每小时多少千米？" if person else
                          "{ag}行驶{df}千米用了{tq}，它的平均速度是每小时多少千米？"], kw)
            steps = [conv, fmt(rng, ["速度：{df} ÷ {td} = {v}（千米/时）。", "路程 ÷ 时间 = 速度：{df} ÷ {td} = {v}（千米/时）。"], kw)]
        return mk("speed", "math_grade", lang, q, "num", str(v), steps, unit=sp, variant=v_)
    if v_ == "avg":
        t1, t2 = ch(rng, (1, 2, 3, F(3, 2), F(5, 2))), ch(rng, (1, 2, 3, 4, F(1, 2), F(3, 2)))
        v1, v2 = v, rng.randrange(lo, hi + 1, st)
        if v1 == v2:
            return None
        d1, d2 = v1 * t1, v2 * t2
        dd, tt = d1 + d2, t1 + t2
        avg = dd / tt
        if not is_dec(avg, 1) or not is_dec(d1, 1) or not is_dec(d2, 1):
            return None
        T1, T2, D1, D2, DD, TT, AV = num(t1), num(t2), num(d1), num(d2), num(dd), num(tt), num(avg)
        kw = dict(locals())
        if en:
            q = fmt(rng, ["{Ag} travels for {T1} hours at {v1} {sp} and then for {T2} hours at {v2} {sp}. What is its average speed for the whole trip?",
                          "On a trip, {ag} goes {v1} {sp} for {T1} hours, then {v2} {sp} for the next {T2} hours. Find the average speed over the entire trip."], kw)
            steps = [fmt(rng, ["First part: {v1} × {T1} = {D1} {U}.", "Distance at {v1} {sp}: {v1} × {T1} = {D1} {U}."], kw),
                     fmt(rng, ["Second part: {v2} × {T2} = {D2} {U}.", "Distance at {v2} {sp}: {v2} × {T2} = {D2} {U}."], kw),
                     fmt(rng, ["Total distance {D1} + {D2} = {DD} {U}; total time {T1} + {T2} = {TT} h.",
                               "Altogether {D1} + {D2} = {DD} {U} in {T1} + {T2} = {TT} hours."], kw),
                     fmt(rng, ["Average speed: {DD} ÷ {TT} = {AV} {sp}.", "{DD} ÷ {TT} = {AV} {sp}."], kw)]
        else:
            q = fmt(rng, ["{ag}先以每小时{v1}千米的速度行驶了{T1}小时，又以每小时{v2}千米的速度行驶了{T2}小时。全程的平均速度是每小时多少千米？",
                          "{ag}前{T1}小时每小时行驶{v1}千米，后{T2}小时每小时行驶{v2}千米。它在整个行程中的平均速度是多少千米/时？"], kw)
            steps = [fmt(rng, ["前一段：{v1} × {T1} = {D1}（千米）。"], kw), fmt(rng, ["后一段：{v2} × {T2} = {D2}（千米）。"], kw),
                     fmt(rng, ["总路程 {D1} + {D2} = {DD}（千米），总时间 {T1} + {T2} = {TT}（小时）。"], kw),
                     fmt(rng, ["平均速度：{DD} ÷ {TT} = {AV}（千米/时）。"], kw)]
        return mk("speed", "math_grade", lang, q, "num", AV, steps, unit=sp, variant=v_)
    if v_ == "meet":
        if en:
            (a1, l1, h1, s1), (a2, l2, h2, s2) = rng.sample(EN_MOVERS[:5] + EN_MOVERS[6:], 2)
        else:
            (a1, l1, h1, s1), (a2, l2, h2, s2) = rng.sample(ZH_MOVERS, 2)
        v1, v2 = rng.randrange(l1, h1 + 1, s1), rng.randrange(l2, h2 + 1, s2)
        t = ch(rng, (1, 2, 3, 4, 5, F(3, 2), F(5, 2), F(1, 2)))
        D = (v1 + v2) * t
        if D.denominator != 1:
            return None
        ask_d = rng.random() < 0.35
        cs, Tf, Df, d1 = v1 + v2, num(t), num(D), num(v1 * t)
        if ask_d and not is_dec(v1 * t, 1):
            return None
        A1 = a1[0].upper() + a1[1:] if en else a1
        kw = dict(locals())
        if en:
            tail = "How far has {a1} traveled when they meet?" if ask_d else "After how many hours do they meet?"
            q = fmt(rng, ["Two towns are {Df} {U} apart. {A1} leaves one town and {a2} leaves the other at the same time, heading toward each other at {v1} {sp} and {v2} {sp} respectively. ",
                          "{A1} and {a2} start at the same moment from opposite ends of a {Df}-{U} route and travel toward each other, {a1} at {v1} {sp} and {a2} at {v2} {sp}. "], kw) + tail.format(**kw)
            steps = [fmt(rng, ["Closing speed: {v1} + {v2} = {cs} {sp}.", "Together they close {v1} + {v2} = {cs} {U} each hour."], kw),
                     fmt(rng, ["Time to meet: {Df} ÷ {cs} = {Tf} hours.", "{Df} ÷ {cs} = {Tf} h until they meet."], kw)]
            if ask_d:
                steps.append(fmt(rng, ["{A1} covers {v1} × {Tf} = {d1} {U}.", "Distance for {a1}: {v1} × {Tf} = {d1} {U}."], kw))
        else:
            b1, b2 = a1[1:], a2[1:]
            kw.update(b1=b1, b2=b2)
            tail = "相遇时{b1}行驶了多少千米？" if ask_d else "经过几小时两车相遇？"
            if "船" in a1 or "船" in a2:
                tail = tail.replace("两车", "两者")
            q = fmt(rng, ["甲、乙两地相距{Df}千米。{a1}和{a2}同时从两地出发，相向而行，{b1}每小时行{v1}千米，{b2}每小时行{v2}千米。",
                          "{a1}从甲地开往乙地，{a2}同时从乙地开往甲地。两地相距{Df}千米，{b1}的速度是每小时{v1}千米，{b2}的速度是每小时{v2}千米。"], kw) + tail.format(**kw)
            steps = [fmt(rng, ["速度和：{v1} + {v2} = {cs}（千米/时）。", "每小时共行 {v1} + {v2} = {cs}（千米）。"], kw),
                     fmt(rng, ["相遇时间：{Df} ÷ {cs} = {Tf}（小时）。", "{Df} ÷ {cs} = {Tf}（小时）。"], kw)]
            if ask_d:
                steps.append(fmt(rng, ["{b1}行驶了 {v1} × {Tf} = {d1}（千米）。"], kw))
        return mk("speed", "math_grade", lang, q, "num", d1 if ask_d else Tf, steps, unit=U if ask_d else ("hours" if en else "小时"), variant=v_)
    if v_ == "catch":
        v1 = rng.randint(3, 40)
        v2 = v1 + rng.randint(2, 30)
        h = ch(rng, (1, 2, 3, F(1, 2), F(3, 2)))
        g = v1 * h
        t = g / (v2 - v1)
        if not is_dec(t, 2) or g.denominator != 1:
            return None
        cs, H, G, Tf = v2 - v1, num(h), num(g), num(t)
        if en:
            n1, n2 = en_names(rng, 2)
            kw = dict(locals())
            q = fmt(rng, ["{n1} sets off along a trail at {v1} {sp}. {H} hours later, {n2} starts from the same point along the same trail at {v2} {sp}. How many hours after starting does {n2} catch up?",
                          "A delivery van leaves the depot at {v1} {sp}. {H} hours later a second van follows the same route at {v2} {sp}. How long does the second van take to catch up?"], kw)
            steps = [fmt(rng, ["Head start: {v1} × {H} = {G} {U}.", "Lead when the chase begins: {v1} × {H} = {G} {U}."], kw),
                     fmt(rng, ["Gap closes at {v2} − {v1} = {cs} {sp}.", "Closing speed: {v2} − {v1} = {cs} {sp}."], kw),
                     fmt(rng, ["Time: {G} ÷ {cs} = {Tf} hours.", "{G} ÷ {cs} = {Tf} h."], kw)]
        else:
            kw = dict(locals())
            q = fmt(rng, ["一辆货车从仓库出发，每小时行{v1}千米。{H}小时后，一辆轿车从同一地点出发沿同一路线追赶，每小时行{v2}千米。轿车出发后几小时能追上货车？",
                          "{nm}从家出发去郊外，每小时行{v1}千米。{H}小时后，爸爸沿同一条路开车去追，每小时行{v2}千米。爸爸出发后几小时能追上{nm}？"], kw)
            steps = [fmt(rng, ["先出发的一方领先：{v1} × {H} = {G}（千米）。", "追及路程：{v1} × {H} = {G}（千米）。"], kw),
                     fmt(rng, ["速度差：{v2} − {v1} = {cs}（千米/时）。"], kw),
                     fmt(rng, ["追及时间：{G} ÷ {cs} = {Tf}（小时）。", "{G} ÷ {cs} = {Tf}（小时）。"], kw)]
        return mk("speed", "math_grade", lang, q, "num", Tf, steps, unit="hours" if en else "小时", variant=v_)
    # round trip
    v1, v2 = rng.randrange(30, 100, 5), rng.randrange(30, 100, 5)
    if v1 == v2:
        return None
    L = v1 * v2 // math.gcd(v1, v2)
    D = L * rng.randint(1, 3)
    if D > 600:
        D = L
    if D > 600:
        return None
    t1, t2 = F(D, v1), F(D, v2)
    tt = t1 + t2
    if not (is_dec(t1, 2) and is_dec(t2, 2)):
        return None
    T1, T2, TT = num(t1), num(t2), num(tt)
    kw = dict(locals())
    if en:
        q = fmt(rng, ["{nm} drives to a city {D} {U} away at {v1} {sp} and returns along the same road at {v2} {sp}. How many hours does the round trip take?",
                      "A courier travels {D} {U} to a warehouse at {v1} {sp} and comes back at {v2} {sp}. What is the total driving time in hours?"], kw)
        steps = [fmt(rng, ["Going: {D} ÷ {v1} = {T1} h.", "Outbound time: {D} ÷ {v1} = {T1} hours."], kw),
                 fmt(rng, ["Returning: {D} ÷ {v2} = {T2} h.", "Return time: {D} ÷ {v2} = {T2} hours."], kw),
                 fmt(rng, ["Total: {T1} + {T2} = {TT} hours.", "Round trip: {T1} + {T2} = {TT} h."], kw)]
    else:
        q = fmt(rng, ["{nm}一家开车去相距{D}千米的城市，去时每小时行驶{v1}千米，返回时每小时行驶{v2}千米。往返一共用了多少小时？",
                      "一辆货车从工厂开往{D}千米外的仓库，去时速度是每小时{v1}千米，回来时速度是每小时{v2}千米。往返共用多少小时？"], kw)
        steps = [fmt(rng, ["去时：{D} ÷ {v1} = {T1}（小时）。"], kw), fmt(rng, ["返回：{D} ÷ {v2} = {T2}（小时）。"], kw),
                 fmt(rng, ["共用：{T1} + {T2} = {TT}（小时）。", "往返时间：{T1} + {T2} = {TT}（小时）。"], kw)]
    return mk("speed", "math_grade", lang, q, "num", TT, steps, unit="hours" if en else "小时", variant=v_)


# =============================================================================================================== 4. work rates / tanks
WORK_PAIRS = [(a, b) for a in range(2, 31) for b in range(a + 1, 31) if (F(a * b, a + b) * 60).denominator == 1]
EN_JOBS = ["paint the fence", "mow the lawn", "clean the community hall", "weed the vegetable garden", "assemble the new shelves",
           "sort the library returns", "wash all the windows", "stack the firewood", "type up the meeting notes", "pack the boxes for the move",
           "grade the class essays", "rake the leaves in the park"]
ZH_JOBS = [("整理这批图书", "小时"), ("粉刷这面围墙", "小时"), ("打扫完体育馆", "小时"), ("录入这份资料", "小时"), ("修完这段公路", "天"),
           ("加工这批零件", "天"), ("铺完这条管道", "天"), ("收割这片麦田", "天")]


def g_work(rng, lang):
    v_ = ch(rng, ("together", "together", "reverse", "tank_leak", "tank_two", "machines"))
    en = lang == "en"
    if v_ in ("together", "reverse"):
        a, b = ch(rng, WORK_PAIRS)
        if rng.random() < 0.5:
            a, b = b, a
        t = F(a * b, a + b)
        if v_ == "reverse" and not is_dec(t, 2):
            return None
        s = F(1, a) + F(1, b)
        S, Tf = fr(s), num(t) if is_dec(t, 2) else fr(t)
        if en:
            n1, n2 = en_names(rng, 2)
            job = ch(rng, EN_JOBS)
            unitw = "hours"
        else:
            if rng.random() < 0.5:
                n1, n2 = zh_names(rng, 2)
            else:
                n1, n2 = ch(rng, [("甲队", "乙队"), ("甲工程队", "乙工程队"), ("师傅", "徒弟"), ("甲", "乙")])
            job, unitw = ch(rng, ZH_JOBS)
        if v_ == "together":
            ask_min = not is_dec(t, 2) or (en and t.denominator != 1 and rng.random() < 0.5)
            if not en and unitw == "天":
                if not is_dec(t, 1):
                    return None
                ask_min = False
            mins = t * 60
            Mf = num(mins)
            kw = dict(locals())
            if en:
                kw["uw"] = "minutes" if ask_min else "hours"
                q = fmt(rng, ["{n1} can {job} alone in {a} hours, and {n2} can do it alone in {b} hours. Working together, how many {uw} will it take them?",
                              "Working alone, {n1} needs {a} hours to {job}; {n2} needs {b} hours. If they work together at these rates, how many {uw} does the job take?",
                              "It takes {n1} {a} hours to {job} and {n2} {b} hours to do the same job. How many {uw} would it take the two of them together?"], kw)
                steps = [fmt(rng, ["{n1} does 1/{a} of the job per hour and {n2} does 1/{b}.", "Hourly rates: 1/{a} and 1/{b} of the job."], kw),
                         fmt(rng, ["Together: 1/{a} + 1/{b} = {S} of the job per hour.", "Combined rate: 1/{a} + 1/{b} = {S} per hour."], kw),
                         fmt(rng, ["Time: 1 ÷ ({S}) = {Tf} hours.", "The job takes 1 ÷ ({S}) = {Tf} hours."], kw)]
                if ask_min:
                    steps.append(fmt(rng, ["{Tf} hours × 60 = {Mf} minutes.", "In minutes: {Tf} × 60 = {Mf}."], kw))
                unit = kw["uw"]
            else:
                kw["uw"] = "分钟" if ask_min else unitw
                q = fmt(rng, ["{n1}单独{job}要{a}{unitw}，{n2}单独做要{b}{unitw}。两人合作，需要多少{uw}完成？",
                              "{job}，{n1}单独完成需要{a}{unitw}，{n2}单独完成需要{b}{unitw}。如果{n1}和{n2}合作，多少{uw}可以完成？",
                              "一项任务是{job}。{n1}独做{a}{unitw}完成，{n2}独做{b}{unitw}完成，两人合做几{uw}完成？"], kw)
                kw["per"] = "每" + ("天" if unitw == "天" else "小时")
                steps = [fmt(rng, ["把工作总量看作1，{n1}{per}完成1/{a}，{n2}{per}完成1/{b}。", "{n1}的工作效率是1/{a}，{n2}的工作效率是1/{b}。"], kw),
                         fmt(rng, ["合作效率：1/{a} + 1/{b} = {S}。", "两人{per}共完成 1/{a} + 1/{b} = {S}。"], kw),
                         fmt(rng, ["合作时间：1 ÷ ({S}) = {Tf}（{unitw}）。", "1 ÷ ({S}) = {Tf}（{unitw}）。"], kw)]
                if ask_min:
                    steps.append(fmt(rng, ["{Tf}小时 = {Tf} × 60 = {Mf}（分钟）。"], kw))
                unit = kw["uw"]
            return mk("work", "math_grade", lang, q, "num", Mf if ask_min else num(t), steps, unit=unit, variant=v_)
        # reverse: know a and t, find b
        if not en and unitw == "天" and not is_dec(t, 1):
            return None
        rb = F(1) / t - F(1, a)
        kw = dict(locals(), Rb=fr(rb), Ta=fr(F(1) / t))
        if en:
            q = fmt(rng, ["Together, {n1} and {n2} can {job} in {Tf} hours. {n1} alone takes {a} hours. How many hours would {n2} take alone?",
                          "{n1} and {n2} working together {job} in {Tf} hours. Working alone, {n1} needs {a} hours. How long, in hours, would {n2} need alone?"], kw)
            steps = [fmt(rng, ["Combined rate: 1 ÷ {Tf} = {Ta} of the job per hour.", "Together they do 1 ÷ {Tf} = {Ta} per hour."], kw),
                     fmt(rng, ["{n2}'s rate: {Ta} − 1/{a} = 1/{b}.", "Subtract {n1}'s rate: {Ta} − 1/{a} = 1/{b}."], kw),
                     fmt(rng, ["So {n2} alone needs {b} hours.", "{n2} needs 1 ÷ (1/{b}) = {b} hours."], kw)]
            unit = "hours"
        else:
            q = fmt(rng, ["{job}，{n1}和{n2}合作需要{Tf}{unitw}完成，{n1}单独做需要{a}{unitw}。{n2}单独做需要多少{unitw}？",
                          "{n1}、{n2}合做{Tf}{unitw}可以{job}，已知{n1}独做要{a}{unitw}，{n2}独做要几{unitw}？"], kw)
            steps = [fmt(rng, ["合作效率：1 ÷ {Tf} = {Ta}。"], kw), fmt(rng, ["{n2}的效率：{Ta} − 1/{a} = 1/{b}。"], kw),
                     fmt(rng, ["{n2}单独做需要 1 ÷ (1/{b}) = {b}（{unitw}）。"], kw)]
            unit = unitw
        assert rb == F(1, b)
        return mk("work", "math_grade", lang, q, "num", str(b), steps, unit=unit, variant=v_)
    if v_ in ("tank_leak", "tank_two"):
        r1 = rng.randint(6, 40)
        r2 = rng.randint(2, r1 - 2) if v_ == "tank_leak" else rng.randint(3, 40)
        net = r1 - r2 if v_ == "tank_leak" else r1 + r2
        mins = rng.randint(5, 60)
        start = 0
        V = net * mins
        if rng.random() < 0.3:
            start = net * rng.randint(1, mins - 1) if mins > 2 else 0
            V = V + start
        sym = "−" if v_ == "tank_leak" else "+"
        need = V - start
        kw = dict(locals())
        if en:
            pre = "" if not start else " It already holds {start} liters.".format(start=start)
            kw["pre"] = pre
            if v_ == "tank_leak":
                q = fmt(rng, ["A tank holds {V} liters.{pre} An inlet pipe adds {r1} liters per minute while a leak drains {r2} liters per minute. How many minutes until the tank is full?",
                              "A rain barrel has a capacity of {V} liters.{pre} Water flows in at {r1} liters per minute but leaks out at {r2} liters per minute. How many minutes does it take to fill?"], kw)
            else:
                q = fmt(rng, ["A pool holds {V} liters.{pre} Two hoses fill it, one at {r1} liters per minute and the other at {r2} liters per minute. How many minutes does it take to fill the pool?",
                              "Two pipes pour water into a {V}-liter tank at {r1} and {r2} liters per minute.{pre} How many minutes until the tank is full?"], kw)
            steps = [fmt(rng, ["Net rate: {r1} {sym} {r2} = {net} liters per minute.", "Each minute the level rises by {r1} {sym} {r2} = {net} liters."], kw)]
            if start:
                steps.append(fmt(rng, ["Still needed: {V} − {start} = {need} liters.", "Water to add: {V} − {start} = {need} liters."], kw))
            steps.append(fmt(rng, ["Time: {need} ÷ {net} = {mins} minutes.", "{need} ÷ {net} = {mins} minutes."], kw))
            unit = "minutes"
        else:
            pre = "" if not start else "水箱里原有水{start}升，".format(start=start)
            kw["pre"] = pre
            if v_ == "tank_leak":
                q = fmt(rng, ["一个水箱的容积是{V}升，{pre}进水管每分钟注水{r1}升，排水管每分钟排水{r2}升。两管同时打开，几分钟能把水箱注满？",
                              "一个蓄水池能装水{V}升。{pre}现在同时打开进水管和出水管，进水管每分钟进水{r1}升，出水管每分钟出水{r2}升，多少分钟能注满？"], kw)
            else:
                q = fmt(rng, ["一个水箱的容积是{V}升，{pre}甲管每分钟注水{r1}升，乙管每分钟注水{r2}升。两管同时注水，几分钟能注满？",
                              "用两根水管同时往容积为{V}升的水池里注水，{pre}一根每分钟注水{r1}升，另一根每分钟注水{r2}升，需要多少分钟注满？"], kw)
            steps = [fmt(rng, ["每分钟实际注水：{r1} {sym} {r2} = {net}（升）。"], kw)]
            if start:
                steps.append(fmt(rng, ["还需注水：{V} − {start} = {need}（升）。"], kw))
            steps.append(fmt(rng, ["所需时间：{need} ÷ {net} = {mins}（分钟）。", "{need} ÷ {net} = {mins}（分钟）。"], kw))
            unit = "分钟"
        return mk("work", "math_grade", lang, q, "num", str(mins), steps, unit=unit, variant=v_)
    # machines (proportional)
    r = rng.randint(5, 60)
    m1, h1 = rng.randint(2, 8), rng.randint(2, 10)
    m2, h2 = rng.randint(2, 12), rng.randint(2, 12)
    if (m1, h1) == (m2, h2):
        return None
    N1, N2 = r * m1 * h1, r * m2 * h2
    mh = m1 * h1
    kw = dict(locals())
    if en:
        thing = ch(rng, ["bottles", "bricks", "loaves", "parts", "boxes", "T-shirts", "toy blocks"])
        kw["thing"] = thing
        q = fmt(rng, ["{m1} identical machines make {N1} {thing} in {h1} hours. At the same rate, how many {thing} will {m2} machines make in {h2} hours?",
                      "A factory finds that {m1} machines produce {N1} {thing} in {h1} hours. How many {thing} would {m2} such machines produce in {h2} hours?"], kw)
        steps = [fmt(rng, ["Per machine per hour: {N1} ÷ ({m1} × {h1}) = {r}.", "One machine makes {N1} ÷ {mh} = {r} {thing} per hour."], kw),
                 fmt(rng, ["{m2} machines for {h2} hours: {r} × {m2} × {h2} = {N2}.", "Output: {r} × {m2} × {h2} = {N2} {thing}."], kw)]
        unit = None
    else:
        thing, mw = ch(rng, [("零件", "个"), ("矿泉水", "瓶"), ("砖", "块"), ("面包", "个"), ("T恤衫", "件"), ("纸箱", "个")])
        kw.update(thing=thing, mw=mw)
        q = fmt(rng, ["{m1}台机器{h1}小时生产{thing}{N1}{mw}。照这样计算，{m2}台同样的机器{h2}小时能生产多少{mw}？",
                      "工厂里{m1}台相同的机器{h1}小时可以加工{N1}{mw}{thing}。如果用{m2}台这样的机器工作{h2}小时，可以加工多少{mw}？"], kw)
        steps = [fmt(rng, ["每台每小时：{N1} ÷ {m1} ÷ {h1} = {r}（{mw}）。", "一台机器一小时生产 {N1} ÷ ({m1} × {h1}) = {r}（{mw}）。"], kw),
                 fmt(rng, ["{m2}台{h2}小时：{r} × {m2} × {h2} = {N2}（{mw}）。"], kw)]
        unit = mw
    return mk("work", "math_grade", lang, q, "num", str(N2), steps, unit=unit, variant=v_)


# =============================================================================================================== 5. percent word problems
EN_THINGS = ["jacket", "pair of sneakers", "backpack", "desk lamp", "blender", "bicycle helmet", "desk chair", "board game", "pair of headphones",
             "coffee maker", "suitcase", "tent", "winter coat", "rice cooker", "skateboard", "printer"]
ZH_THINGS = [("外套", "件"), ("运动鞋", "双"), ("书包", "个"), ("台灯", "盏"), ("电饭煲", "个"), ("自行车", "辆"), ("书桌", "张"),
             ("耳机", "副"), ("行李箱", "个"), ("羽毛球拍", "副"), ("电风扇", "台"), ("毛衣", "件"), ("篮球", "个"), ("保温杯", "个")]
ZHE = {10: "九", 15: "八五", 20: "八", 25: "七五", 30: "七", 35: "六五", 40: "六", 50: "五", 60: "四", 70: "三"}
EN_GROW = [("A town's population", "people", 2000, 90000, 100, True), ("The monthly rent on an apartment", "dollars", 600, 3000, 50, False),
           ("A website's daily visitors", "visitors", 1000, 50000, 100, True), ("The price of a concert ticket", "dollars", 20, 200, 4, False),
           ("A farm's apple harvest", "kg", 500, 20000, 100, True), ("A school's enrollment", "students", 200, 3000, 20, True),
           ("The number of members in a running club", "members", 40, 600, 20, True)]
ZH_GROW = [("某镇去年有人口{V}人，今年比去年{dir}了{p}%。今年有人口多少人？", "人"),
           ("{nm}家上个月的电费是{V}元，这个月比上个月{dir}了{p}%。这个月的电费是多少元？", "元"),
           ("一个果园去年产苹果{V}千克，今年比去年{dir}{p}%。今年产苹果多少千克？", "千克"),
           ("一家工厂原来每天生产零件{V}个，现在每天的产量比原来{dir}了{p}%。现在每天生产零件多少个？", "个"),
           ("学校图书馆原有图书{V}本，今年图书数量{dir}了{p}%。现在有图书多少本？", "本")]
EN_RATIO_CTX = [("{nm} answered {x} of the {y} quiz questions correctly. What percent did {he} get right?", "{x} ÷ {y}"),
                ("Of the {y} seeds {nm} planted, {x} sprouted. What percent of the seeds sprouted?", "{x} ÷ {y}"),
                ("A basketball player made {x} of {y} free throws. What percent of the free throws did she make?", "{x} ÷ {y}"),
                ("{x} of the {y} students in a club are in sixth grade. What percent of the club is that?", "{x} ÷ {y}"),
                ("A bakery sold {x} of the {y} pies it baked today. What percent of the pies were sold?", "{x} ÷ {y}")]
ZH_RATIO_CTX = ["{nm}做了{y}道口算题，做对了{x}道，正确率是百分之多少？", "实验小组种了{y}粒种子，发芽了{x}粒，发芽率是百分之多少？",
                "六年级一班有{y}人，今天出勤{x}人，出勤率是百分之多少？", "一批零件共{y}个，经检验合格的有{x}个，合格率是百分之多少？",
                "{nm}投篮{y}次，投中{x}次，命中率是百分之多少？"]


def g_percent(rng, lang):
    v_ = ch(rng, ("sale", "sale", "saved", "tax", "grow", "grow", "ratio", "of", "of", "reverse"))
    en = lang == "en"
    if en:
        nm, he, his = en_person(rng)
    else:
        nm = zh_name(rng)
    if v_ == "of":
        p = ch(rng, (5, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 80, 90, 120, 150, 2.5, 7.5, 12.5))
        p = F(str(p))
        N = rng.randrange(20, 2000, ch(rng, (1, 2, 4, 5, 10)))
        r = N * p / 100
        if not is_dec(r, 2):
            return None
        Pf, R = num(p), num(r)
        kw = dict(locals())
        if en:
            q = fmt(rng, ["What is {Pf}% of {N}?", "Find {Pf}% of {N}.", "Calculate {Pf} percent of {N}.", "How much is {Pf}% of {N}?"], kw)
            steps = [] if rng.random() < 0.6 else [fmt(rng, ["{N} × {Pf}% = {R}.", "{N} × {Pf}/100 = {R}."], kw)]
        else:
            q = fmt(rng, ["{N}的{Pf}%是多少？", "求{N}的{Pf}%是多少。", "计算{N}乘{Pf}%的结果。", "{N}的百分之{Pf}是多少？"], kw)
            steps = [] if rng.random() < 0.6 else [fmt(rng, ["{N} × {Pf}% = {R}。"], kw)]
        return mk("percent", "math_grade", lang, q, "num", R, steps, diff="easy", variant=v_)
    if v_ in ("sale", "saved", "reverse"):
        d = ch(rng, sorted(ZHE))
        if en:
            P = F(rng.randrange(8, 500, ch(rng, (1, 2, 5))))
            thing = ch(rng, EN_THINGS)
        else:
            P = F(rng.randrange(20, 2000, ch(rng, (2, 5, 10))))
            thing, mw = ch(rng, ZH_THINGS)
        S = P * (100 - d) / 100
        off = P * d / 100
        if not is_dec(S, 2 if en else 1):
            return None
        keep = 100 - d
        fm = money_fmt(lang, [P, S, off])
        Pf, Sf, Of = fm(P), fm(S), fm(off)
        z = ZHE[d]
        kw = dict(locals())
        if v_ == "sale":
            if en:
                q = fmt(rng, ["A {thing} originally priced at {Pf} is on sale for {d}% off. What is the sale price?",
                              "{nm} buys a {thing} marked {Pf} during a {d}%-off sale. How much does {he} pay?",
                              "During a clearance event every {thing} is {d}% off. If the regular price is {Pf}, what does it cost now?",
                              "A store takes {d}% off a {thing} that normally sells for {Pf}. Find the discounted price."], kw)
                steps = [fmt(rng, ["Paying {keep}% of the price: {Pf} × {keep}% = {Sf}.", "Discount: {Pf} × {d}% = {Of}; price: {Pf} − {Of} = {Sf}."], kw)]
            else:
                q = fmt(rng, ["一{mw}{thing}原价{Pf}元，现在打{z}折出售，现价多少元？",
                              "商场搞促销，{thing}一律打{z}折。{nm}买了一{mw}原价{Pf}元的{thing}，实际付了多少元？",
                              "一{mw}{thing}原价{Pf}元，现价比原价降低了{d}%，现价是多少元？",
                              "{thing}原价每{mw}{Pf}元，现在按{z}折出售，{nm}买一{mw}要付多少元？"], kw)
                if "降低" in q:
                    steps = [fmt(rng, ["现价是原价的 1 − {d}% = {keep}%。"], kw), fmt(rng, ["{Pf} × {keep}% = {Sf}（元）。"], kw)]
                else:
                    steps = [fmt(rng, ["打{z}折就是按原价的{keep}%出售。"], kw), fmt(rng, ["现价：{Pf} × {keep}% = {Sf}（元）。", "{Pf} × {keep}% = {Sf}（元）。"], kw)]
            ans = S
            if rng.random() < 0.25:
                wr = [fm(off), fm(P * (100 + d) / 100) if is_dec(P * (100 + d) / 100, 2) else fm(P + 1), fm(P - d) if P > d else fm(P + d), fm(S + 1)]
                if not en:
                    wr = [w + "元" for w in wr]
                    cor = Sf + "元"
                else:
                    cor = Sf
                chs, gi = make_mc(rng, cor, wr)
                if chs:
                    return mk("percent", "math_grade", lang, q, "mc", gi, steps, choices=chs, variant=v_ + "_mc")
        elif v_ == "saved":
            if en:
                q = fmt(rng, ["A {thing} regularly costs {Pf}. With a {d}% discount, how much money is saved?",
                              "{nm} gets {d}% off a {thing} listed at {Pf}. How much does {he} save?"], kw)
                steps = [fmt(rng, ["Savings: {Pf} × {d}% = {Of}.", "{d}% of {Pf} = {Of}."], kw)]
            else:
                q = fmt(rng, ["一{mw}{thing}原价{Pf}元，打{z}折后便宜了多少元？", "{nm}买了一{mw}原价{Pf}元的{thing}，商店打{z}折，{nm}省了多少钱？"], kw)
                steps = [fmt(rng, ["打{z}折，便宜了原价的 100% − {keep}% = {d}%。"], kw), fmt(rng, ["{Pf} × {d}% = {Of}（元）。"], kw)]
            ans = off
        else:
            if en:
                q = fmt(rng, ["After a {d}% discount, a {thing} costs {Sf}. What was its original price?",
                              "{nm} paid {Sf} for a {thing} that was {d}% off. What was the price before the discount?"], kw)
                steps = [fmt(rng, ["{Sf} is {keep}% of the original price.", "The sale price is {keep}% of the original."], kw),
                         fmt(rng, ["Original: {Sf} ÷ {keep}% = {Pf}.", "{Sf} ÷ {keep}% = {Pf}."], kw)]
            else:
                q = fmt(rng, ["一{mw}{thing}打{z}折后是{Sf}元，原价是多少元？", "{nm}按{z}折买了一{mw}{thing}，付了{Sf}元。这{mw}{thing}原价多少元？"], kw)
                steps = [fmt(rng, ["打{z}折，现价是原价的{keep}%。"], kw), fmt(rng, ["原价：{Sf} ÷ {keep}% = {Pf}（元）。"], kw)]
            ans = P
        return mk("percent", "math_grade", lang, q, "num", num(ans), steps, unit="dollars" if en else "元", variant=v_)
    if v_ == "tax":
        t = ch(rng, (5, 6, 8, 10, 15, 18, 20)) if en else ch(rng, (5, 6, 8, 10, 15))
        P = F(rng.randrange(10, 400, ch(rng, (1, 2, 5)))) if en else F(rng.randrange(50, 2000, 10))
        tx = P * t / 100
        tot = P + tx
        if not is_dec(tot, 2):
            return None
        fm = money_fmt(lang, [P, tx, tot])
        Pf, Xf, Tf = fm(P), fm(tx), fm(tot)
        kw = dict(locals())
        if en:
            if t >= 15:
                q = fmt(rng, ["{nm}'s restaurant bill is {Pf} and {he} leaves a {t}% tip. How much does {he} pay in total?",
                              "A dinner costs {Pf}. Including a {t}% tip, what is the total?"], kw)
            else:
                q = fmt(rng, ["A {thing} costs {Pf} before tax. With {t}% sales tax, what is the total price?".replace("{thing}", ch(rng, EN_THINGS)),
                              "{nm} buys items totaling {Pf}. Sales tax is {t}%. How much does {he} pay altogether?"], kw)
            steps = [fmt(rng, ["Extra: {Pf} × {t}% = {Xf}.", "{t}% of {Pf} is {Xf}."], kw), fmt(rng, ["Total: {Pf} + {Xf} = {Tf}.", "{Pf} + {Xf} = {Tf}."], kw)]
        else:
            q = fmt(rng, ["一家餐厅另收{t}%的服务费。{nm}一家点菜共花了{Pf}元，加上服务费一共要付多少元？",
                          "{nm}在酒店订了一桌饭菜，菜价{Pf}元，另加{t}%的服务费，一共需要付多少元？"], kw)
            steps = [fmt(rng, ["服务费：{Pf} × {t}% = {Xf}（元）。"], kw), fmt(rng, ["一共：{Pf} + {Xf} = {Tf}（元）。", "{Pf} + {Xf} = {Tf}（元）。"], kw)]
        return mk("percent", "math_grade", lang, q, "num", num(tot), steps, unit="dollars" if en else "元", variant=v_)
    if v_ == "grow":
        p = ch(rng, (5, 10, 12, 15, 20, 25, 30, 40, 50))
        up = rng.random() < 0.6
        k = 100 + p if up else 100 - p
        if en:
            ctx, unit, lo, hi, st, integral = ch(rng, EN_GROW)
            V = rng.randrange(lo, hi + 1, st)
        else:
            tmpl, unit = ch(rng, ZH_GROW)
            V = rng.randrange(100, 20000, ch(rng, (20, 50, 100)))
            integral = unit != "元"
        new = F(V * k, 100)
        ch_ = F(V * p, 100)
        if (integral and new.denominator != 1) or not is_dec(new, 2):
            return None
        dirw = ("increases" if up else "decreases") if en else ("增加" if up else "减少")
        sym = "+" if up else "−"
        money = unit == "dollars"
        fm = money_fmt("en", [V, new, ch_]) if money else num
        Vf, Nf, Cf = fm(V), fm(new), fm(ch_)
        kw = dict(locals(), dir=dirw)
        if en:
            uu = "" if money else " " + unit
            kw["uu"] = uu
            q = fmt(rng, ["{ctx} is {Vf}{uu}. If it {dir} by {p}%, what is the new value?",
                          "{ctx} was {Vf}{uu} last year and {dir} by {p}% this year. What is it now?"], kw)
            q = q.replace("{ctx}", ctx)
            steps = [fmt(rng, ["Change: {Vf} × {p}% = {Cf}.", "{p}% of {Vf} is {Cf}."], kw), fmt(rng, ["New value: {Vf} {sym} {Cf} = {Nf}.", "{Vf} {sym} {Cf} = {Nf}."], kw)]
            if rng.random() < 0.4:
                steps = [fmt(rng, ["New value: {Vf} × {k}% = {Nf}.", "Multiply by {k}%: {Vf} × {k}% = {Nf}."], kw)]
            if rng.random() < 0.2:
                wr = [fm(F(V * (100 - p if up else 100 + p), 100)) if is_dec(F(V * (100 - p if up else 100 + p), 100), 2) else fm(V + 1),
                      fm(ch_), fm(V + p if up else V - p), fm(new + (1 if not money else F(1)))]
                chs, gi = make_mc(rng, Nf, wr)
                if chs:
                    return mk("percent", "math_grade", lang, q, "mc", gi, steps, choices=chs, variant="grow_mc")
            return mk("percent", "math_grade", lang, q, "num", num(new), steps, unit=unit if unit != "visitors" else None, variant=v_)
        q = tmpl.format(V=V, p=p, nm=nm, dir=dirw)
        steps = [fmt(rng, ["{dir}了：{Vf} × {p}% = {Cf}（{unit}）。"], kw), fmt(rng, ["现在：{Vf} {sym} {Cf} = {Nf}（{unit}）。"], kw)]
        if rng.random() < 0.4:
            steps = [fmt(rng, ["现在是原来的 100% {sym} {p}% = {k}%。"], kw), fmt(rng, ["{Vf} × {k}% = {Nf}（{unit}）。"], kw)]
        return mk("percent", "math_grade", lang, q, "num", num(new), steps, unit=unit, variant=v_)
    # ratio: what percent
    y = ch(rng, (8, 10, 16, 20, 24, 25, 32, 40, 48, 50, 60, 80, 120, 200, 250, 400, 500))
    x = rng.randint(1, y - 1)
    pc = F(x * 100, y)
    if not is_dec(pc, 1):
        return None
    Pc, ratio = num(pc), num(F(x, y)) if is_dec(F(x, y), 4) else None
    if ratio is None:
        return None
    kw = dict(locals())
    if en:
        tm, _ = ch(rng, EN_RATIO_CTX)
        q = tm.format(**kw)
        steps = [fmt(rng, ["{x} ÷ {y} = {ratio} = {Pc}%.", "Fraction correct: {x}/{y} = {ratio}, which is {Pc}%."], kw)]
    else:
        q = ch(rng, ZH_RATIO_CTX).format(**kw)
        steps = [fmt(rng, ["{x} ÷ {y} × 100% = {Pc}%。", "{x} ÷ {y} = {ratio} = {Pc}%。"], kw)]
    return mk("percent", "math_grade", lang, q, "num", Pc, steps, unit="%", variant=v_)


# =============================================================================================================== 6. ratio & sharing
EN_PAIRS_GROUPS = [("boys", "girls", "a chess club", "members"), ("cats", "dogs", "an animal shelter", "animals"),
                   ("red marbles", "blue marbles", "a jar", "marbles"), ("adults", "children", "a concert", "people"),
                   ("fiction books", "nonfiction books", "a classroom library", "books"), ("sedans", "trucks", "a parking lot", "vehicles"),
                   ("oak trees", "maple trees", "a park", "trees")]
ZH_PAIRS_GROUPS = [("男生", "女生", "合唱团", "人"), ("红球", "白球", "盒子", "个"), ("故事书", "科技书", "班级图书角", "本"),
                   ("鸡", "鸭", "养殖场", "只"), ("杨树", "柳树", "公园", "棵"), ("大人", "小孩", "电影院", "人")]


def coprime_pair(rng, lo=1, hi=9):
    while True:
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        if a != b and math.gcd(a, b) == 1:
            return a, b


def g_ratio(rng, lang):
    v_ = ch(rng, ("share", "share", "three", "known", "recipe", "mix"))
    en = lang == "en"
    if v_ == "share":
        a, b = coprime_pair(rng)
        k = rng.randint(2, 200 // (a + b) + 5)
        T = k * (a + b)
        A, B = k * a, k * b
        ask = ch(rng, ("first", "second", "diff", "larger"))
        ans = {"first": A, "second": B, "diff": abs(A - B), "larger": max(A, B)}[ask]
        ab = a + b
        kw = dict(locals())
        if en:
            n1, n2 = en_names(rng, 2)
            kw.update(n1=n1, n2=n2)
            ctxs = ["{n1} and {n2} share ${T} in the ratio {a}:{b}.", "A prize of ${T} is split between {n1} and {n2} in the ratio {a}:{b}.",
                    "{n1} and {n2} divide {T} stickers in the ratio {a}:{b}.", "A {T}-meter rope is cut into two pieces, for {n1} and {n2}, in the ratio {a}:{b}."]
            ci = rng.randrange(len(ctxs))
            unit = ("dollars", "dollars", None, "m")[ci]
            qs = {"first": "How much does {n1} get?" if ci < 2 else "How much does {n1} get?",
                  "second": "What is {n2}'s share?", "diff": "How much more does one of them get than the other?",
                  "larger": "What is the larger share?"}
            q = ctxs[ci].format(**kw) + " " + qs[ask].format(**kw)
            if ci == 2:
                q = q.replace("How much does", "How many stickers does").replace("How much more does one of them get", "How many more stickers does one of them get")
            steps = [fmt(rng, ["Total parts: {a} + {b} = {ab}.", "There are {a} + {b} = {ab} parts."], kw),
                     fmt(rng, ["One part: {T} ÷ {ab} = {k}.", "Each part is {T} ÷ {ab} = {k}."], kw)]
            if ask == "first" or (ask == "larger" and a > b):
                steps.append(fmt(rng, ["{n1}: {a} × {k} = {A}.", "{n1}'s share: {a} × {k} = {A}."], kw))
            elif ask == "second" or ask == "larger":
                steps.append(fmt(rng, ["{n2}: {b} × {k} = {B}.", "{n2}'s share: {b} × {k} = {B}."], kw))
            else:
                kw.update(dd=abs(a - b), hi=max(a, b), lo=min(a, b))
                steps.append(fmt(rng, ["Difference: ({hi} − {lo}) × {k} = {dd} × {k} = {ans}.", "The shares differ by {dd} parts: {dd} × {k} = {ans}."], kw))
        else:
            n1, n2 = zh_names(rng, 2)
            kw.update(n1=n1, n2=n2)
            ci = rng.randrange(4)
            ctx = ["{n1}和{n2}按{a}:{b}分{T}元奖金，", "把{T}本故事书按{a}:{b}分给{n1}和{n2}，", "{n1}和{n2}合作完成一项任务，共得报酬{T}元，按{a}:{b}分配，",
                   "一根长{T}米的绳子剪成两段，{n1}和{n2}各拿一段，长度比是{a}:{b}，"][ci].format(**kw)
            unit = ("元", "本", "元", "米")[ci]
            qs = {"first": "{n1}分得多少{u}？", "second": "{n2}分得多少{u}？", "diff": "两人分得的相差多少{u}？", "larger": "较多的一份是多少{u}？"}
            if ci == 3:
                qs = {"first": "{n1}的那段长多少米？", "second": "{n2}的那段长多少米？", "diff": "两段相差多少米？", "larger": "较长的一段长多少米？"}
            q = ctx + qs[ask].format(u=unit, **kw)
            steps = [fmt(rng, ["总份数：{a} + {b} = {ab}。", "一共 {a} + {b} = {ab}（份）。"], kw),
                     fmt(rng, ["每份：{T} ÷ {ab} = {k}。", "一份是 {T} ÷ {ab} = {k}。"], kw)]
            if ask == "first" or (ask == "larger" and a > b):
                steps.append(fmt(rng, ["{n1}：{k} × {a} = {A}。"], kw))
            elif ask == "second" or ask == "larger":
                steps.append(fmt(rng, ["{n2}：{k} × {b} = {B}。"], kw))
            else:
                kw.update(dd=abs(a - b), hi=max(a, b), lo=min(a, b))
                steps.append(fmt(rng, ["相差：{k} × ({hi} − {lo}) = {ans}。", "相差 {dd} 份：{k} × {dd} = {ans}。"], kw))
        return mk("ratio", "math_grade", lang, q, "num", str(ans), steps, unit=unit, variant=v_)
    if v_ == "three":
        while True:
            a, b, c = rng.randint(1, 7), rng.randint(1, 7), rng.randint(1, 7)
            if len({a, b, c}) == 3 and math.gcd(math.gcd(a, b), c) == 1:
                break
        s = a + b + c
        k = rng.randint(2, 60)
        T = k * s
        idx = rng.randrange(3)
        part = (a, b, c)[idx]
        ans = part * k
        kw = dict(locals())
        if en:
            ns = en_names(rng, 3)
            kw.update(n1=ns[0], n2=ns[1], n3=ns[2], who=ns[idx])
            q = fmt(rng, ["{n1}, {n2} and {n3} split {T} trading cards in the ratio {a}:{b}:{c}. How many cards does {who} get?",
                          "Three friends, {n1}, {n2} and {n3}, share a ${T} prize in the ratio {a}:{b}:{c}. How much does {who} receive?",
                          "A garden of {T} plants is divided among {n1}, {n2} and {n3} in the ratio {a}:{b}:{c}. How many plants does {who} get?"], kw)
            unit = "dollars" if "$" in q else None
            steps = [fmt(rng, ["Total parts: {a} + {b} + {c} = {s}.", "{a} + {b} + {c} = {s} parts."], kw),
                     fmt(rng, ["One part: {T} ÷ {s} = {k}.", "Each part is {T} ÷ {s} = {k}."], kw),
                     fmt(rng, ["{who}: {part} × {k} = {ans}.", "{who} gets {part} × {k} = {ans}."], kw)]
        else:
            grade = ("三年级", "四年级", "五年级")
            kw["who"] = grade[idx]
            thing, mw = ch(rng, [("树苗", "棵"), ("图书", "本"), ("练习本", "本"), ("足球", "个")])
            kw.update(thing=thing, mw=mw)
            q = fmt(rng, ["学校把{T}{mw}{thing}按{a}:{b}:{c}分配给三年级、四年级和五年级，{who}分得多少{mw}？",
                          "{T}{mw}{thing}按三、四、五年级人数的比{a}:{b}:{c}进行分配，{who}应分得多少{mw}？"], kw)
            unit = mw
            steps = [fmt(rng, ["总份数：{a} + {b} + {c} = {s}。"], kw), fmt(rng, ["每份：{T} ÷ {s} = {k}（{mw}）。"], kw),
                     fmt(rng, ["{who}：{k} × {part} = {ans}（{mw}）。"], kw)]
        return mk("ratio", "math_grade", lang, q, "num", str(ans), steps, unit=unit, variant=v_)
    if v_ == "known":
        a, b = coprime_pair(rng)
        k = rng.randint(2, 30)
        x, y = a * k, b * k
        ask_total = rng.random() < 0.4
        ans = x + y if ask_total else y
        ab = a + b
        kw = dict(locals())
        if en:
            g1, g2, place, alln = ch(rng, EN_PAIRS_GROUPS)
            kw.update(g1=g1, g2=g2, place=place, alln=alln)
            tail = "How many {alln} are there in total?" if ask_total else "How many {g2} are there?"
            q = fmt(rng, ["In {place}, the ratio of {g1} to {g2} is {a}:{b}. There are {x} {g1}. ", "The ratio of {g1} to {g2} in {place} is {a} to {b}, and there are {x} {g1}. "], kw) + tail.format(**kw)
            steps = [fmt(rng, ["One part: {x} ÷ {a} = {k}.", "{x} {g1} are {a} parts, so one part is {k}."], kw),
                     fmt(rng, ["{g2}: {b} × {k} = {y}.", "There are {b} × {k} = {y} {g2}."], kw)]
            if ask_total:
                steps.append(fmt(rng, ["Total: {x} + {y} = {ans}.", "In all: {x} + {y} = {ans}."], kw))
            unit = None
        else:
            g1, g2, place, mw = ch(rng, ZH_PAIRS_GROUPS)
            kw.update(g1=g1, g2=g2, place=place, mw=mw)
            tail = "一共有多少{mw}？" if ask_total else "{g2}有多少{mw}？"
            q = fmt(rng, ["{place}里{g1}和{g2}的数量比是{a}:{b}，{g1}有{x}{mw}，", "已知{place}里{g1}与{g2}的比是{a}:{b}，其中{g1}有{x}{mw}，"], kw) + tail.format(**kw)
            steps = [fmt(rng, ["每份：{x} ÷ {a} = {k}（{mw}）。"], kw), fmt(rng, ["{g2}：{k} × {b} = {y}（{mw}）。"], kw)]
            if ask_total:
                steps.append(fmt(rng, ["一共：{x} + {y} = {ans}（{mw}）。"], kw))
            unit = mw
        return mk("ratio", "math_grade", lang, q, "num", str(ans), steps, unit=unit, variant=v_)
    if v_ == "recipe":
        c, n = rng.randint(2, 6), ch(rng, (4, 6, 8, 10, 12, 15, 20, 24))
        m = rng.randint(2, 6) * n // ch(rng, (1, 2))
        if m == n or m <= 0:
            return None
        need = F(c * m, n)
        if not is_dec(need, 2):
            return None
        per = F(c, n)
        Nf = num(need)
        kw = dict(locals())
        if en:
            ing, food, u = ch(rng, [("eggs", "pancakes", None), ("cups of flour", "muffins", "cups"), ("tablespoons of butter", "cookies", "tablespoons"),
                                    ("cups of rice", "servings", "cups"), ("potatoes", "servings of soup", None)])
            kw.update(ing=ing, food=food)
            q = fmt(rng, ["A recipe uses {c} {ing} to make {n} {food}. How many {ing} are needed for {m} {food}?",
                          "{c} {ing} make {n} {food}. At the same rate, how many {ing} does it take to make {m} {food}?"], kw)
            steps = [fmt(rng, ["Scale factor: {m} ÷ {n} = {sf}.", "{m} {food} is {sf} times the recipe."], dict(kw, sf=num(F(m, n)) if is_dec(F(m, n), 3) else fr(F(m, n)))),
                     fmt(rng, ["{c} × {sf} = {Nf}.", "{ing}: {c} × {sf} = {Nf}."], dict(kw, sf=num(F(m, n)) if is_dec(F(m, n), 3) else fr(F(m, n))))]
            unit = u
        else:
            ing, iu, food, fu = ch(rng, [("面粉", "千克", "馒头", "个"), ("鸡蛋", "个", "蛋糕", "个"), ("糯米", "千克", "粽子", "个"), ("白糖", "千克", "月饼", "个")])
            kw.update(ing=ing, iu=iu, food=food, fu=fu)
            q = fmt(rng, ["用{c}{iu}{ing}可以做{n}{fu}{food}。照这样计算，做{m}{fu}{food}需要多少{iu}{ing}？",
                          "食堂做{n}{fu}{food}要用{c}{iu}{ing}，做{m}{fu}同样的{food}要用多少{iu}{ing}？"], kw)
            sf = num(F(m, n)) if is_dec(F(m, n), 3) else fr(F(m, n))
            steps = [fmt(rng, ["{m}是{n}的 {m} ÷ {n} = {sf} 倍。"], dict(kw, sf=sf)), fmt(rng, ["{c} × {sf} = {Nf}（{iu}）。"], dict(kw, sf=sf))]
            unit = iu
        if not en and kw.get("iu") == "个" and need.denominator != 1:
            return None
        if en and kw.get("ing") in ("eggs", "potatoes") and need.denominator != 1:
            return None
        return mk("ratio", "math_grade", lang, q, "num", Nf, steps, unit=unit, variant=v_)
    # mix
    a, b = coprime_pair(rng, 1, 12)
    k = rng.randint(1, 20)
    T = k * (a + b)
    ans = a * k
    ab = a + b
    kw = dict(locals())
    if en:
        x, y, u = ch(rng, [("syrup", "water", "liters"), ("concentrate", "water", "liters"), ("cement", "sand", "kg"), ("blue paint", "white paint", "liters")])
        kw.update(x=x, y=y, u=u)
        q = fmt(rng, ["A mixture is made of {x} and {y} in the ratio {a}:{b}. How many {u} of {x} are in {T} {u} of the mixture?",
                      "To make {T} {u} of a mix, {x} and {y} are combined in the ratio {a}:{b}. How much {x} is needed?"], kw)
        steps = [fmt(rng, ["{x} is {a}/{ab} of the mixture.", "Parts: {a} + {b} = {ab}; {x} is {a} of them."], kw),
                 fmt(rng, ["{T} × {a}/{ab} = {ans} {u}.", "{T} ÷ {ab} × {a} = {ans} {u}."], kw)]
        unit = u
    else:
        x, y = ch(rng, [("糖", "水"), ("药液", "水"), ("水泥", "沙子"), ("盐", "水")])
        kw.update(x=x, y=y)
        q = fmt(rng, ["配制一种{x}{y}混合物，{x}和{y}的质量比是{a}:{b}。要配制{T}千克，需要{x}多少千克？",
                      "按{x}与{y}{a}:{b}的比例配制{T}千克混合物，其中{x}有多少千克？"], kw)
        steps = [fmt(rng, ["{x}占总量的 {a}/{ab}。", "总份数 {a} + {b} = {ab}，{x}占{a}份。"], kw), fmt(rng, ["{T} × {a}/{ab} = {ans}（千克）。", "{T} ÷ {ab} × {a} = {ans}（千克）。"], kw)]
        unit = "千克"
    return mk("ratio", "math_grade", lang, q, "num", str(ans), steps, unit=unit, variant=v_)


# =============================================================================================================== 7. averages
EN_AVG_CTX = [("{nm}'s scores on {n} tests were {lst}.", "average score", 55, 100, "points"),
              ("The numbers of books read by {n} members of a reading club this term are {lst}.", "average number of books", 2, 30, None),
              ("{nm} practiced piano for {lst} minutes on {n} different days.", "average practice time", 15, 90, "minutes"),
              ("A baker sold {lst} loaves of bread on {n} consecutive days.", "average number of loaves sold per day", 20, 150, None),
              ("The weights of {n} pumpkins at a fair were {lst} kilograms.", "average weight", 3, 40, "kg"),
              ("Over {n} games, a team scored {lst} points.", "average score per game", 40, 120, "points")]
ZH_AVG_CTX = [("{nm}{n}次数学测验的成绩分别是{lst}分，", "平均成绩是多少分？", 55, 100, "分"),
              ("某小组{n}名同学一分钟跳绳的个数分别是{lst}，", "平均每人跳多少个？", 80, 200, "个"),
              ("{nm}一周中有{n}天读课外书，每天读的页数分别是{lst}，", "平均每天读多少页？", 10, 60, "页"),
              ("一个果园{n}棵苹果树的产量分别是{lst}千克，", "平均每棵树产苹果多少千克？", 30, 120, "千克"),
              ("面包店连续{n}天卖出的面包个数分别是{lst}，", "平均每天卖出多少个？", 40, 200, "个")]


def g_average(rng, lang):
    v_ = ch(rng, ("mean", "mean", "missing", "combined", "remove", "easy"))
    en = lang == "en"
    nm = en_person(rng)[0] if en else zh_name(rng)
    sep = ", " if en else "、"
    if v_ in ("mean", "easy"):
        n = 3 if v_ == "easy" else rng.randint(4, 7)
        ctx = ch(rng, EN_AVG_CTX if en else ZH_AVG_CTX)
        lo, hi = ctx[2], ctx[3]
        vals = [rng.randint(lo, hi) for _ in range(n)]
        r = sum(vals) % n
        vals[-1] -= r
        if vals[-1] < lo:
            vals[-1] += n
        if vals[-1] > hi or len(set(vals)) == 1:
            return None
        s = sum(vals)
        mean = s // n
        assert mean * n == s
        if v_ == "easy":
            kw = dict(a=vals[0], b=vals[1], c=vals[2], s=s, m=mean)
            if en:
                q = fmt(rng, ["What is the average of {a}, {b}, and {c}?", "Find the mean of {a}, {b} and {c}.", "Compute the average of the numbers {a}, {b}, {c}."], kw)
                steps = [] if rng.random() < 0.5 else [fmt(rng, ["({a} + {b} + {c}) ÷ 3 = {s} ÷ 3 = {m}."], kw)]
            else:
                q = fmt(rng, ["{a}、{b}、{c}这三个数的平均数是多少？", "求{a}、{b}和{c}的平均数。", "计算{a}、{b}、{c}的平均数。"], kw)
                steps = [] if rng.random() < 0.5 else [fmt(rng, ["({a} + {b} + {c}) ÷ 3 = {s} ÷ 3 = {m}。"], kw)]
            return mk("average", "math_grade", lang, q, "num", str(mean), steps, diff="easy", variant=v_)
        lst = sep.join(map(str, vals))
        if en:
            lst = ", ".join(map(str, vals[:-1])) + " and " + str(vals[-1])
        plus = " + ".join(map(str, vals))
        kw = dict(locals())
        if en:
            q = ctx[0].format(**kw) + " " + fmt(rng, ["What is the {w}?", "Find the {w}.", "Determine the {w}."], dict(w=ctx[1]))
            steps = [fmt(rng, ["Sum: {plus} = {s}.", "Total: {plus} = {s}."], kw), fmt(rng, ["Average: {s} ÷ {n} = {mean}.", "{s} ÷ {n} = {mean}."], kw)]
        else:
            q = ctx[0].format(**kw) + ctx[1]
            steps = [fmt(rng, ["总数：{plus} = {s}。", "求和：{plus} = {s}。"], kw), fmt(rng, ["平均数：{s} ÷ {n} = {mean}。", "{s} ÷ {n} = {mean}。"], kw)]
        return mk("average", "math_grade", lang, q, "num", str(mean), steps, unit=ctx[4], variant=v_)
    if v_ == "missing":
        n = rng.randint(3, 6)
        target = rng.randint(70, 95)
        known = [rng.randint(60, 100) for _ in range(n - 1)]
        x = target * n - sum(known)
        if not 40 <= x <= 100:
            return None
        tot, sk = target * n, sum(known)
        plus = " + ".join(map(str, known))
        lst = (", ".join(map(str, known[:-1])) + " and " + str(known[-1])) if en else "、".join(map(str, known))
        nth = ORD_EN.get(n, "%dth" % n)
        kw = dict(locals())
        if en:
            q = fmt(rng, ["{nm} scored {lst} on the first {n1} tests. What score on the {nth} test would make the average exactly {target}?",
                          "After {n1} quizzes, {nm} has scores of {lst}. What does {nm} need on the {nth} quiz for an average of {target}?"], dict(kw, n1=n - 1))
            steps = [fmt(rng, ["Needed total: {target} × {n} = {tot}.", "For an average of {target} over {n} tests the total must be {target} × {n} = {tot}."], kw),
                     fmt(rng, ["Current total: {plus} = {sk}.", "So far: {plus} = {sk}."], kw),
                     fmt(rng, ["Required score: {tot} − {sk} = {x}.", "{tot} − {sk} = {x}."], kw)]
            unit = "points"
        else:
            q = fmt(rng, ["{nm}前{n1}次测验的成绩分别是{lst}分。要使{n}次的平均成绩是{target}分，第{n}次应考多少分？",
                          "{nm}已经参加了{n1}次单元测验，成绩是{lst}分。如果{n}次测验的平均分要达到{target}分，第{n}次要考多少分？"], dict(kw, n1=n - 1))
            steps = [fmt(rng, ["{n}次总分应为：{target} × {n} = {tot}（分）。"], kw), fmt(rng, ["前{n1}次共：{plus} = {sk}（分）。"], dict(kw, n1=n - 1)),
                     fmt(rng, ["第{n}次：{tot} − {sk} = {x}（分）。"], kw)]
            unit = "分"
        return mk("average", "math_grade", lang, q, "num", str(x), steps, unit=unit, variant=v_)
    if v_ == "combined":
        n1, n2 = rng.randint(10, 40), rng.randint(10, 40)
        a1, a2 = rng.randint(60, 95), rng.randint(60, 95)
        if a1 == a2:
            return None
        s1, s2 = n1 * a1, n2 * a2
        avg = F(s1 + s2, n1 + n2)
        if not is_dec(avg, 1):
            return None
        S, N, A = s1 + s2, n1 + n2, num(avg)
        kw = dict(locals())
        if en:
            q = fmt(rng, ["One class of {n1} students averaged {a1} on a test, and another class of {n2} students averaged {a2}. What is the average of all {N} students?",
                          "In a contest, {n1} players from Team A averaged {a1} points and {n2} players from Team B averaged {a2} points. Find the overall average."], kw)
            steps = [fmt(rng, ["First group total: {n1} × {a1} = {s1}.", "Group 1: {n1} × {a1} = {s1}."], kw),
                     fmt(rng, ["Second group total: {n2} × {a2} = {s2}.", "Group 2: {n2} × {a2} = {s2}."], kw),
                     fmt(rng, ["Overall: ({s1} + {s2}) ÷ ({n1} + {n2}) = {S} ÷ {N} = {A}.", "{S} ÷ {N} = {A}."], kw)]
            unit = "points"
        else:
            q = fmt(rng, ["五年级一班{n1}人，数学平均分是{a1}分；二班{n2}人，平均分是{a2}分。两个班所有同学的平均分是多少？",
                          "甲组{n1}人，平均每人植树{a1}棵；乙组{n2}人，平均每人植树{a2}棵。两组平均每人植树多少棵？"], kw)
            u = "分" if "分" in q else "棵"
            kw["u"] = u
            steps = [fmt(rng, ["第一组总数：{n1} × {a1} = {s1}（{u}）。"], kw), fmt(rng, ["第二组总数：{n2} × {a2} = {s2}（{u}）。"], kw),
                     fmt(rng, ["平均：({s1} + {s2}) ÷ ({n1} + {n2}) = {A}（{u}）。"], kw)]
            unit = u
        return mk("average", "math_grade", lang, q, "num", A, steps, unit=unit, variant=v_)
    # remove one
    n = rng.randint(4, 9)
    A1 = rng.randint(10, 90)
    A2 = A1 + rng.randint(-8, 8)
    x = n * A1 - (n - 1) * A2
    if A2 == A1 or not 1 <= x <= 200:
        return None
    t1, t2, n1 = n * A1, (n - 1) * A2, n - 1
    kw = dict(locals())
    if en:
        q = fmt(rng, ["The average of {n} numbers is {A1}. When one number is removed, the average of the rest is {A2}. What number was removed?",
                      "{n} friends have an average age of {A1}. One of them leaves, and the average age of the remaining {n1} becomes {A2}. How old is the friend who left?"], kw)
        steps = [fmt(rng, ["Total before: {n} × {A1} = {t1}.", "Sum of all {n}: {n} × {A1} = {t1}."], kw),
                 fmt(rng, ["Total after: {n1} × {A2} = {t2}.", "Sum of the other {n1}: {n1} × {A2} = {t2}."], kw),
                 fmt(rng, ["Removed: {t1} − {t2} = {x}.", "{t1} − {t2} = {x}."], kw)]
    else:
        q = fmt(rng, ["{n}个数的平均数是{A1}，去掉其中一个数后，剩下{n1}个数的平均数是{A2}。去掉的数是多少？",
                      "一个小组{n}人的平均年龄是{A1}岁，一人离开后，其余{n1}人的平均年龄是{A2}岁。离开的人多少岁？"], kw)
        steps = [fmt(rng, ["原来总和：{n} × {A1} = {t1}。"], kw), fmt(rng, ["现在总和：{n1} × {A2} = {t2}。"], kw), fmt(rng, ["去掉的：{t1} − {t2} = {x}。"], kw)]
    return mk("average", "math_grade", lang, q, "num", str(x), steps, variant=v_)


# =============================================================================================================== 8. ages
EN_ELDERS = [("mother", "she"), ("father", "he"), ("aunt", "she"), ("uncle", "he"), ("grandmother", "she"), ("grandfather", "he"), ("older cousin", "they")]
ZH_ELDERS = ["妈妈", "爸爸", "姑姑", "舅舅", "奶奶", "爷爷", "叔叔", "姨妈"]


def g_age(rng, lang):
    v_ = ch(rng, ("sumdiff", "multiple", "later", "diffconst", "sumfuture", "whentwice"))
    en = lang == "en"
    if en:
        nm, he, his = en_person(rng)
        rel, rp = ch(rng, EN_ELDERS[:6])
    else:
        nm = zh_name(rng)
        rel = ch(rng, ZH_ELDERS)
    if v_ == "sumdiff":
        y = rng.randint(5, 40)
        d = rng.randint(20, 40)
        o = y + d
        S = y + o
        ask_old = rng.random() < 0.5
        ans = o if ask_old else y
        sd, h = S - d, None
        kw = dict(locals())
        if en:
            q = fmt(rng, ["{nm}'s {rel} is {d} years older than {nm}. Together their ages add up to {S}. How old is {who}?",
                          "The sum of the ages of {nm} and {his} {rel} is {S}, and the {rel} is {d} years older. How old is {who}?"],
                    dict(kw, who=("the " + rel) if ask_old else nm))
            q = q.replace("How old is the", "How old is the") 
            steps = [fmt(rng, ["Twice {nm}'s age: {S} − {d} = {sd}.", "Remove the gap: {S} − {d} = {sd}, which is twice {nm}'s age."], kw),
                     fmt(rng, ["{nm}: {sd} ÷ 2 = {y}.", "{nm} is {sd} ÷ 2 = {y}."], kw)]
            if ask_old:
                steps.append(fmt(rng, ["The {rel}: {y} + {d} = {o}.", "{rel}'s age: {y} + {d} = {o}."], kw).capitalize() if False else
                             fmt(rng, ["The {rel}: {y} + {d} = {o}.", "So the {rel} is {y} + {d} = {o}."], kw))
            unit = "years"
        else:
            q = fmt(rng, ["{rel}比{nm}大{d}岁，今年两人的年龄和是{S}岁。{who}今年多少岁？", "{nm}和{rel}今年的年龄之和是{S}岁，{rel}比{nm}大{d}岁。{who}今年几岁？"],
                    dict(kw, who=rel if ask_old else nm))
            steps = [fmt(rng, ["{nm}年龄的2倍：{S} − {d} = {sd}（岁）。"], kw), fmt(rng, ["{nm}：{sd} ÷ 2 = {y}（岁）。"], kw)]
            if ask_old:
                steps.append(fmt(rng, ["{rel}：{y} + {d} = {o}（岁）。"], kw))
            unit = "岁"
        return mk("age", "math_grade", lang, q, "num", str(ans), steps, unit=unit, variant=v_)
    if v_ == "multiple":
        while True:
            B = rng.randint(3, 16)
            k = rng.randint(3, 6)
            m = rng.randint(2, k - 1)
            num_ = B * (k - m)
            if num_ % (m - 1) == 0:
                n = num_ // (m - 1)
                if 1 <= n <= 30 and k * B >= 20:
                    break
        A = k * B
        km, m1, mn = k - m, m - 1, (m - 1) * n
        kw = dict(locals())
        if en:
            q = fmt(rng, ["{nm}'s {rel} is {k} times as old as {nm}. In {n} years, the {rel} will be {m} times as old as {nm}. How old is {nm} now?",
                          "Right now {nm}'s {rel} is {k} times {nm}'s age. {n} years from now the {rel} will be only {m} times as old. Find {nm}'s current age."], kw)
            steps = [fmt(rng, ["Let {nm}'s age be x; then {k}x + {n} = {m}(x + {n}).", "With x for {nm}'s age: {k}x + {n} = {m}(x + {n})."], kw),
                     fmt(rng, ["{k}x − {m}x = {m}·{n} − {n}, so {km}x = {mn}.", "Simplify: {km}x = {mn}."], kw) if km > 1 else
                     fmt(rng, ["{k}x − {m}x = {m}·{n} − {n}, so x = {mn}.", "Simplify: x = {mn}."], kw)]
            if km > 1:
                steps.append(fmt(rng, ["x = {mn} ÷ {km} = {B}.", "{mn} ÷ {km} = {B}."], kw))
            unit = "years"
        else:
            q = fmt(rng, ["今年{rel}的年龄是{nm}的{k}倍，{n}年后{rel}的年龄是{nm}的{m}倍。{nm}今年几岁？",
                          "{nm}今年的年龄是x岁，{rel}的年龄是{nm}的{k}倍；再过{n}年，{rel}的年龄是{nm}的{m}倍。求{nm}今年的年龄。"], kw)
            steps = [fmt(rng, ["设{nm}今年x岁，则 {k}x + {n} = {m}(x + {n})。"], kw), fmt(rng, ["整理得 {km}x = {mn}。", "化简：{km}x = {mn}。"], kw) if km > 1 else fmt(rng, ["整理得 x = {mn}。"], kw)]
            if km > 1:
                steps.append(fmt(rng, ["x = {mn} ÷ {km} = {B}。"], kw))
            unit = "岁"
        return mk("age", "math_grade", lang, q, "num", str(B), steps, unit=unit, variant=v_)
    if v_ == "later":
        a = rng.randint(4, 14)
        k = rng.randint(3, 8)
        b = a + rng.randint(2, 20)
        g = k * a
        if g > 85:
            return None
        gap, gb = g - a, g + (b - a)
        kw = dict(locals())
        if en:
            q = fmt(rng, ["{nm} is {a} years old, and {nm}'s {rel} is {k} times as old. How old will the {rel} be when {nm} turns {b}?",
                          "{nm} is {a}. {His} {rel} is {k} times {his} age. When {nm} is {b}, how old will the {rel} be?"], dict(kw, His=his.capitalize()))
            steps = [fmt(rng, ["{rel_c} now: {k} × {a} = {g}.", "The {rel} is {k} × {a} = {g} now."], dict(kw, rel_c=rel.capitalize())),
                     fmt(rng, ["Years until {nm} is {b}: {b} − {a} = {d}.", "That is {b} − {a} = {d} years from now."], dict(kw, d=b - a)),
                     fmt(rng, ["{g} + {d} = {gb}.", "The {rel} will be {g} + {d} = {gb}."], dict(kw, d=b - a))]
            unit = "years"
        else:
            q = fmt(rng, ["{nm}今年{a}岁，{rel}的年龄是{nm}的{k}倍。当{nm}{b}岁时，{rel}多少岁？", "{nm}今年{a}岁，{rel}今年的年龄是{nm}的{k}倍，{nm}长到{b}岁时{rel}几岁？"], kw)
            steps = [fmt(rng, ["{rel}今年：{a} × {k} = {g}（岁）。"], kw), fmt(rng, ["再过 {b} − {a} = {d}（年）。"], dict(kw, d=b - a)),
                     fmt(rng, ["{g} + {d} = {gb}（岁）。"], dict(kw, d=b - a))]
            unit = "岁"
        return mk("age", "math_grade", lang, q, "num", str(gb), steps, unit=unit, variant=v_)
    if v_ == "diffconst":
        a1 = rng.randint(3, 20)
        dd = rng.randint(2, 30)
        b1 = a1 + dd if rng.random() < 0.5 else a1 - dd
        if b1 < 1:
            return None
        a2 = a1 + rng.randint(3, 30)
        b2 = b1 + (a2 - a1)
        if en:
            n1, n2 = en_names(rng, 2)
        else:
            n1, n2 = zh_names(rng, 2)
        gap = a2 - a1
        kw = dict(locals())
        if en:
            q = fmt(rng, ["When {n1} was {a1}, {n2} was {b1}. Now {n1} is {a2}. How old is {n2} now?",
                          "{n2} was {b1} years old in the year {n1} turned {a1}. If {n1} is {a2} today, how old is {n2}?"], kw)
            steps = [fmt(rng, ["Years passed: {a2} − {a1} = {gap}.", "{n1} has aged {a2} − {a1} = {gap} years."], kw),
                     fmt(rng, ["{n2}: {b1} + {gap} = {b2}.", "{n2} is now {b1} + {gap} = {b2}."], kw)]
            unit = "years"
        else:
            q = fmt(rng, ["{n1}{a1}岁时，{n2}{b1}岁。现在{n1}{a2}岁，{n2}现在几岁？", "{n1}{a1}岁那年，{n2}正好{b1}岁。今年{n1}{a2}岁了，{n2}今年多少岁？"], kw)
            steps = [fmt(rng, ["过去了 {a2} − {a1} = {gap}（年）。"], kw), fmt(rng, ["{n2}：{b1} + {gap} = {b2}（岁）。"], kw)]
            unit = "岁"
        return mk("age", "math_grade", lang, q, "num", str(b2), steps, unit=unit, variant=v_)
    if v_ == "sumfuture":
        k = rng.randint(2, 5)
        S = rng.randint(10, 120)
        n = rng.randint(2, 15)
        add, ans = k * n, S + k * n
        cnt_en = {2: "two", 3: "three", 4: "four", 5: "five"}[k]
        cnt_zh = {2: "两", 3: "三", 4: "四", 5: "五"}[k]
        kw = dict(locals())
        if en:
            q = fmt(rng, ["The ages of {cnt_en} siblings add up to {S} this year. What will the sum of their ages be in {n} years?",
                          "{cnt_en_c} friends have a combined age of {S}. What will their combined age be {n} years from now?"], dict(kw, cnt_en_c=cnt_en.capitalize()))
            steps = [fmt(rng, ["Each person ages {n} years, adding {k} × {n} = {add}.", "Increase: {k} × {n} = {add} years."], kw),
                     fmt(rng, ["{S} + {add} = {ans}.", "Sum then: {S} + {add} = {ans}."], kw)]
            unit = "years"
        else:
            q = fmt(rng, ["{cnt_zh}个兄弟姐妹今年的年龄和是{S}岁，{n}年后他们的年龄和是多少岁？", "{nm}家{cnt_zh}口人今年的年龄之和是{S}岁，{n}年后年龄之和是多少岁？"], kw)
            steps = [fmt(rng, ["每人增加{n}岁，共增加 {k} × {n} = {add}（岁）。"], kw), fmt(rng, ["{S} + {add} = {ans}（岁）。"], kw)]
            unit = "岁"
        return mk("age", "math_grade", lang, q, "num", str(ans), steps, unit=unit, variant=v_)
    # when twice
    s = rng.randint(3, 20)
    Fa = 2 * s + rng.randint(1, 25)
    n = Fa - 2 * s
    d = Fa - s
    if Fa > 75:
        return None
    kw = dict(locals())
    if en:
        q = fmt(rng, ["{nm} is {s} years old and {his} {rel} is {Fa}. In how many years will the {rel} be exactly twice as old as {nm}?",
                      "{nm}'s {rel} is {Fa}, and {nm} is {s}. How many years from now will the {rel}'s age be double {nm}'s?"], kw)
        steps = [fmt(rng, ["Age gap: {Fa} − {s} = {d}, which never changes.", "The difference stays {Fa} − {s} = {d}."], kw),
                 fmt(rng, ["At twice the age, {nm} must be {d} (the gap).", "Twice as old means {nm} is {d} then."], kw),
                 fmt(rng, ["{d} − {s} = {n} years from now.", "That takes {d} − {s} = {n} years."], kw)]
        unit = "years"
    else:
        q = fmt(rng, ["{rel}今年{Fa}岁，{nm}今年{s}岁。几年后{rel}的年龄是{nm}的2倍？", "{nm}今年{s}岁，{rel}今年{Fa}岁，再过多少年，{rel}的年龄正好是{nm}的2倍？"], kw)
        steps = [fmt(rng, ["年龄差：{Fa} − {s} = {d}（岁），始终不变。"], kw), fmt(rng, ["2倍时，{nm}的年龄等于年龄差{d}岁。"], kw),
                 fmt(rng, ["{d} − {s} = {n}（年）。"], kw)]
        unit = "年"
    return mk("age", "math_grade", lang, q, "num", str(n), steps, unit=unit, variant=v_)


# =============================================================================================================== 9. clock / time arithmetic
def en_clock(t):
    t %= 1440
    h, m = divmod(t, 60)
    return "%d:%02d %s" % (h % 12 or 12, m, "AM" if h < 12 else "PM")


def zh_period(h):
    return "凌晨" if h < 6 else "上午" if h < 12 else "中午" if h < 13 else "下午" if h < 18 else "晚上"


def zh_clock(t, style):
    t %= 1440
    h, m = divmod(t, 60)
    if style == 0:
        return "%d:%02d" % (h, m)
    p = zh_period(h)
    h12 = h if h <= 12 else h - 12
    if style == 1:
        return "%s%d:%02d" % (p, h12, m)
    return "%s%d点%s" % (p, h12, ("%d分" % m) if m else "")


def time_gold(t, lang):
    t %= 1440
    h, m = divmod(t, 60)
    if lang == "en":
        g = en_clock(t)
        al = ["%d:%02d" % (h, m), g.replace("AM", "a.m.").replace("PM", "p.m."), g.replace(" ", "").lower()]
        return g, [a for a in al if a != g]
    g = "%d:%02d" % (h, m)
    al = [zh_clock(t, 1), zh_clock(t, 2), "%d点%02d分" % (h, m)]
    return g, [a for a in dict.fromkeys(al) if a != g]


def en_hm(mins):
    h, m = divmod(mins, 60)
    if h and m:
        return "%d hour%s %d minutes" % (h, "" if h == 1 else "s", m)
    if h:
        return "%d hour%s" % (h, "" if h == 1 else "s")
    return "%d minutes" % m


def zh_hm(mins):
    h, m = divmod(mins, 60)
    if h and m:
        return "%d小时%d分钟" % (h, m)
    return ("%d小时" % h) if h else ("%d分钟" % m)


def g_clock(rng, lang):
    v_ = ch(rng, ("end", "end", "duration", "latest", "multi"))
    en = lang == "en"
    zs = rng.randrange(3)
    clk = (lambda t: en_clock(t)) if en else (lambda t: zh_clock(t, zs))
    if en:
        nm, he, his = en_person(rng)
    else:
        nm = zh_name(rng)
    if v_ == "end":
        s = rng.randrange(6 * 60, 20 * 60, 5)
        d = rng.randrange(20, 300, 5)
        e = s + d
        if e >= 23 * 60 + 30:
            return None
        h, m = divmod(d, 60)
        mid = s + h * 60
        kw = dict(S=clk(s), E=clk(e), D=en_hm(d) if en else zh_hm(d), MID=clk(mid), h=h, m=m, nm=nm, d=d)
        if en:
            kw.update(he=he, He=he.capitalize())
            q = fmt(rng, ["A movie starts at {S} and runs for {D}. At what time does it end?",
                          "{nm} puts a roast in the oven at {S}. It needs to cook for {D}. When should {he} take it out?",
                          "A train leaves the station at {S}, and the trip takes {D}. What time does it arrive?",
                          "{nm} starts studying at {S} and studies for {D} without a break. At what time does {he} finish?",
                          "The bus for the school trip departs at {S}; the drive lasts {D}. When does the bus arrive?",
                          "A concert begins at {S} and lasts {D}. What time is it over?"], kw)
            if h and m:
                steps = [fmt(rng, ["{S} + {h} h = {MID}.", "Add {h} hour(s): {MID}."], kw), fmt(rng, ["{MID} + {m} min = {E}.", "Add {m} minutes: {E}."], kw)]
            else:
                steps = [fmt(rng, ["{S} + {D} = {E}.", "Adding {D} to {S} gives {E}."], kw)]
        else:
            q = fmt(rng, ["一场电影{S}开始，放映时长{D}，电影几点结束？", "{nm}{S}开始写作业，写了{D}，{nm}几点写完作业？",
                          "一列火车{S}从车站出发，行驶{D}后到达终点站，到达时间是几点？", "妈妈{S}把蛋糕放进烤箱，要烤{D}，应该几点把蛋糕取出来？",
                          "学校的运动会{S}开幕，开幕式持续了{D}，开幕式几点结束？", "{nm}{S}出发去奶奶家，路上用了{D}，到达奶奶家是几点？"], kw)
            if h and m:
                steps = [fmt(rng, ["{S}经过{h}小时是{MID}。"], kw), fmt(rng, ["再经过{m}分钟是{E}。"], kw)]
            else:
                steps = [fmt(rng, ["{S}经过{D}是{E}。"], kw)]
        g, al = time_gold(e, lang)
        return mk("clock", "math_grade", lang, q, "text", g, steps, aliases=al, variant=v_)
    if v_ == "duration":
        s = rng.randrange(6 * 60, 20 * 60, 5)
        d = rng.randrange(25, 360, 5)
        e = s + d
        if e >= 23 * 60 + 30:
            return None
        nh = (s // 60 + 1) * 60
        a, b = nh - s, e - nh
        kw = dict(S=clk(s), E=clk(e), NH=clk(nh), a=a, b=b, d=d, nm=nm)
        if en:
            kw.update(he=he)
            q = fmt(rng, ["A flight departs at {S} and lands at {E} the same day. How many minutes long is the flight?",
                          "{nm} started a hike at {S} and got back at {E}. How many minutes did the hike last?",
                          "A meeting ran from {S} to {E}. How many minutes was the meeting?",
                          "The library was open from {S} until {E} on Saturday. For how many minutes was it open?"], kw)
            if b <= 0 or a == 60:
                steps = [fmt(rng, ["From {S} to {E} is {d} minutes."], kw)]
            else:
                steps = [fmt(rng, ["{S} to {NH}: {a} minutes.", "From {S} to {NH} is {a} minutes."], kw),
                         fmt(rng, ["{NH} to {E}: {b} minutes.", "From {NH} to {E} is {b} minutes."], kw),
                         fmt(rng, ["Total: {a} + {b} = {d} minutes.", "{a} + {b} = {d} minutes."], kw)]
            unit = "minutes"
        else:
            q = fmt(rng, ["一架飞机{S}起飞，当天{E}降落，飞行了多少分钟？", "{nm}{S}开始爬山，{E}回到山脚，爬山一共用了多少分钟？",
                          "图书馆周六的开放时间是{S}到{E}，一共开放多少分钟？", "一节培训课从{S}上到{E}，这节课一共多少分钟？"], kw)
            if b <= 0 or a == 60:
                steps = [fmt(rng, ["从{S}到{E}经过{d}分钟。"], kw)]
            else:
                steps = [fmt(rng, ["从{S}到{NH}是{a}分钟。"], kw), fmt(rng, ["从{NH}到{E}是{b}分钟。"], kw), fmt(rng, ["一共：{a} + {b} = {d}（分钟）。"], kw)]
            unit = "分钟"
        return mk("clock", "math_grade", lang, q, "num", str(d), steps, unit=unit, variant=v_)
    if v_ == "latest":
        e = rng.randrange(7 * 60, 21 * 60, 5)
        d1, d2 = rng.randrange(10, 90, 5), rng.randrange(10, 120, 5)
        tot = d1 + d2
        s = e - tot
        if s < 5 * 60:
            return None
        kw = dict(E=clk(e), S=clk(s), d1=d1, d2=d2, tot=tot, TOT=en_hm(tot) if en else zh_hm(tot), nm=nm)
        if en:
            kw.update(he=he)
            q = fmt(rng, ["{nm} must be at the station by {E}. Getting ready takes {d1} minutes and the walk takes {d2} minutes. What is the latest time {he} can start getting ready?",
                          "Dinner must be on the table at {E}. Preparing the vegetables takes {d1} minutes and cooking takes {d2} minutes. What is the latest time to start?",
                          "{nm} needs to arrive at a {E} appointment. The drive is {d2} minutes and finding parking takes {d1} minutes. By what time must {he} leave home?"], kw)
            steps = [fmt(rng, ["Total time needed: {d1} + {d2} = {tot} minutes.", "{d1} + {d2} = {tot} minutes in all."], kw),
                     fmt(rng, ["{tot} minutes before {E} is {S}.", "{E} − {TOT} = {S}."], kw)]
        else:
            q = fmt(rng, ["{nm}要在{E}前到达火车站。收拾东西要{d1}分钟，走到车站要{d2}分钟。{nm}最晚几点开始收拾？",
                          "晚饭要在{E}做好。洗菜切菜要{d1}分钟，炒菜要{d2}分钟，最晚几点开始准备？",
                          "{nm}{E}要到医院复查，坐车要{d2}分钟，挂号排队要{d1}分钟，{nm}最晚几点出门？"], kw)
            steps = [fmt(rng, ["一共需要：{d1} + {d2} = {tot}（分钟）。"], kw), fmt(rng, ["{E}往前推{TOT}是{S}。"], kw)]
        g, al = time_gold(s, lang)
        return mk("clock", "math_grade", lang, q, "text", g, steps, aliases=al, variant=v_)
    # multi-segment
    s = rng.randrange(7 * 60, 17 * 60, 5)
    ds = [rng.randrange(10, 100, 5) for _ in range(3)]
    tot = sum(ds)
    e = s + tot
    if e >= 23 * 60:
        return None
    kw = dict(S=clk(s), E=clk(e), a=ds[0], b=ds[1], c=ds[2], tot=tot, TOT=en_hm(tot) if en else zh_hm(tot), nm=nm)
    if en:
        kw.update(he=he, his=his)
        q = fmt(rng, ["{nm} starts {his} Saturday chores at {S}: {a} minutes of laundry, {b} minutes of vacuuming and {c} minutes of yard work, one after another. When does {he} finish?",
                      "A workshop begins at {S} with a {a}-minute talk, then a {b}-minute activity, then a {c}-minute discussion. At what time does it end?",
                      "Starting at {S}, {nm} bakes for {a} minutes, cleans up for {b} minutes and then decorates for {c} minutes. What time is it when {he} is done?"], kw)
        steps = [fmt(rng, ["Total: {a} + {b} + {c} = {tot} minutes.", "{a} + {b} + {c} = {tot} minutes = {TOT}."], kw),
                 fmt(rng, ["{S} + {TOT} = {E}.", "{TOT} after {S} is {E}."], kw)]
    else:
        q = fmt(rng, ["{nm}{S}开始做家务：洗衣服{a}分钟，拖地{b}分钟，整理房间{c}分钟，依次完成后是几点？",
                      "一个讲座{S}开始，先讲课{a}分钟，再讨论{b}分钟，最后答疑{c}分钟，讲座几点结束？",
                      "{nm}{S}开始做手工，剪纸用了{a}分钟，粘贴用了{b}分钟，涂色用了{c}分钟，做完时是几点？"], kw)
        steps = [fmt(rng, ["一共用时：{a} + {b} + {c} = {tot}（分钟），即{TOT}。"], kw), fmt(rng, ["{S}经过{TOT}是{E}。"], kw)]
    g, al = time_gold(e, lang)
    return mk("clock", "math_grade", lang, q, "text", g, steps, aliases=al, variant=v_)


# =============================================================================================================== 10. unit conversion
EN_CONV = [("kilometers", "meters", 1000, "m"), ("meters", "centimeters", 100, "cm"), ("centimeters", "millimeters", 10, "mm"),
           ("kilograms", "grams", 1000, "g"), ("liters", "milliliters", 1000, "mL"), ("hours", "minutes", 60, "minutes"),
           ("minutes", "seconds", 60, "seconds"), ("days", "hours", 24, "hours"), ("weeks", "days", 7, "days"), ("feet", "inches", 12, "inches"),
           ("yards", "feet", 3, "feet"), ("pounds", "ounces", 16, "ounces"), ("gallons", "quarts", 4, "quarts"), ("metric tons", "kilograms", 1000, "kg")]
EN_CONV_ABBR = {"kilometers": "km", "meters": "m", "centimeters": "cm", "kilograms": "kg", "liters": "L", "hours": "hours", "minutes": "minutes",
                "days": "days", "weeks": "weeks", "feet": "feet", "yards": "yards", "pounds": "pounds", "gallons": "gallons", "metric tons": "t"}
ZH_CONV = [("千米", "米", 1000), ("米", "厘米", 100), ("分米", "厘米", 10), ("米", "分米", 10), ("千克", "克", 1000), ("吨", "千克", 1000),
           ("升", "毫升", 1000), ("小时", "分钟", 60), ("分钟", "秒", 60), ("天", "小时", 24), ("元", "角", 10), ("公顷", "平方米", 10000),
           ("平方米", "平方分米", 100), ("千克", "斤", 2)]


def g_convert(rng, lang):
    v_ = ch(rng, ("down", "down", "up", "pieces", "mixed", "weekly"))
    en = lang == "en"
    if v_ in ("down", "up"):
        big, small, f, *rest = ch(rng, EN_CONV if en else ZH_CONV)
        if v_ == "down":
            den = ch(rng, (1, 2, 4, 5, 10, 20, 100) if f % 100 == 0 or f == 1000 else (1, 2, 4))
            x = F(rng.randint(1, 40 * den), den)
            y = x * f
            if y.denominator != 1 or not is_dec(x, 3) or x == 0:
                return None
        else:
            y = F(rng.randint(1, 60) * ch(rng, (1, 5, 10, 25, 50, 100)))
            x = y / f
            if not is_dec(x, 3) or y % f == 0 and rng.random() < 0.5:
                return None
        if x == 1:
            return None
        X, Y = num(x), num(y)
        kw = dict(big=big, small=small, f=f, X=X, Y=Y)
        if en:
            if v_ == "down":
                q = fmt(rng, ["How many {small} are in {X} {big}?", "Convert {X} {big} to {small}.", "Express {X} {big} in {small}.", "{X} {big} equals how many {small}?"], kw)
                steps = [] if rng.random() < 0.5 else [fmt(rng, ["{X} × {f} = {Y}.", "1 of these {big} is {f} {small}, so {X} × {f} = {Y}."], kw).replace("1 of these " + big, "Each of the " + big)]
                gold, unit = Y, rest[0]
            else:
                q = fmt(rng, ["Convert {Y} {small} to {big}.", "How many {big} is {Y} {small}?", "Express {Y} {small} in {big}."], kw)
                steps = [] if rng.random() < 0.5 else [fmt(rng, ["{Y} ÷ {f} = {X}."], kw)]
                gold, unit = X, EN_CONV_ABBR[big]
        else:
            if v_ == "down":
                q = fmt(rng, ["{X}{big}等于多少{small}？", "把{X}{big}换算成{small}，是多少{small}？", "{X}{big}是多少{small}？"], kw)
                steps = [] if rng.random() < 0.5 else [fmt(rng, ["{X} × {f} = {Y}（{small}）。"], kw)]
                gold, unit = Y, small
            else:
                q = fmt(rng, ["{Y}{small}等于多少{big}？", "把{Y}{small}换算成以{big}为单位，是多少{big}？", "{Y}{small}合多少{big}？"], kw)
                steps = [] if rng.random() < 0.5 else [fmt(rng, ["{Y} ÷ {f} = {X}（{big}）。"], kw)]
                gold, unit = X, big
        if gold == "1":
            return None
        return mk("convert", "math_grade", lang, q, "num", gold, steps, diff="easy", unit=unit, variant=v_)
    nm = en_person(rng)[0] if en else zh_name(rng)
    if v_ == "pieces":
        kind = rng.randrange(3)
        if kind == 0:
            p = ch(rng, (15, 20, 25, 30, 40, 45, 50, 60, 75, 80))
            cnt = rng.randint(3, 40)
            tot_small = p * cnt
            L = F(tot_small, 100)
            if not is_dec(L, 2):
                return None
            kw = dict(L=num(L), p=p, S=tot_small, c=cnt, nm=nm)
            if en:
                q = fmt(rng, ["A {L}-meter roll of ribbon is cut into pieces {p} cm long. How many pieces are there?",
                              "{nm} has {L} meters of rope and cuts it into {p}-centimeter lengths. How many lengths does {nm} get?"], kw)
                steps = [fmt(rng, ["{L} m = {L} × 100 = {S} cm.", "Convert: {L} m = {S} cm."], kw), fmt(rng, ["{S} ÷ {p} = {c}.", "Pieces: {S} ÷ {p} = {c}."], kw)]
            else:
                q = fmt(rng, ["一根{L}米长的彩带，剪成每段{p}厘米的小段，可以剪成多少段？", "{nm}有一根长{L}米的绳子，每{p}厘米剪一段，一共能剪多少段？"], kw)
                steps = [fmt(rng, ["{L}米 = {S}厘米。", "{L} × 100 = {S}（厘米）。"], kw), fmt(rng, ["{S} ÷ {p} = {c}（段）。"], kw)]
        elif kind == 1:
            c_ = ch(rng, (150, 200, 250, 300, 400, 500, 600, 750))
            cnt = rng.randint(2, 30)
            tot_small = c_ * cnt
            L = F(tot_small, 1000)
            if not is_dec(L, 2):
                return None
            kw = dict(L=num(L), p=c_, S=tot_small, c=cnt, nm=nm)
            if en:
                q = fmt(rng, ["A jug holds {L} liters of juice. How many {p}-milliliter glasses can be filled from it?",
                              "{nm} pours {L} liters of lemonade into cups that each hold {p} mL. How many cups get filled?"], kw)
                steps = [fmt(rng, ["{L} L = {L} × 1000 = {S} mL.", "Convert: {L} L = {S} mL."], kw), fmt(rng, ["{S} ÷ {p} = {c}.", "Glasses: {S} ÷ {p} = {c}."], kw)]
            else:
                q = fmt(rng, ["一桶{L}升的果汁，倒进容量为{p}毫升的杯子里，能倒满多少杯？", "{nm}家有一壶{L}升的豆浆，每杯倒{p}毫升，可以倒满几杯？"], kw)
                steps = [fmt(rng, ["{L}升 = {S}毫升。", "{L} × 1000 = {S}（毫升）。"], kw), fmt(rng, ["{S} ÷ {p} = {c}（杯）。"], kw)]
        else:
            g = ch(rng, (125, 150, 200, 250, 300, 400, 500))
            cnt = rng.randint(2, 40)
            tot_small = g * cnt
            L = F(tot_small, 1000)
            if not is_dec(L, 2):
                return None
            kw = dict(L=num(L), p=g, S=tot_small, c=cnt, nm=nm)
            if en:
                q = fmt(rng, ["A {L} kg bag of flour is used to bake loaves that need {p} g each. How many loaves can be made?",
                              "{nm} divides {L} kilograms of coffee beans into bags of {p} grams. How many bags does that make?"], kw)
                steps = [fmt(rng, ["{L} kg = {L} × 1000 = {S} g.", "Convert: {L} kg = {S} g."], kw), fmt(rng, ["{S} ÷ {p} = {c}.", "{S} ÷ {p} = {c} portions."], kw)]
            else:
                q = fmt(rng, ["一袋面粉重{L}千克，做一个蛋糕要用{p}克面粉，这袋面粉可以做多少个蛋糕？", "把{L}千克糖果分装成每袋{p}克的小袋，可以装多少袋？"], kw)
                steps = [fmt(rng, ["{L}千克 = {S}克。", "{L} × 1000 = {S}（克）。"], kw), fmt(rng, ["{S} ÷ {p} = {c}。"], kw)]
        return mk("convert", "math_grade", lang, q, "num", str(cnt), steps, variant=v_)
    if v_ == "mixed":
        kind = rng.randrange(2) if not en else rng.randrange(3)
        if kind == 0:
            a, b, c, d = rng.randint(0, 5), rng.randrange(50, 1000, 50), rng.randint(0, 5), rng.randrange(50, 1000, 50)
            m1, m2 = a * 1000 + b, c * 1000 + d
            tot = m1 + m2
            kw = dict(a=a, b=b, c=c, d=d, m1=m1, m2=m2, t=tot, nm=nm)
            if a == 0 or c == 0:
                return None
            if en:
                q = fmt(rng, ["{nm} walked {a} km {b} m in the morning and {c} km {d} m in the afternoon. How many meters did {nm} walk in total?",
                              "A trail has two sections: {a} km {b} m and {c} km {d} m. What is its total length in meters?"], kw)
                steps = [fmt(rng, ["{a} km {b} m = {m1} m; {c} km {d} m = {m2} m.", "Convert: {m1} m and {m2} m."], kw), fmt(rng, ["{m1} + {m2} = {t} m.", "Total: {m1} + {m2} = {t} m."], kw)]
                unit = "m"
            else:
                q = fmt(rng, ["{nm}上午走了{a}千米{b}米，下午走了{c}千米{d}米，一共走了多少米？", "一条绿道分两段，分别长{a}千米{b}米和{c}千米{d}米，全长多少米？"], kw)
                steps = [fmt(rng, ["{a}千米{b}米 = {m1}米，{c}千米{d}米 = {m2}米。"], kw), fmt(rng, ["{m1} + {m2} = {t}（米）。"], kw)]
                unit = "米"
        elif kind == 1:
            h1, mm1, h2, mm2 = rng.randint(1, 3), rng.randrange(5, 60, 5), rng.randint(1, 3), rng.randrange(5, 60, 5)
            t1, t2 = h1 * 60 + mm1, h2 * 60 + mm2
            tot = t1 + t2
            kw = dict(h1=h1, m1=mm1, h2=h2, m2=mm2, t1=t1, t2=t2, t=tot, nm=nm)
            if en:
                q = fmt(rng, ["One movie runs {h1} h {m1} min and another runs {h2} h {m2} min. How many minutes do the two movies last altogether?",
                              "{nm} spent {h1} hours {m1} minutes on homework on Monday and {h2} hours {m2} minutes on Tuesday. How many minutes is that in total?"], kw)
                steps = [fmt(rng, ["{h1} × 60 + {m1} = {t1} minutes; {h2} × 60 + {m2} = {t2} minutes.", "Convert: {t1} min and {t2} min."], kw),
                         fmt(rng, ["{t1} + {t2} = {t} minutes.", "Total: {t1} + {t2} = {t}."], kw)]
                unit = "minutes"
            else:
                q = fmt(rng, ["一部电影时长{h1}小时{m1}分钟，另一部时长{h2}小时{m2}分钟，两部电影一共多少分钟？",
                              "{nm}周一练琴{h1}小时{m1}分钟，周二练琴{h2}小时{m2}分钟，两天一共练了多少分钟？"], kw)
                steps = [fmt(rng, ["{h1} × 60 + {m1} = {t1}（分钟），{h2} × 60 + {m2} = {t2}（分钟）。"], kw), fmt(rng, ["{t1} + {t2} = {t}（分钟）。"], kw)]
                unit = "分钟"
        else:
            ft, inch = rng.randint(2, 12), rng.randint(1, 11)
            tot = ft * 12 + inch
            kw = dict(ft=ft, i=inch, t=tot, a=ft * 12, nm=nm)
            q = fmt(rng, ["A board is {ft} feet {i} inches long. How long is it in inches?", "{nm} is {ft} feet {i} inches tall. What is that height in inches?"], kw) if ft < 8 else \
                fmt(rng, ["A board is {ft} feet {i} inches long. How long is it in inches?", "A shelf measures {ft} feet {i} inches. Give its length in inches."], kw)
            steps = [fmt(rng, ["{ft} × 12 + {i} = {t} inches.", "{ft} feet = {a} inches; {a} + {i} = {t}."], kw)]
            unit = "inches"
        return mk("convert", "math_grade", lang, q, "num", str(tot), steps, unit=unit, variant=v_)
    # weekly
    c_ = rng.randrange(150, 900, 50)
    days = ch(rng, (7, 7, 30, 14, 5))
    tot = c_ * days
    L = F(tot, 1000)
    kw = dict(c=c_, d=days, t=tot, L=num(L), nm=nm)
    if en:
        per = {7: "a week", 30: "30 days", 14: "two weeks", 5: "5 school days"}[days]
        kw["per"] = per
        q = fmt(rng, ["{nm} drinks {c} mL of milk every day. How many liters is that in {per}?",
                      "A plant is watered with {c} milliliters each day. How many liters of water does it get in {per}?",
                      "A machine uses {c} grams of oil per day. How many kilograms of oil does it use in {per}?"], kw)
        u = "kg" if "grams" in q else "L"
        kw["u"], kw["s"] = u, "g" if u == "kg" else "mL"
        steps = [fmt(rng, ["{c} × {d} = {t} {s}.", "In total: {c} × {d} = {t} {s}."], kw), fmt(rng, ["{t} {s} = {t} ÷ 1000 = {L} {u}.", "{t} ÷ 1000 = {L} {u}."], kw)]
    else:
        per = {7: "一个星期", 30: "30天", 14: "两个星期", 5: "5天"}[days]
        kw["per"] = per
        q = fmt(rng, ["{nm}每天喝{c}毫升牛奶，{per}一共喝多少升？", "一盆花每天浇水{c}毫升，{per}共浇水多少升？", "一台机器每天用油{c}克，{per}用油多少千克？"], kw)
        u, s = ("千克", "克") if "克" in q else ("升", "毫升")
        kw.update(u=u, s=s)
        steps = [fmt(rng, ["{c} × {d} = {t}（{s}）。"], kw), fmt(rng, ["{t}{s} = {L}{u}。", "{t} ÷ 1000 = {L}（{u}）。"], kw)]
    return mk("convert", "math_grade", lang, q, "num", num(L), steps, unit=u, variant=v_)


# =============================================================================================================== 11. area / perimeter
def g_area(rng, lang):
    v_ = ch(rng, ("floor", "fence", "tiles", "paint", "lshape", "path", "easy", "easy", "square"))
    en = lang == "en"
    if en:
        nm, he, his = en_person(rng)
        U, U2 = ("m", "m^2") if rng.random() < 0.65 else ("ft", "ft^2")
        uw, u2w = ("meters", "square meters") if U == "m" else ("feet", "square feet")
    else:
        nm = zh_name(rng)
    if v_ == "easy":
        a, b = rng.randint(2, 40), rng.randint(2, 40)
        kind = ch(rng, ("rect_area", "rect_per", "sq_area", "sq_per"))
        if kind.startswith("sq"):
            b = a
        if kind.endswith("area"):
            ans, step = a * b, "{a} × {b} = {r}"
        else:
            ans, step = 2 * (a + b) if kind == "rect_per" else 4 * a, "2 × ({a} + {b}) = {r}" if kind == "rect_per" else "4 × {a} = {r}"
        kw = dict(a=a, b=b, r=ans)
        if en:
            uu = ch(rng, ("cm", "m", "in"))
            kw["u"] = uu
            q = {"rect_area": "What is the area of a rectangle that is {a} {u} long and {b} {u} wide?",
                 "rect_per": "Find the perimeter of a rectangle with length {a} {u} and width {b} {u}.",
                 "sq_area": "A square has sides of {a} {u}. What is its area?", "sq_per": "What is the perimeter of a square with side length {a} {u}?"}[kind].format(**kw)
            unit = uu + "^2" if kind.endswith("area") else uu
            steps = [] if rng.random() < 0.5 else [(step + ".").format(**kw)]
        else:
            uu = ch(rng, ("厘米", "米", "分米"))
            kw["u"] = uu
            q = {"rect_area": "一个长方形长{a}{u}，宽{b}{u}，面积是多少平方{u}？", "rect_per": "一个长方形长{a}{u}，宽{b}{u}，它的周长是多少{u}？",
                 "sq_area": "一个正方形的边长是{a}{u}，它的面积是多少平方{u}？", "sq_per": "边长为{a}{u}的正方形，周长是多少{u}？"}[kind].format(**kw)
            unit = "平方" + uu if kind.endswith("area") else uu
            steps = [] if rng.random() < 0.5 else [(step + "（" + unit + "）。").format(**kw)]
        if kind.startswith("rect") and a == b:
            return None
        return mk("area", "math_grade", lang, q, "num", str(ans), steps, diff="easy", unit=unit, variant=v_ + "_" + kind)
    if v_ == "floor":
        L, W = rng.randint(3, 14), rng.randint(2, 12)
        if en and U == "ft":
            L, W = rng.randint(8, 25), rng.randint(6, 20)
        if L < W:
            L, W = W, L
        p = F(rng.randrange(150, 6000, 25), 100) if en else F(rng.randrange(40, 400, 5))
        A = L * W
        cost = A * p
        fm = money_fmt(lang, [p, cost])
        kw = dict(L=L, W=W, A=A, P=fm(p), C=fm(cost), nm=nm)
        if en:
            kw.update(uw=uw, u2w=u2w, U=U, his=his)
            q = fmt(rng, ["A rectangular room is {L} {uw} long and {W} {uw} wide. Carpet costs {P} per square {unit1}. How much does it cost to carpet the whole floor?",
                          "{nm} wants to cover {his} {L} {U} by {W} {U} patio with tiles that cost {P} per square {unit1}. What is the total cost of the tiles?",
                          "Flooring for a {L}-{unit1} by {W}-{unit1} office costs {P} per square {unit1}. Find the cost of flooring the office."],
                    dict(kw, unit1="meter" if U == "m" else "foot"))
            steps = [fmt(rng, ["Area: {L} × {W} = {A} {u2w}.", "Floor area: {L} × {W} = {A} {u2w}."], kw), fmt(rng, ["Cost: {A} × {P} = {C}.", "{A} × {P} = {C}."], kw)]
            unit = "dollars"
        else:
            q = fmt(rng, ["{nm}家客厅长{L}米，宽{W}米，铺每平方米{P}元的木地板，一共需要多少元？", "一间教室长{L}米，宽{W}米，在地面上铺每平方米{P}元的地胶，共需多少钱？",
                          "一块长方形草坪长{L}米，宽{W}米，每平方米草皮{P}元，铺满这块草坪需要多少元？"], kw)
            steps = [fmt(rng, ["面积：{L} × {W} = {A}（平方米）。"], kw), fmt(rng, ["费用：{A} × {P} = {C}（元）。", "{A} × {P} = {C}（元）。"], kw)]
            unit = "元"
        return mk("area", "math_grade", lang, q, "num", num(cost), steps, unit=unit, variant=v_)
    if v_ == "fence":
        L, W = rng.randint(5, 40), rng.randint(3, 30)
        if L == W:
            return None
        wall = (not en) and rng.random() < 0.5
        gate = 0 if wall or rng.random() < 0.5 else rng.randint(1, 3)
        per = 2 * (L + W)
        need = (L + 2 * W) if wall else per - gate
        p = F(rng.randrange(200, 3000, 25), 100) if en else F(rng.randrange(5, 80))
        cost = need * p
        fm = money_fmt(lang, [p, cost])
        kw = dict(L=L, W=W, per=per, g=gate, need=need, P=fm(p), C=fm(cost), nm=nm, LW=L + W, W2=2 * W)
        if en:
            kw.update(uw=uw, U=U, unit1="meter" if U == "m" else "foot")
            if gate:
                q = fmt(rng, ["A rectangular garden is {L} {uw} by {W} {uw}. Fencing will go all around it except for a {g}-{unit1} gate. If fencing costs {P} per {unit1}, what is the total cost?",
                              "{nm} fences a {L} {U} by {W} {U} yard, leaving a {g} {U} opening for a gate. Fencing costs {P} per {unit1}. How much does the fencing cost?"], kw)
                steps = [fmt(rng, ["Perimeter: 2 × ({L} + {W}) = {per} {U}.", "2 × ({L} + {W}) = {per} {U} around."], kw),
                         fmt(rng, ["Fencing needed: {per} − {g} = {need} {U}.", "Minus the gate: {per} − {g} = {need} {U}."], kw),
                         fmt(rng, ["Cost: {need} × {P} = {C}.", "{need} × {P} = {C}."], kw)]
            else:
                q = fmt(rng, ["A rectangular garden measures {L} {uw} by {W} {uw}. Fencing costs {P} per {unit1}. How much does it cost to fence the whole garden?",
                              "How much will it cost to put a fence around a {L} {U} by {W} {U} rectangular field if fencing costs {P} per {unit1}?"], kw)
                steps = [fmt(rng, ["Perimeter: 2 × ({L} + {W}) = {per} {U}.", "2 × ({L} + {W}) = {per} {U}."], kw), fmt(rng, ["Cost: {per} × {P} = {C}.", "{per} × {P} = {C}."], kw)]
            unit = "dollars"
        else:
            if wall:
                q = fmt(rng, ["一块长方形菜地长{L}米，宽{W}米，一条长边靠墙，其余三边围上篱笆。篱笆每米{P}元，一共需要多少元？",
                              "养殖户靠墙围一个长方形鸡圈，靠墙的一边长{L}米，另一边长{W}米，围栏每米{P}元，围栏一共要花多少钱？"], kw)
                steps = [fmt(rng, ["篱笆长：{L} + {W} × 2 = {need}（米）。", "需要围 {L} + {W2} = {need}（米）。"], kw), fmt(rng, ["{need} × {P} = {C}（元）。"], kw)]
            elif gate:
                q = fmt(rng, ["一个长方形花园长{L}米，宽{W}米，四周围上栅栏，留出{g}米宽的门。栅栏每米{P}元，一共需要多少元？"], kw)
                steps = [fmt(rng, ["周长：({L} + {W}) × 2 = {per}（米）。"], kw), fmt(rng, ["栅栏长：{per} − {g} = {need}（米）。"], kw), fmt(rng, ["{need} × {P} = {C}（元）。"], kw)]
            else:
                q = fmt(rng, ["一个长方形操场长{L}米，宽{W}米，在四周围上护栏，护栏每米{P}元，一共需要多少元？", "给一块长{L}米、宽{W}米的长方形花坛围一圈篱笆，每米篱笆{P}元，要花多少钱？"], kw)
                steps = [fmt(rng, ["周长：({L} + {W}) × 2 = {per}（米）。"], kw), fmt(rng, ["{per} × {P} = {C}（元）。"], kw)]
            unit = "元"
        return mk("area", "math_grade", lang, q, "num", num(cost), steps, unit=unit, variant=v_)
    if v_ == "tiles":
        s = ch(rng, (20, 25, 30, 40, 50, 60, 80))
        nl, nw = rng.randint(4, 30), rng.randint(4, 25)
        Lc, Wc = s * nl, s * nw
        if Lc % 10 or Wc % 10:
            return None
        L, W = num(F(Lc, 100)), num(F(Wc, 100))
        cnt = nl * nw
        kw = dict(s=s, L=L, W=W, Lc=Lc, Wc=Wc, nl=nl, nw=nw, c=cnt, nm=nm)
        if en:
            q = fmt(rng, ["A floor measuring {L} m by {W} m is covered with square tiles {s} cm on a side. How many tiles are needed?",
                          "{nm} tiles a {L} m × {W} m kitchen floor using square tiles with {s} cm sides. How many tiles does {nm} need?"], kw)
            steps = [fmt(rng, ["Along the length: {Lc} ÷ {s} = {nl} tiles.", "{L} m = {Lc} cm, so {Lc} ÷ {s} = {nl} tiles per row."], kw),
                     fmt(rng, ["Along the width: {Wc} ÷ {s} = {nw} tiles.", "{W} m = {Wc} cm, so {Wc} ÷ {s} = {nw} rows."], kw),
                     fmt(rng, ["Total: {nl} × {nw} = {c}.", "{nl} × {nw} = {c} tiles."], kw)]
        else:
            q = fmt(rng, ["用边长{s}厘米的正方形地砖铺一间长{L}米、宽{W}米的房间地面，需要多少块地砖？", "一间教室长{L}米，宽{W}米，用边长是{s}厘米的方砖铺地，一共需要多少块？"], kw)
            steps = [fmt(rng, ["长边：{Lc} ÷ {s} = {nl}（块）。", "{L}米 = {Lc}厘米，{Lc} ÷ {s} = {nl}（块）。"], kw),
                     fmt(rng, ["宽边：{Wc} ÷ {s} = {nw}（块）。", "{W}米 = {Wc}厘米，{Wc} ÷ {s} = {nw}（块）。"], kw),
                     fmt(rng, ["一共：{nl} × {nw} = {c}（块）。"], kw)]
        return mk("area", "math_grade", lang, q, "num", str(cnt), steps, unit=None if en else "块", variant=v_)
    if v_ == "paint":
        L, W, H = rng.randint(3, 10), rng.randint(3, 8), F(rng.randrange(25, 40, 5), 10)
        walls = 2 * (L + W) * H
        dw = F(rng.randrange(20, 120, 5), 10)
        area = walls - dw
        if area <= 0 or not is_dec(area, 1):
            return None
        kw = dict(L=L, W=W, H=num(H), P=2 * (L + W), WA=num(walls), D=num(dw), A=num(area), nm=nm)
        if en:
            q = fmt(rng, ["A room is {L} m long, {W} m wide and {H} m high. The four walls will be painted, except for doors and windows totaling {D} m². How many square meters will be painted?",
                          "{nm} is painting the four walls of a bedroom {L} m long, {W} m wide and {H} m tall. Windows and the door take up {D} square meters. What area gets painted?"], kw)
            steps = [fmt(rng, ["Perimeter of the floor: 2 × ({L} + {W}) = {P} m.", "Around the room: 2 × ({L} + {W}) = {P} m."], kw),
                     fmt(rng, ["Wall area: {P} × {H} = {WA} m².", "Four walls: {P} × {H} = {WA} m²."], kw),
                     fmt(rng, ["Paint area: {WA} − {D} = {A} m².", "Subtract openings: {WA} − {D} = {A} m²."], kw)]
            unit = "m^2"
        else:
            q = fmt(rng, ["一间教室长{L}米，宽{W}米，高{H}米。要粉刷教室的四面墙壁，扣除门窗面积{D}平方米，粉刷的面积是多少平方米？",
                          "{nm}家要粉刷卧室的四面墙，卧室长{L}米、宽{W}米、高{H}米，门窗面积共{D}平方米，需要粉刷多少平方米？"], kw)
            steps = [fmt(rng, ["四面墙的面积：({L} + {W}) × 2 × {H} = {WA}（平方米）。"], kw), fmt(rng, ["扣除门窗：{WA} − {D} = {A}（平方米）。"], kw)]
            unit = "平方米"
        return mk("area", "math_grade", lang, q, "num", num(area), steps, unit=unit, variant=v_)
    if v_ == "lshape":
        A_, B_ = rng.randint(6, 30), rng.randint(6, 30)
        a, b = rng.randint(2, A_ - 2), rng.randint(2, B_ - 2)
        ask_per = rng.random() < 0.35
        big, cut = A_ * B_, a * b
        area, per = big - cut, 2 * (A_ + B_)
        kw = dict(A=A_, B=B_, a=a, b=b, big=big, cut=cut, ar=area, per=per)
        if en:
            uu = ch(rng, ("m", "ft"))
            kw["u"] = uu
            q = fmt(rng, ["An L-shaped patio is made by removing a {a} {u} by {b} {u} rectangle from one corner of a {A} {u} by {B} {u} rectangle. What is its {what}?",
                          "A {A} {u} × {B} {u} rectangular lawn has a {a} {u} × {b} {u} corner taken out for a shed, leaving an L shape. Find the {what} of the L-shaped lawn."],
                    dict(kw, what="perimeter" if ask_per else "area"))
            if ask_per:
                steps = [fmt(rng, ["Cutting a corner does not change the perimeter: the two inner edges replace equal outer lengths."], kw),
                         fmt(rng, ["Perimeter: 2 × ({A} + {B}) = {per} {u}."], kw)]
                unit = uu
            else:
                steps = [fmt(rng, ["Full rectangle: {A} × {B} = {big}.", "Whole area: {A} × {B} = {big}."], kw), fmt(rng, ["Corner: {a} × {b} = {cut}.", "Removed: {a} × {b} = {cut}."], kw),
                         fmt(rng, ["L-shape: {big} − {cut} = {ar} square {u}.", "{big} − {cut} = {ar}."], kw)]
                unit = uu + "^2"
        else:
            q = fmt(rng, ["从一个长{A}米、宽{B}米的长方形草坪的一角，划出一个长{a}米、宽{b}米的长方形建花坛，剩下的L形草坪的{what}是多少？",
                          "一块长{A}米、宽{B}米的长方形空地，在一个角上盖了长{a}米、宽{b}米的小屋，剩余部分呈L形，求剩余部分的{what}。"],
                    dict(kw, what="周长" if ask_per else "面积"))
            if ask_per:
                steps = [fmt(rng, ["剪去一角后，两条内边的长度正好补上外边缺少的部分，周长不变。"], kw), fmt(rng, ["周长：({A} + {B}) × 2 = {per}（米）。"], kw)]
                unit = "米"
            else:
                steps = [fmt(rng, ["大长方形：{A} × {B} = {big}（平方米）。"], kw), fmt(rng, ["去掉的部分：{a} × {b} = {cut}（平方米）。"], kw),
                         fmt(rng, ["剩余：{big} − {cut} = {ar}（平方米）。"], kw)]
                unit = "平方米"
        return mk("area", "math_grade", lang, q, "num", str(per if ask_per else area), steps, unit=unit, variant=v_)
    if v_ == "path":
        a, b, w = rng.randint(4, 30), rng.randint(3, 25), ch(rng, (1, 2, 3, F(1, 2), F(3, 2)))
        A2, B2 = a + 2 * w, b + 2 * w
        outer, inner = A2 * B2, a * b
        path = outer - inner
        kw = dict(a=a, b=b, w=num(w), A2=num(A2), B2=num(B2), o=num(outer), i=inner, p=num(path))
        if en:
            q = fmt(rng, ["A rectangular pool is {a} m by {b} m. A walkway {w} m wide runs all the way around it. What is the area of the walkway?",
                          "A {a} m × {b} m flower bed is surrounded by a gravel path {w} m wide. Find the area of the path."], kw)
            steps = [fmt(rng, ["Outer rectangle: ({a} + 2 × {w}) × ({b} + 2 × {w}) = {A2} × {B2} = {o} m².", "With the path: {A2} m × {B2} m = {o} m²."], kw),
                     fmt(rng, ["Inner area: {a} × {b} = {i} m².", "Pool or bed alone: {a} × {b} = {i} m²."], kw),
                     fmt(rng, ["Path: {o} − {i} = {p} m².", "{o} − {i} = {p} m²."], kw)]
            unit = "m^2"
        else:
            q = fmt(rng, ["一个长方形水池长{a}米，宽{b}米，在它四周铺一条宽{w}米的小路，小路的面积是多少平方米？", "长{a}米、宽{b}米的长方形花坛四周有一条宽{w}米的石子路，石子路的面积是多少平方米？"], kw)
            steps = [fmt(rng, ["外围长方形：({a} + {w} × 2) × ({b} + {w} × 2) = {A2} × {B2} = {o}（平方米）。"], kw), fmt(rng, ["里面：{a} × {b} = {i}（平方米）。"], kw),
                     fmt(rng, ["小路：{o} − {i} = {p}（平方米）。"], kw)]
            unit = "平方米"
        return mk("area", "math_grade", lang, q, "num", num(path), steps, unit=unit, variant=v_)
    # square from perimeter
    s = rng.randint(2, 50)
    P = 4 * s
    A = s * s
    kw = dict(P=P, s=s, A=A)
    if en:
        uu = ch(rng, ("cm", "m", "in"))
        kw["u"] = uu
        q = fmt(rng, ["A square has a perimeter of {P} {u}. What is its area?", "The fence around a square garden is {P} {u} long. Find the garden's area."], kw)
        steps = [fmt(rng, ["Side: {P} ÷ 4 = {s} {u}.", "Each side is {P} ÷ 4 = {s} {u}."], kw), fmt(rng, ["Area: {s} × {s} = {A}.", "{s} × {s} = {A} square {u}."], kw)]
        unit = uu + "^2"
    else:
        uu = ch(rng, ("厘米", "米"))
        kw["u"] = uu
        q = fmt(rng, ["一个正方形的周长是{P}{u}，它的面积是多少平方{u}？", "用一根长{P}{u}的铁丝正好围成一个正方形，这个正方形的面积是多少平方{u}？"], kw)
        steps = [fmt(rng, ["边长：{P} ÷ 4 = {s}（{u}）。"], kw), fmt(rng, ["面积：{s} × {s} = {A}（平方{u}）。"], kw)]
        unit = "平方" + uu
    return mk("area", "math_grade", lang, q, "num", str(A), steps, unit=unit, variant=v_)


# =============================================================================================================== 12. simple interest
def g_interest(rng, lang):
    v_ = ch(rng, ("interest", "interest", "total", "rate", "time", "principal"))
    en = lang == "en"
    P = rng.randrange(500, 30001, ch(rng, (100, 500, 1000)))
    r = F(ch(rng, ("1.5", "1.75", "2", "2.25", "2.5", "2.75", "3", "3.5", "4", "4.5", "5", "6")))
    t = rng.randint(1, 6)
    I = P * r * t / 100
    if not is_dec(I, 2):
        return None
    tot = P + I
    fm = money_fmt(lang, [I, tot, P, P * r / 100, P * t])
    kw = dict(P=fm(P), r=num(r), t=t, I=fm(I), T=fm(tot), Pr=fm(P * r / 100), y="year" if t == 1 else "years")
    if en:
        nm, he, his = en_person(rng)
        kw.update(nm=nm, he=he)
    else:
        nm = zh_name(rng)
        kw.update(nm=nm, el=zh_elder(rng))
    if v_ == "interest":
        if en:
            q = fmt(rng, ["{nm} deposits {P} in an account that pays {r}% simple interest per year. How much interest does {he} earn in {t} {y}?",
                          "A loan of {P} is charged {r}% simple interest per year. What is the interest after {t} {y}?",
                          "Find the simple interest on {P} at {r}% per year for {t} {y}."], kw)
            steps = [fmt(rng, ["Interest: {P} × {r}% × {t} = {I}.", "I = P × r × t = {P} × {r}% × {t} = {I}."], kw)]
            if rng.random() < 0.4:
                steps = [fmt(rng, ["One year: {P} × {r}% = {Pr}.", "Yearly interest: {P} × {r}% = {Pr}."], kw), fmt(rng, ["{t} {y}: {Pr} × {t} = {I}."], kw)]
        else:
            q = fmt(rng, ["{nm}把{P}元存入银行，存期{t}年，年利率{r}%。到期时可以得到利息多少元？", "{el}向银行贷款{P}元，年利率{r}%，{t}年后应付利息多少元？",
                          "{el}在银行存了{P}元，定期{t}年，年利率是{r}%，到期后能得到多少元利息？"], kw)
            steps = [fmt(rng, ["利息 = 本金 × 利率 × 存期：{P} × {r}% × {t} = {I}（元）。", "{P} × {r}% × {t} = {I}（元）。"], kw)]
        ans = I
    elif v_ == "total":
        if en:
            q = fmt(rng, ["{nm} puts {P} into a savings account earning {r}% simple interest per year. How much will be in the account after {t} {y}?",
                          "An investment of {P} earns simple interest at {r}% per year. What is it worth after {t} {y}?"], kw)
            steps = [fmt(rng, ["Interest: {P} × {r}% × {t} = {I}.", "I = {P} × {r}% × {t} = {I}."], kw), fmt(rng, ["Total: {P} + {I} = {T}.", "{P} + {I} = {T}."], kw)]
        else:
            q = fmt(rng, ["{nm}把{P}元存入银行，存期{t}年，年利率{r}%。到期时一共可以取出多少元？", "{el}存入银行{P}元，年利率{r}%，存{t}年，到期时本金和利息一共多少元？"], kw)
            steps = [fmt(rng, ["利息：{P} × {r}% × {t} = {I}（元）。"], kw), fmt(rng, ["本息和：{P} + {I} = {T}（元）。"], kw)]
        ans = tot
    elif v_ == "rate":
        kw["PT"] = fm(P * t)
        if en:
            q = fmt(rng, ["{nm} earned {I} in simple interest on {P} over {t} {y}. What was the annual interest rate, in percent?",
                          "A deposit of {P} earned {I} of simple interest in {t} {y}. Find the yearly interest rate as a percentage."], kw)
            steps = [fmt(rng, ["Rate: {I} ÷ ({P} × {t}) = {r}%.", "r = I ÷ (P × t) = {I} ÷ {PT} = {r}%."], kw)]
        else:
            q = fmt(rng, ["{nm}把{P}元存入银行，{t}年后得到利息{I}元，年利率是百分之几？", "{el}存款{P}元，存期{t}年，到期得利息{I}元，年利率是多少？"], kw)
            steps = [fmt(rng, ["年利率：{I} ÷ {t} ÷ {P} = {r}%。", "利率 = 利息 ÷ (本金 × 存期) = {I} ÷ {PT} = {r}%。"], kw)]
        ans = r
        return mk("interest", "math_grade", lang, q, "num", num(ans), steps, unit="%", variant=v_)
    elif v_ == "time":
        if en:
            q = fmt(rng, ["How many years does it take {P} to earn {I} of simple interest at {r}% per year?",
                          "{nm} invested {P} at {r}% simple interest per year and earned {I} in interest. For how many years was the money invested?"], kw)
            steps = [fmt(rng, ["Interest per year: {P} × {r}% = {Pr}.", "One year earns {P} × {r}% = {Pr}."], kw), fmt(rng, ["Years: {I} ÷ {Pr} = {t}.", "{I} ÷ {Pr} = {t}."], kw)]
        else:
            q = fmt(rng, ["{nm}把{P}元存入银行，年利率{r}%，到期时得到利息{I}元。{nm}存了几年？", "{el}贷款{P}元，年利率{r}%，一共付利息{I}元，贷款期限是几年？"], kw)
            steps = [fmt(rng, ["每年利息：{P} × {r}% = {Pr}（元）。"], kw), fmt(rng, ["年数：{I} ÷ {Pr} = {t}（年）。"], kw)]
        return mk("interest", "math_grade", lang, q, "num", str(t), steps, unit="years" if en else "年", variant=v_)
    else:
        kw["rt"] = num(r * t)
        if en:
            q = fmt(rng, ["What principal earns {I} of simple interest in {t} {y} at {r}% per year?",
                          "{nm} earned {I} in simple interest over {t} {y} at {r}% per year. How much did {he} deposit?"], kw)
            steps = [fmt(rng, ["Total rate over {t} {y}: {r}% × {t} = {rt}%.", "Over {t} {y} the interest is {r}% × {t} = {rt}% of the principal."], kw),
                     fmt(rng, ["Principal: {I} ÷ {rt}% = {P}.", "{I} ÷ {rt}% = {P}."], kw)]
        else:
            q = fmt(rng, ["{nm}在银行存了一笔钱，存期{t}年，年利率{r}%，到期得到利息{I}元。{nm}存入的本金是多少元？"], kw)
            steps = [fmt(rng, ["{t}年的利率合计：{r}% × {t} = {rt}%。"], kw), fmt(rng, ["本金：{I} ÷ {rt}% = {P}（元）。"], kw)]
        ans = P
    return mk("interest", "math_grade", lang, q, "num", num(ans), steps, unit="dollars" if en else "元", variant=v_)


# =============================================================================================================== 13. comparisons ("how many more")
EN_COLL = ["stickers", "marbles", "baseball cards", "stamps", "seashells", "comic books", "toy cars", "postcards", "coins", "trading cards", "beads", "bottle caps"]
ZH_COLL = [("邮票", "张"), ("贴纸", "张"), ("玻璃球", "颗"), ("故事书", "本"), ("贝壳", "个"), ("卡片", "张"), ("千纸鹤", "只"), ("小红花", "朵"), ("树叶标本", "片")]


def g_compare(rng, lang):
    v_ = ch(rng, ("chain", "pages", "times", "equalize", "transfer", "collect"))
    en = lang == "en"
    if en:
        X, Y, Z = en_names(rng, 3)
        c = ch(rng, EN_COLL)
    else:
        X, Y, Z = zh_names(rng, 3)
        c, mw = ch(rng, ZH_COLL)
    if v_ == "chain":
        a, b, k = rng.randint(5, 90), rng.randint(2, 40), rng.randint(2, 4)
        y = a + b
        z = k * y
        ask_tot = rng.random() < 0.4
        ans = a + y + z if ask_tot else z - a
        kw = dict(locals())
        if en:
            q = fmt(rng, ["{X} has {a} {c}. {Y} has {b} more than {X}, and {Z} has {k} times as many as {Y}. ",
                          "{X} owns {a} {c}; {Y} owns {b} more {c} than {X}; {Z} owns {k} times as many {c} as {Y}. "], kw) + \
                ("How many {c} do the three have altogether?" if ask_tot else "How many more {c} does {Z} have than {X}?").format(**kw)
            steps = [fmt(rng, ["{Y}: {a} + {b} = {y}.", "{Y} has {a} + {b} = {y}."], kw), fmt(rng, ["{Z}: {k} × {y} = {z}.", "{Z} has {k} × {y} = {z}."], kw)]
            steps.append(fmt(rng, ["Altogether: {a} + {y} + {z} = {ans}."], kw) if ask_tot else fmt(rng, ["Difference: {z} − {a} = {ans}.", "{z} − {a} = {ans}."], kw))
            unit = None
        else:
            q = fmt(rng, ["{X}有{a}{mw}{c}，{Y}比{X}多{b}{mw}，{Z}的{c}数量是{Y}的{k}倍。", "{X}收集了{a}{mw}{c}，{Y}收集的比{X}多{b}{mw}，{Z}收集的是{Y}的{k}倍。"], kw) + \
                ("三人一共有多少{mw}？" if ask_tot else "{Z}比{X}多多少{mw}？").format(**kw)
            steps = [fmt(rng, ["{Y}：{a} + {b} = {y}（{mw}）。"], kw), fmt(rng, ["{Z}：{y} × {k} = {z}（{mw}）。"], kw)]
            steps.append(fmt(rng, ["一共：{a} + {y} + {z} = {ans}（{mw}）。"], kw) if ask_tot else fmt(rng, ["{z} − {a} = {ans}（{mw}）。"], kw))
            unit = mw
        return mk("compare", "math_grade", lang, q, "num", str(ans), steps, unit=unit, variant=v_)
    if v_ == "pages":
        a, b, k = rng.randint(20, 80), rng.randint(3, 15), rng.randint(2, 3)
        t = a - b
        w = k * t
        tot = a + t + w
        kw = dict(locals())
        if en:
            q = fmt(rng, ["{X} read {a} pages on Monday, {b} fewer pages on Tuesday, and {k} times Tuesday's amount on Wednesday. How many pages did {X} read over the three days?",
                          "On Monday {X} read {a} pages of a novel. On Tuesday {X} read {b} pages fewer than on Monday, and on Wednesday {k} times as many as on Tuesday. What is the total number of pages read?"], kw)
            steps = [fmt(rng, ["Tuesday: {a} − {b} = {t}.", "Tuesday's pages: {a} − {b} = {t}."], kw), fmt(rng, ["Wednesday: {k} × {t} = {w}.", "Wednesday's pages: {k} × {t} = {w}."], kw),
                     fmt(rng, ["Total: {a} + {t} + {w} = {tot}.", "{a} + {t} + {w} = {tot} pages."], kw)]
            unit = "pages"
        else:
            q = fmt(rng, ["{X}读一本书，第一天读了{a}页，第二天比第一天少读{b}页，第三天读的页数是第二天的{k}倍。三天一共读了多少页？",
                          "{X}第一天读了{a}页书，第二天读的比第一天少{b}页，第三天读的是第二天的{k}倍，三天共读多少页？"], kw)
            steps = [fmt(rng, ["第二天：{a} − {b} = {t}（页）。"], kw), fmt(rng, ["第三天：{t} × {k} = {w}（页）。"], kw), fmt(rng, ["一共：{a} + {t} + {w} = {tot}（页）。"], kw)]
            unit = "页"
        return mk("compare", "math_grade", lang, q, "num", str(tot), steps, unit=unit, variant=v_)
    if v_ == "times":
        a, k = rng.randint(6, 300), rng.randint(2, 6)
        y = k * a
        d = y - a
        km = k - 1
        kw = dict(locals())
        if en:
            fm = money_fmt("en", [a])
            kw.update(A=fm(a), Yv=fm(y), D=fm(d))
            q = fmt(rng, ["{X} saved {A} this month. {Y} saved {k} times as much. How much more did {Y} save than {X}?",
                          "{Y} raised {k} times as much money for charity as {X}, who raised {A}. How much more did {Y} raise?"], kw)
            steps = [fmt(rng, ["{Y}: {k} × {A} = {Yv}.", "{Y} saved {k} × {A} = {Yv}."], kw), fmt(rng, ["{Yv} − {A} = {D}.", "Difference: {Yv} − {A} = {D}."], kw)]
            if rng.random() < 0.3:
                steps = [fmt(rng, ["{Y} has {km} extra shares of {A}: {km} × {A} = {D}."], kw)]
            unit = "dollars"
        else:
            q = fmt(rng, ["{X}这个月存了{a}元，{Y}存的钱是{X}的{k}倍。{Y}比{X}多存了多少元？", "{X}为灾区捐了{a}元，{Y}捐的是{X}的{k}倍，{Y}比{X}多捐多少元？"], kw)
            steps = [fmt(rng, ["{Y}：{a} × {k} = {y}（元）。"], kw), fmt(rng, ["{y} − {a} = {d}（元）。"], kw)]
            if rng.random() < 0.3:
                steps = [fmt(rng, ["{Y}比{X}多 {k} − 1 = {km} 倍：{a} × {km} = {d}（元）。"], kw)]
            unit = "元"
        return mk("compare", "math_grade", lang, q, "num", str(d), steps, unit=unit, variant=v_)
    if v_ == "equalize":
        b = rng.randint(5, 80)
        a = b + 2 * rng.randint(1, 40)
        d = a - b
        g = d // 2
        kw = dict(locals())
        if en:
            q = fmt(rng, ["{X} has {a} {c} and {Y} has {b}. How many {c} must {X} give to {Y} so that they have the same number?",
                          "{X} owns {a} {c}, while {Y} owns {b}. If {X} hands some to {Y} so they end up with equal amounts, how many does {X} hand over?"], kw)
            steps = [fmt(rng, ["Difference: {a} − {b} = {d}.", "{X} has {a} − {b} = {d} more."], kw), fmt(rng, ["Give half the difference: {d} ÷ 2 = {g}.", "{d} ÷ 2 = {g}."], kw)]
            unit = None
        else:
            q = fmt(rng, ["{X}有{a}{mw}{c}，{Y}有{b}{mw}。{X}要给{Y}多少{mw}，两人的{c}才能一样多？", "{X}和{Y}分别有{c}{a}{mw}和{b}{mw}，{X}给{Y}几{mw}后两人同样多？"], kw)
            steps = [fmt(rng, ["相差：{a} − {b} = {d}（{mw}）。"], kw), fmt(rng, ["给出相差数的一半：{d} ÷ 2 = {g}（{mw}）。"], kw)]
            unit = mw
        return mk("compare", "math_grade", lang, q, "num", str(g), steps, unit=unit, variant=v_)
    if v_ == "transfer":
        a, b = rng.randint(20, 120), rng.randint(5, 80)
        g = rng.randint(1, 20)
        x2, y2 = a - g, b + g
        d = x2 - y2
        if d <= 0:
            return None
        kw = dict(locals())
        if en:
            q = fmt(rng, ["{X} has {a} {c} and {Y} has {b}. After {X} gives {g} {c} to {Y}, how many more {c} does {X} have than {Y}?",
                          "{X} starts with {a} {c} and {Y} with {b}. {X} then gives {Y} {g} of them. How many more does {X} have now?"], kw)
            steps = [fmt(rng, ["{X}: {a} − {g} = {x2}.", "{X} now has {a} − {g} = {x2}."], kw), fmt(rng, ["{Y}: {b} + {g} = {y2}.", "{Y} now has {b} + {g} = {y2}."], kw),
                     fmt(rng, ["{x2} − {y2} = {d}.", "Difference: {x2} − {y2} = {d}."], kw)]
            unit = None
        else:
            q = fmt(rng, ["{X}有{a}{mw}{c}，{Y}有{b}{mw}。{X}送给{Y}{g}{mw}后，{X}比{Y}多几{mw}？", "{X}原有{c}{a}{mw}，{Y}原有{b}{mw}，{X}给了{Y}{g}{mw}，这时{X}比{Y}多多少{mw}？"], kw)
            steps = [fmt(rng, ["{X}：{a} − {g} = {x2}（{mw}）。"], kw), fmt(rng, ["{Y}：{b} + {g} = {y2}（{mw}）。"], kw), fmt(rng, ["{x2} − {y2} = {d}（{mw}）。"], kw)]
            unit = mw
        return mk("compare", "math_grade", lang, q, "num", str(d), steps, unit=unit, variant=v_)
    a, b = rng.randint(10, 150), rng.randint(10, 150)
    s = a + b
    cc = rng.randint(10, s - 1)
    d = s - cc
    kw = dict(locals())
    if en:
        thing = ch(rng, ["cans", "bottles", "newspapers", "pine cones", "aluminum cans"])
        kw["t"] = thing
        q = fmt(rng, ["For a recycling drive, {X} collected {a} {t} on Saturday and {b} on Sunday. {Y} collected {cc} {t} over the weekend. How many more {t} did {X} collect than {Y}?",
                      "{X} gathered {a} {t} in the morning and {b} in the afternoon, while {Y} gathered {cc} all day. How many more did {X} gather?"], kw)
        steps = [fmt(rng, ["{X}: {a} + {b} = {s}.", "{X}'s total: {a} + {b} = {s}."], kw), fmt(rng, ["{s} − {cc} = {d}.", "Difference: {s} − {cc} = {d}."], kw)]
        unit = None
    else:
        q = fmt(rng, ["{X}星期六收集了{a}个塑料瓶，星期日收集了{b}个；{Y}两天一共收集了{cc}个。{X}比{Y}多收集了多少个？",
                      "植树节，{X}上午种了{a}棵树苗，下午种了{b}棵；{Y}一天种了{cc}棵。{X}比{Y}多种了多少棵？"], kw)
        u = "个" if "塑料瓶" in q else "棵"
        kw["u"] = u
        steps = [fmt(rng, ["{X}：{a} + {b} = {s}（{u}）。"], kw), fmt(rng, ["{s} − {cc} = {d}（{u}）。"], kw)]
        unit = u
    return mk("compare", "math_grade", lang, q, "num", str(d), steps, unit=unit, variant=v_)


# =============================================================================================================== 14. remainders (full boxes / vehicles / leftovers)
EN_PACK_ITEMS = [("eggs", "cartons"), ("cupcakes", "boxes"), ("pencils", "packs"), ("apples", "crates"), ("muffins", "trays"), ("oranges", "bags"),
                 ("tennis balls", "cans"), ("cookies", "tins"), ("books", "boxes"), ("plants", "trays")]
ZH_PACK_ITEMS = [("鸡蛋", "个", "盒"), ("苹果", "个", "箱"), ("铅笔", "支", "盒"), ("月饼", "个", "盒"), ("桃子", "个", "筐"), ("饼干", "块", "袋"),
                 ("乒乓球", "个", "盒"), ("图书", "本", "箱")]


def g_remainder(rng, lang):
    v_ = ch(rng, ("full", "left", "vehicles", "afford", "afford_left", "tables"))
    en = lang == "en"
    k = rng.randint(4, 25)
    N = rng.randint(k + 1, 40 * k)
    q_, r = divmod(N, k)
    if r == 0:
        return None
    up = q_ + 1
    if en:
        nm, he, his = en_person(rng)
    else:
        nm = zh_name(rng)
    if v_ in ("full", "left"):
        if en:
            it, box = ch(rng, EN_PACK_ITEMS)
            kw = dict(locals())
            pre = fmt(rng, ["{nm} packs {N} {it} into {box} that hold {k} each. ", "There are {N} {it}, and each of the {box} holds {k}. ",
                            "A farm has {N} {it} to pack, {k} per {box1}. "], dict(kw, box1=box[:-1] if not box.endswith("es") else box[:-2]))
            tail = "How many full {box} can be filled?" if v_ == "full" else "How many {it} are left over after filling as many {box} as possible?"
            q = pre + tail.format(**kw)
            steps = [fmt(rng, ["{N} ÷ {k} = {q_} remainder {r}.", "{N} = {k} × {q_} + {r}."], kw)]
            if v_ == "full":
                steps.append(fmt(rng, ["So {q_} {box} are full.", "{q_} full {box}, with {r} {it} over."], kw))
            unit = None
        else:
            it, mw, box = ch(rng, ZH_PACK_ITEMS)
            kw = dict(locals())
            pre = fmt(rng, ["一共有{N}{mw}{it}，每{k}{mw}装一{box}，", "{nm}家收获了{N}{mw}{it}，每{box}装{k}{mw}，", "把{N}{mw}{it}装进{box}里，每{box}装{k}{mw}，"], kw)
            tail = "最多可以装满多少{box}？" if v_ == "full" else "装满后还剩几{mw}？"
            q = pre + tail.format(**kw)
            steps = [fmt(rng, ["{N} ÷ {k} = {q_}……{r}。"], kw)]
            if v_ == "full":
                steps.append(fmt(rng, ["所以能装满{q_}{box}，还剩{r}{mw}。"], kw))
            unit = box if v_ == "full" else mw
        ans = q_ if v_ == "full" else r
        return mk("remainder", "math_grade", lang, q, "num", str(ans), steps, unit=unit, variant=v_)
    if v_ in ("vehicles", "tables"):
        kw = dict(locals())
        if en:
            if v_ == "vehicles":
                q = fmt(rng, ["{N} students are going on a field trip. Each van holds {k} students. How many vans are needed?",
                              "A tour group of {N} people must cross a lake by boat. Each boat carries at most {k} people. What is the least number of boat trips needed if one boat is used?",
                              "{N} fans are taking buses to the game, and each bus seats {k}. How many buses are required?"], kw)
            else:
                q = fmt(rng, ["{N} guests are coming to a banquet, and each table seats {k}. How many tables are needed?",
                              "A teacher is arranging {N} students into teams of at most {k}. What is the smallest number of teams possible?"], kw)
            steps = [fmt(rng, ["{N} ÷ {k} = {q_} remainder {r}.", "{N} = {k} × {q_} + {r}."], kw),
                     fmt(rng, ["The extra {r} need one more, so {q_} + 1 = {up}.", "Round up: {q_} + 1 = {up}."], kw)]
            unit = None
        else:
            if v_ == "vehicles":
                q = fmt(rng, ["有{N}名同学去春游，每辆车最多坐{k}人，至少需要租几辆车？", "{N}名游客要坐船过河，每条船最多坐{k}人，至少需要几条船？",
                              "学校组织{N}名学生参观科技馆，每辆大巴限乘{k}人，至少要安排多少辆大巴？"], kw)
            else:
                q = fmt(rng, ["婚宴上有{N}位客人，每桌坐{k}人，至少需要摆几桌？", "{N}名同学参加活动，每个小组最多{k}人，至少要分成几个小组？"], kw)
            steps = [fmt(rng, ["{N} ÷ {k} = {q_}……{r}。"], kw), fmt(rng, ["剩下的{r}人还需要再安排一个，{q_} + 1 = {up}。", "余下{r}人也要安排，所以是 {q_} + 1 = {up}。"], kw)]
            unit = None
        return mk("remainder", "math_grade", lang, q, "num", str(up), steps, unit=unit, variant=v_)
    p = rng.randint(2, 30)
    M = rng.randint(p + 1, 30 * p)
    qq, rr = divmod(M, p)
    if rr == 0:
        return None
    kw = dict(locals())
    if en:
        it = ch(rng, ["notebooks", "comic books", "movie tickets", "packs of seeds", "sketch pads", "bags of popcorn"])
        kw["it"] = it
        if v_ == "afford":
            q = fmt(rng, ["{it_c} cost ${p} each. What is the greatest number {nm} can buy with ${M}?", "{nm} has ${M}. How many {it} at ${p} each can {he} buy?"], dict(kw, it_c=it.capitalize()))
            steps = [fmt(rng, ["{M} ÷ {p} = {qq} remainder {rr}.", "{M} = {p} × {qq} + {rr}."], kw), fmt(rng, ["So at most {qq}.", "{nm} can afford {qq}."], kw)]
            ans = qq
            unit = None
        else:
            q = fmt(rng, ["{nm} has ${M} and buys as many {it} as possible at ${p} each. How much money is left?",
                          "With ${M}, {nm} buys the greatest possible number of {it} priced at ${p} apiece. How many dollars remain?"], kw)
            steps = [fmt(rng, ["{M} ÷ {p} = {qq} remainder {rr}.", "{M} = {p} × {qq} + {rr}."], kw), fmt(rng, ["{qq} items cost {p} × {qq} = {pq}, leaving {rr}."], dict(kw, pq=p * qq))]
            ans = rr
            unit = "dollars"
    else:
        it, mw = ch(rng, [("笔记本", "本"), ("故事书", "本"), ("电影票", "张"), ("冰淇淋", "个"), ("文具盒", "个"), ("足球", "个")])
        kw.update(it=it, mw=mw)
        if v_ == "afford":
            q = fmt(rng, ["{nm}有{M}元，每{mw}{it}{p}元，最多能买几{mw}？", "{it}每{mw}{p}元，{M}元最多可以买多少{mw}？"], kw)
            steps = [fmt(rng, ["{M} ÷ {p} = {qq}……{rr}。"], kw), fmt(rng, ["所以最多能买{qq}{mw}。"], kw)]
            ans = qq
            unit = mw
        else:
            q = fmt(rng, ["{nm}有{M}元，买单价{p}元的{it}，尽量多买，最后还剩多少元？", "{it}每{mw}{p}元，{nm}用{M}元买了尽可能多的{it}，还剩几元？"], kw)
            steps = [fmt(rng, ["{M} ÷ {p} = {qq}……{rr}。"], kw), fmt(rng, ["买{qq}{mw}后还剩{rr}元。"], kw)]
            ans = rr
            unit = "元"
    return mk("remainder", "math_grade", lang, q, "num", str(ans), steps, unit=unit, variant=v_)


# =============================================================================================================== 15. schedules
def g_schedule(rng, lang):
    v_ = ch(rng, ("reading", "saving", "buses", "doses", "ramp", "meetings"))
    en = lang == "en"
    if en:
        nm, he, his = en_person(rng)
    else:
        nm = zh_name(rng)
    if v_ == "reading":
        r = rng.randint(8, 60)
        P = rng.randint(3 * r, 25 * r)
        q_, rem = divmod(P, r)
        days = q_ + (1 if rem else 0)
        kw = dict(locals())
        if en:
            q = fmt(rng, ["{nm} is reading a {P}-page novel at {r} pages a day. How many days will it take to finish the book?",
                          "A {P}-page manual must be proofread at a pace of {r} pages per day. How many days does the job take?",
                          "{nm} reads {r} pages of a {P}-page biography each evening. On how many evenings does {he} read before finishing?"], kw)
            steps = [fmt(rng, ["{P} ÷ {r} = {q_} remainder {rem}.", "{P} = {r} × {q_} + {rem}."], kw) if rem else fmt(rng, ["{P} ÷ {r} = {q_}."], kw)]
            if rem:
                steps.append(fmt(rng, ["The last {rem} pages need one more day: {q_} + 1 = {days}.", "Round up to {days} days."], kw))
            unit = "days"
        else:
            q = fmt(rng, ["一本故事书共{P}页，{nm}每天看{r}页，至少要多少天才能看完？", "{nm}计划每天读{r}页书，一本{P}页的书几天能读完？"], kw)
            steps = [fmt(rng, ["{P} ÷ {r} = {q_}……{rem}。"], kw) if rem else fmt(rng, ["{P} ÷ {r} = {q_}（天）。"], kw)]
            if rem:
                steps.append(fmt(rng, ["剩下的{rem}页还要再看1天：{q_} + 1 = {days}（天）。"], kw))
            unit = "天"
        return mk("schedule", "math_grade", lang, q, "num", str(days), steps, unit=unit, variant=v_)
    if v_ == "saving":
        w = rng.randint(5, 60)
        s = rng.randint(0, 200)
        G = s + rng.randint(2 * w, 30 * w)
        need = G - s
        q_, rem = divmod(need, w)
        wk = q_ + (1 if rem else 0)
        kw = dict(locals())
        if en:
            it = ch(rng, ["a bike", "a tablet", "a guitar", "a pair of skates", "a telescope", "concert tickets"])
            kw["it"] = it
            q = fmt(rng, ["{nm} wants to buy {it} for ${G}. {He} has ${s} and saves ${w} each week. How many weeks until {he} has enough?",
                          "{it_c} costs ${G}. {nm} already has ${s} and adds ${w} a week to {his} savings. After how many weeks can {nm} afford it?"],
                    dict(kw, He=he.capitalize(), it_c=it[0].upper() + it[1:]))
            steps = [fmt(rng, ["Still needed: {G} − {s} = {need}.", "{nm} needs {G} − {s} = {need} more dollars."], kw)]
            steps.append(fmt(rng, ["{need} ÷ {w} = {q_} remainder {rem}, so {wk} weeks.", "{need} ÷ {w} = {q_} remainder {rem}; round up to {wk} weeks."], kw) if rem else
                         fmt(rng, ["{need} ÷ {w} = {wk} weeks."], kw))
            if rem:
                steps[-1] = fmt(rng, ["{need} ÷ {w} = {q_} remainder {rem}, so {wk} weeks.", "{q_} weeks is not quite enough ({rem} short of a full week's savings), so {wk} weeks."], kw)
            unit = "weeks"
        else:
            it = ch(rng, ["一辆自行车", "一个书包", "一台学习机", "一套百科全书", "一双运动鞋"])
            kw["it"] = it
            q = fmt(rng, ["{nm}想买{it}，价格是{G}元。{nm}已经存了{s}元，以后每周存{w}元，至少还要存几周？", "{it}售价{G}元，{nm}现有{s}元，每周能攒{w}元，几周后才够买？"], kw)
            steps = [fmt(rng, ["还差：{G} − {s} = {need}（元）。"], kw)]
            steps.append(fmt(rng, ["{need} ÷ {w} = {q_}……{rem}，所以需要 {q_} + 1 = {wk}（周）。"], kw) if rem else fmt(rng, ["{need} ÷ {w} = {wk}（周）。"], kw))
            unit = "周"
        return mk("schedule", "math_grade", lang, q, "num", str(wk), steps, unit=unit, variant=v_)
    if v_ == "buses":
        a, b = rng.sample((6, 8, 9, 10, 12, 15, 18, 20, 24, 25, 30, 36, 40, 45), 2)
        L = a * b // math.gcd(a, b)
        if L > 240 or L in (a, b):
            return None
        s = rng.randrange(6 * 60, 18 * 60, 5)
        e = s + L
        ask_time = rng.random() < 0.6
        clk = en_clock if en else (lambda t: zh_clock(t, 0))
        kw = dict(a=a, b=b, L=L, S=clk(s), E=clk(e), nm=nm, fa=tex_factor(factor(a)), fb=tex_factor(factor(b)))
        if en:
            pre = fmt(rng, ["Route A buses leave the terminal every {a} minutes and Route B buses every {b} minutes. Both leave together at {S}. ",
                            "One lighthouse flashes every {a} seconds and another every {b} seconds; they flash together at {S}. ".replace("seconds", "minutes"),
                            "A fountain show starts every {a} minutes and a bell rings every {b} minutes. Both happen at {S}. "], kw)
            tail = "At what time will they next coincide?" if ask_time else "How many minutes later will they next coincide?"
            steps = [fmt(rng, ["The next common time is lcm({a}, {b}) = {L} minutes later.", "Least common multiple of {a} and {b}: {L}."], kw)]
            if ask_time:
                steps.append(fmt(rng, ["{S} + {L} min = {E}.", "{L} minutes after {S} is {E}."], kw))
        else:
            pre = fmt(rng, ["1路公交车每{a}分钟发一班，2路公交车每{b}分钟发一班，{S}两路车同时发车。", "广场上的音乐喷泉每{a}分钟喷一次，钟楼每{b}分钟敲一次钟，{S}两者同时发生。"], kw)
            tail = "下一次同时发生是几点？" if ask_time else "至少再过多少分钟两者再次同时发生？"
            if "公交" in pre:
                tail = tail.replace("同时发生", "同时发车").replace("两者", "两路车")
            steps = [fmt(rng, ["{a}和{b}的最小公倍数是{L}，所以每隔{L}分钟同时一次。"], kw)]
            if ask_time:
                steps.append(fmt(rng, ["{S}再过{L}分钟是{E}。"], kw))
        q = pre + tail
        if ask_time:
            g, al = time_gold(e, lang)
            return mk("schedule", "math_grade", lang, q, "text", g, steps, aliases=al, variant=v_)
        return mk("schedule", "math_grade", lang, q, "num", str(L), steps, unit="minutes" if en else "分钟", variant=v_)
    if v_ == "doses":
        h = ch(rng, (2, 3, 4, 5, 6, 8))
        k = rng.randint(3, 5)
        s = rng.randrange(6 * 60, 10 * 60, 30)
        e = s + (k - 1) * h * 60
        if e >= 23 * 60 + 30:
            return None
        clk = en_clock if en else (lambda t: zh_clock(t, 1))
        kw = dict(h=h, k=k, k1=k - 1, S=clk(s), E=clk(e), tot=(k - 1) * h, nm=nm, nth=ORD_EN[k])
        if en:
            kw.update(he=he)
            q = fmt(rng, ["{nm} takes a dose of medicine every {h} hours, starting at {S}. At what time is the {nth} dose?",
                          "A plant-watering robot runs every {h} hours, first at {S}. When does it run for the {nth} time that day?"], kw)
            steps = [fmt(rng, ["Between the 1st and the {nth} dose there are {k1} gaps: {k1} × {h} = {tot} hours.", "{k1} intervals × {h} h = {tot} h."], kw),
                     fmt(rng, ["{S} + {tot} h = {E}.", "{tot} hours after {S} is {E}."], kw)]
        else:
            q = fmt(rng, ["{nm}每隔{h}小时吃一次药，第一次是{S}，第{k}次吃药是几点？", "一台自动浇花器每{h}小时浇一次水，第一次在{S}，当天第{k}次浇水是几点？"], kw)
            steps = [fmt(rng, ["从第1次到第{k}次有{k1}个间隔：{k1} × {h} = {tot}（小时）。"], kw), fmt(rng, ["{S}再过{tot}小时是{E}。"], kw)]
        g, al = time_gold(e, lang)
        return mk("schedule", "math_grade", lang, q, "text", g, steps, aliases=al, variant=v_)
    if v_ == "ramp":
        d0 = rng.randint(1, 5)
        e_ = ch(rng, (F(1, 2), 1, 1, 2, F(3, 2)))
        T = rng.randint(d0 + 3, d0 + 20)
        n = math.ceil((T - d0) / e_) + 1
        dn = d0 + (n - 1) * e_
        gap = T - d0
        kw = dict(d0=d0, e=num(e_), T=T, n=n, n1=n - 1, dn=num(dn), gap=gap, nm=nm, steps_=num(F(gap) / e_) if is_dec(F(gap) / e_, 2) else fr(F(gap) / e_))
        if en:
            kw.update(he=he)
            q = fmt(rng, ["{nm} runs {d0} km on the first day of training and adds {e} km each day. On which day does {he} first run at least {T} km?",
                          "A training plan starts at {d0} km on day 1 and increases by {e} km per day. What is the first day with a distance of {T} km or more?"], kw)
            steps = [fmt(rng, ["Needed increase: {T} − {d0} = {gap} km, i.e. {steps_} daily increments.", "{T} − {d0} = {gap} km more, which takes {steps_} increases of {e} km."], kw),
                     fmt(rng, ["Round up to {n1} increases, so day {n1} + 1 = {n} ({dn} km).", "That happens after {n1} increases, on day {n} ({dn} km)."], kw)]
            unit = None
        else:
            q = fmt(rng, ["{nm}第一天跑步{d0}千米，以后每天比前一天多跑{e}千米。第几天开始跑的距离不少于{T}千米？",
                          "一项训练计划第1天练习{d0}千米，以后每天增加{e}千米，从第几天起每天至少练{T}千米？"], kw)
            steps = [fmt(rng, ["还需增加：{T} − {d0} = {gap}（千米），需要 {gap} ÷ {e} = {steps_} 次增加。"], kw), fmt(rng, ["至少增加{n1}次，所以是第 {n1} + 1 = {n} 天（{dn}千米）。"], kw)]
            unit = "天"
        return mk("schedule", "math_grade", lang, q, "num", str(n), steps, unit=unit, variant=v_)
    # meetings in a month
    k = rng.randint(2, 7)
    s0 = rng.randint(1, k)
    D = ch(rng, (28, 30, 31))
    cnt = (D - s0) // k + 1
    last = s0 + (cnt - 1) * k
    kw = dict(k=k, s=s0, D=D, c=cnt, c1=cnt - 1, last=last, span=D - s0, qq=(D - s0) // k, rr=(D - s0) % k, nm=nm)
    if en:
        mon = {28: "February (28 days)", 30: "a 30-day month", 31: "a 31-day month"}[D]
        kw["mon"] = mon
        q = fmt(rng, ["A chess club meets every {k} days, starting on day {s} of {mon}. How many times does it meet in that month?",
                      "{nm} waters the garden every {k} days. The first watering in {mon} is on day {s}. How many times is the garden watered that month?"], kw)
        steps = [fmt(rng, ["Days after the first meeting: {D} − {s} = {span}; {span} ÷ {k} = {qq} remainder {rr}, so {qq} more fit.", "{D} − {s} = {span} days remain; {span} ÷ {k} = {qq} remainder {rr}, room for {qq} more."], kw),
                 fmt(rng, ["Total: {qq} + 1 = {c} (last on day {last}).", "{qq} + 1 = {c} times, the last on day {last}."], kw)]
        unit = None
    else:
        mon = {28: "2月（28天）", 30: "一个30天的月份", 31: "一个31天的月份"}[D]
        kw["mon"] = mon
        q = fmt(rng, ["围棋兴趣小组每{k}天活动一次，{mon}的第一次活动在{s}日，这个月一共活动多少次？", "{nm}每隔{k}天去一次图书馆（即每{k}天一次），{mon}第一次去是{s}日，这个月一共去几次？"], kw)
        steps = [fmt(rng, ["{D} − {s} = {span}，{span} ÷ {k} = {qq}……{rr}，后面还能再活动{qq}次。"], kw) if (D - s0) % k else
                 fmt(rng, ["{D} − {s} = {span}，{span} ÷ {k} = {qq}，后面还有{qq}次。"], kw),
                 fmt(rng, ["一共 {qq} + 1 = {c}（次），最后一次在{last}日。"], kw)]
        unit = "次"
    return mk("schedule", "math_grade", lang, q, "num", str(cnt), steps, unit=unit, variant=v_)


# =============================================================================================================== 16. mental arithmetic (easy)
def g_mental(rng, lang):
    v_ = ch(rng, ("add", "sub", "mul", "mul", "div", "div", "dec", "frac_of", "square", "neg", "pct"))
    en = lang == "en"
    steps = []
    if v_ == "add":
        a, b = rng.randint(10, 9999), rng.randint(10, 999)
        r, e = a + b, "%d + %d" % (a, b)
    elif v_ == "sub":
        a, b = rng.randint(50, 9999), rng.randint(10, 999)
        r, e = a - b, "%d − %d" % (a, b)
    elif v_ == "mul":
        if rng.random() < 0.35:
            a, b = rng.randint(2, 12), rng.randint(2, 12)
        if rng.random() < 0.7:
            a, b = rng.randint(11, 99), rng.randint(11, 99)
        else:
            a, b = rng.randint(11, 99), rng.randint(2, 99)
        r, e = a * b, "%d × %d" % (a, b)
        if b >= 11 and b % 10 and rng.random() < 0.4:
            b1, b2 = b - b % 10, b % 10
            steps = [("%d × %d = %d × %d + %d × %d = %d + %d = %d" % (a, b, a, b1, a, b2, a * b1, a * b2, r)) + ("." if en else "。")]
    elif v_ == "div":
        b = rng.randint(2, 25)
        r = rng.randint(2, 400)
        a = b * r
        e = "%d ÷ %d" % (a, b)
    elif v_ == "dec":
        a, b = F(rng.randint(1, 999), ch(rng, (10, 100))), F(rng.randint(1, 99), ch(rng, (1, 10, 100)))
        op = ch(rng, ("+", "−", "×"))
        r = a + b if op == "+" else a - b if op == "−" else a * b
        e = "%s %s %s" % (num(a), op, num(b))
    elif v_ == "frac_of":
        d = rng.randint(2, 12)
        n = rng.randint(1, d - 1)
        if math.gcd(n, d) != 1:
            return None
        N = d * rng.randint(2, 40)
        r = N * n // d
        e = None
        kw = dict(n=n, d=d, N=N, r=r, nd=N // d)
        if en:
            q = fmt(rng, ["What is {n}/{d} of {N}?", "Find {n}/{d} of {N}.", "Compute {n}/{d} × {N}."], kw)
            steps = [] if rng.random() < 0.6 else [fmt(rng, ["{N} ÷ {d} × {n} = {nd} × {n} = {r}."], kw)]
        else:
            q = fmt(rng, ["{N}的{n}/{d}是多少？", "求{N}的{n}/{d}是多少。", "计算{N}的{n}/{d}等于多少。"], kw)
            steps = [] if rng.random() < 0.6 else [fmt(rng, ["{N} ÷ {d} × {n} = {nd} × {n} = {r}。"], kw)]
        return mk("mental", "math_grade", lang, q, "num", str(r), steps, diff="easy", variant=v_)
    elif v_ == "square":
        a = rng.randint(11, 99)
        if rng.random() < 0.5:
            r = a * a
            e = "%d²" % a
            if en:
                q = fmt(rng, ["What is {a} squared?", "Compute {a}².", "What is {a}²?"], dict(a=a))
            else:
                q = fmt(rng, ["{a}的平方是多少？", "计算{a}的平方。", "{a}² 等于多少？"], dict(a=a))
        else:
            r = a
            if en:
                q = fmt(rng, ["What is the square root of {s}?", "Find √{s}.", "What positive number squared gives {s}?"], dict(s=a * a))
            else:
                q = fmt(rng, ["{s}的算术平方根是多少？", "√{s} 等于多少？", "哪个正数的平方是{s}？"], dict(s=a * a))
        return mk("mental", "math_grade", lang, q, "num", str(r), [], diff="easy", variant=v_)
    elif v_ == "neg":
        a, b = rng.randint(-60, 60), rng.randint(-60, 60)
        if a == 0 or b == 0 or (a > 0 and b > 0):
            return None
        op = ch(rng, ("+", "−", "×"))
        r = a + b if op == "+" else a - b if op == "−" else a * b
        e = "%s %s %s" % (num(a), op, pn(b))
    else:
        p = ch(rng, (10, 20, 25, 50, 5, 15, 30, 40, 75, 1))
        N = rng.randrange(20, 1000, ch(rng, (4, 10, 20)))
        r = F(N * p, 100)
        if not is_dec(r, 2):
            return None
        kw = dict(p=p, N=N)
        q = fmt(rng, ["What is {p}% of {N}?", "{p}% of {N} = ?"], kw) if en else fmt(rng, ["{N}的{p}%是多少？", "计算{N}乘{p}%的结果。", "求{N}的百分之{p}。"], kw)
        return mk("mental", "math_grade", lang, q, "num", num(r), [], diff="easy", variant=v_)
    kw = dict(e=e)
    if en:
        q = fmt(rng, ["What is {e}?", "Compute {e}.", "{e} = ?", "Calculate {e}.", "Evaluate {e}.", "Find the value of {e}."], kw)
    else:
        q = fmt(rng, ["计算下面的算式：{e}", "{e} 等于多少？", "直接写出得数：{e}", "口算下面这道题：{e}", "求算式 {e} 的值。", "算一算，{e} 的结果是多少？"], kw)
    return mk("mental", "math_grade", lang, q, "num", num(r), steps, diff="easy", variant=v_)


# =============================================================================================================== 17. order of operations
PREC = {"+": 1, "-": 1, "*": 2, "/": 2}


def _tree(rng, n, leaf):
    if n == 1:
        return leaf()
    k = rng.randint(1, n - 1)
    return (ch(rng, "+-*/"), _tree(rng, k, leaf), _tree(rng, n - k, leaf))


def _eval(t, steps, render_leaf, sym, intmode):
    """post-order evaluation; returns value or None; appends (lhs_text, value) per operation"""
    if not isinstance(t, tuple):
        return t
    op, l, r = t
    a = _eval(l, steps, render_leaf, sym, intmode)
    if a is None:
        return None
    b = _eval(r, steps, render_leaf, sym, intmode)
    if b is None:
        return None
    if op == "/":
        if b == 0:
            return None
        v = F(a) / F(b)
        if intmode and v.denominator != 1:
            return None
    else:
        v = a + b if op == "+" else a - b if op == "-" else a * b
    if abs(v) > (500 if intmode else 60) or (not intmode and F(v).denominator > 60):
        return None
    steps.append((render_leaf(a, True) + " " + sym[op] + " " + render_leaf(b, True), v))
    return v


def _render(t, render_leaf, sym, top=True):
    if not isinstance(t, tuple):
        return render_leaf(t, not top)
    op, l, r = t
    ls = _render(l, render_leaf, sym, top)
    rs = _render(r, render_leaf, sym, False)
    if isinstance(l, tuple) and PREC[l[0]] < PREC[op]:
        ls = "(" + ls + ")"
    if isinstance(r, tuple) and PREC[r[0]] <= PREC[op]:
        rs = "(" + rs + ")"
    return ls + " " + sym[op] + " " + rs


def g_order_ops(rng, lang):
    en = lang == "en"
    fracmode = rng.random() < 0.4
    nleaf = ch(rng, (3, 3, 4)) if not fracmode else ch(rng, (2, 3, 3))
    if fracmode:
        def leaf():
            if rng.random() < 0.25:
                return F(rng.choice((-1, 1)) * rng.randint(1, 6))
            d = rng.randint(2, 12)
            n = rng.randint(1, d - 1)
            return F(n, d) * (-1 if rng.random() < 0.2 else 1)
        sym = {"+": "+", "-": "-", "*": "\\times", "/": "\\div"}

        def rl(x, inner):
            s = tex(x)
            return "(" + s + ")" if (x < 0 and inner) else s
    else:
        def leaf():
            v = rng.randint(-12, 20)
            return v if v not in (0, 1) else 7
        sym = {"+": "+", "-": "−", "*": "×", "/": "÷"}

        def rl(x, inner):
            s = num(x)
            return "(" + s + ")" if (x < 0 and inner) else s
    for _ in range(30):
        t = _tree(rng, nleaf, leaf)
        if not isinstance(t, tuple):
            continue
        st = []
        v = _eval(t, st, rl, sym, not fracmode)
        if v is not None and len(st) == nleaf - 1:
            break
    else:
        return None
    expr = _render(t, rl, sym)
    if fracmode:
        E = "$" + expr + "$"
        lines = ["$" + a + " = " + (tex(b)) + "$" for a, b in st]
        atype, gold = rat_gold(v)
        fam, diff = "math_comp", "medium" if nleaf <= 2 else "hard"
    else:
        E = expr
        lines = [a + " = " + num(b) for a, b in st]
        atype, gold = "num", num(v)
        fam, diff = "math_grade", "medium"
    kw = dict(E=E)
    if en:
        q = fmt(rng, ["Evaluate {E}.", "Compute {E}.", "What is the value of {E}?", "Calculate: {E}", "Simplify {E}."], kw)
        out = []
        for i, ln in enumerate(lines):
            if i == 0:
                out.append(fmt(rng, ["First, {x}.", "Start with {x}.", "{x}."], dict(x=ln)))
            elif i == len(lines) - 1:
                out.append(fmt(rng, ["Finally, {x}.", "Last, {x}.", "Then {x}."], dict(x=ln)))
            else:
                out.append(fmt(rng, ["Next, {x}.", "Then {x}."], dict(x=ln)))
        out = [o[0].upper() + o[1:] for o in out]
    else:
        q = fmt(rng, ["计算：{E}", "求 {E} 的值。", "计算下面的算式：{E}", "{E} 等于多少？", "求算式 {E} 的结果。"], kw)
        if len(re.findall(r"[一-鿿]", q)) < 4:
            q = "计算下列各式：" + E
        out = []
        for i, ln in enumerate(lines):
            if i == 0:
                out.append("先算 " + ln + "。")
            elif i == len(lines) - 1:
                out.append("最后算 " + ln + "。")
            else:
                out.append("再算 " + ln + "。")
    return mk("order_ops", fam, lang, q, atype, gold, out, diff=diff, kind="value", val=v)


# =============================================================================================================== 18. linear equations
def g_linear(rng, lang):
    en = lang == "en"
    var = ch(rng, ("x", "x", "x", "y", "n", "t", "m"))
    v_ = ch(rng, ("ax+b=c", "ax+b=cx+d", "ax+b=cx+d", "paren", "frac", "word"))
    if v_ == "word":
        x = rng.randint(-20, 40)
        a = rng.randint(2, 9)
        b = rng.randint(-30, 30)
        if b == 0 or x == 0:
            return None
        c = a * x + b
        cb = c - b
        kw = dict(a=a, b=abs(b), c=c, x=x, cb=cb)
        if en:
            nums_ = {2: "Twice", 3: "Three times", 4: "Four times", 5: "Five times", 6: "Six times", 7: "Seven times", 8: "Eight times", 9: "Nine times"}
            kw["A"] = nums_[a]
            q = fmt(rng, ["{A} a number, {inc} {b}, equals {c}. What is the number?", "If {A2} a number is {inc2} {b}, the result is {c}. Find the number.",
                          "{A} a certain number {inc3} {b} gives {c}. Determine the number."],
                    dict(kw, A2=kw["A"].lower(), inc="increased by" if b > 0 else "decreased by", inc2="increased by" if b > 0 else "decreased by",
                         inc3="plus" if b > 0 else "minus"))
            sgn = "−" if b > 0 else "+"
            steps = [fmt(rng, ["{a}x {s} {b} = {c}, so {a}x = {c} {t} {b} = {cb}.", "Undo the {w}: {a}x = {cb}."],
                         dict(kw, s="+" if b > 0 else "−", t=sgn, w="addition" if b > 0 else "subtraction")),
                     fmt(rng, ["x = {cb} ÷ {a} = {x}.", "Divide by {a}: x = {x}."], kw)]
        else:
            q = fmt(rng, ["一个数的{a}倍{inc}{b}等于{c}，这个数是多少？", "某数乘{a}后再{inc2}{b}，结果是{c}，求这个数。"],
                    dict(kw, inc="加上" if b > 0 else "减去", inc2="加上" if b > 0 else "减去"))
            steps = [fmt(rng, ["设这个数为x，则 {a}x {s} {b} = {c}。"], dict(kw, s="+" if b > 0 else "−")),
                     fmt(rng, ["{a}x = {cb}，x = {cb} ÷ {a} = {x}。"], kw)]
        return mk("linear", "math_grade", lang, q, "num", str(x), steps, variant=v_)
    hard = rng.random() < 0.25
    if hard:
        x0 = F(rng.randint(-15, 15), rng.randint(2, 6))
        if x0.denominator == 1:
            return None
    else:
        x0 = F(rng.randint(-15, 15))
    a = rng.choice([i for i in range(-9, 10) if i not in (0,)])
    steps = []
    if v_ == "ax+b=c":
        if a == 1:
            a = 3
        b = rng.randint(-30, 30)
        c = a * x0 + b
        if c.denominator != 1:
            return None
        eq = "%s = %s" % (lin(a, b, var), tex(c))
        rhs = c - b
        if b != 0:
            if en:
                steps.append(fmt(rng, ["{w} {bb} {side}: ${a}{v} = {r}$.", "Move the constant: ${a}{v} = {c} {op} {bb} = {r}$."],
                                 dict(w="Subtract" if b > 0 else "Add", bb=tex(abs(b)), side="from both sides" if b > 0 else "to both sides",
                                      a=lin(a, 0, "").rstrip() or "", v=var, r=tex(rhs), c=tex(c), op="-" if b > 0 else "+")))
            else:
                steps.append("移项：$%s = %s %s %s = %s$。" % (lin(a, 0, var), tex(c), "-" if b > 0 else "+", tex(abs(b)), tex(rhs)))
        aa = a
    elif v_ in ("ax+b=cx+d", "frac"):
        c = rng.choice([i for i in range(-9, 10) if i != a])
        b = rng.randint(-25, 25)
        d = (a - c) * x0 + b
        if d.denominator != 1:
            return None
        eq = "%s = %s" % (lin(a, b, var), lin(c, d, var))
        if v_ == "frac":
            k = rng.randint(2, 6)
            if (a % k) or (b % k):
                # present as (a/k) x + b/k  ... use LHS divided form: x/k style
                pass
        aa, rhs = a - c, d - b
        if en:
            steps.append(fmt(rng, ["Collect the ${v}$ terms on the left and constants on the right: ${l} = {r}$.", "Rearrange: ${l} = {r}$."],
                             dict(v=var, l="%s%s - %s%s" % (texp(a) if a not in (1, -1) else ("" if a == 1 else "-"), var, texp(c) if c not in (1, -1) else ("" if c == 1 else "(-1)"), var) if False else
                                  "(%d - %s)%s" % (a, pn(c), var), r="%s - %s" % (tex(d), texp(b)))))
            steps.append("So $%s = %s$." % (lin(aa, 0, var), tex(rhs)))
        else:
            steps.append("移项：$(%d - %s)%s = %s - %s$。" % (a, pn(c), var, tex(d), texp(b)))
            steps.append("合并同类项：$%s = %s$。" % (lin(aa, 0, var), tex(rhs)))
    else:  # paren: k(x + p) = c x + d
        k = rng.choice([2, 3, 4, 5, 6, -2, -3])
        p = rng.randint(-9, 9)
        c = rng.choice([i for i in range(-6, 7) if i != k])
        d = k * (x0 + p) - c * x0
        if d.denominator != 1 or p == 0:
            return None
        inner = lin(1, p, var)
        eq = "%d(%s) = %s" % (k, inner, lin(c, d, var))
        kp = k * p
        if en:
            steps.append(fmt(rng, ["Expand: ${l} = {r}$.", "Distribute: ${l} = {r}$."], dict(l=lin(k, kp, var), r=lin(c, d, var))))
        else:
            steps.append("去括号：$%s = %s$。" % (lin(k, kp, var), lin(c, d, var)))
        aa, rhs = k - c, d - kp
        if en:
            steps.append("Collect terms: $%s = %s$." % (lin(aa, 0, var), tex(rhs)))
        else:
            steps.append("移项并合并：$%s = %s$。" % (lin(aa, 0, var), tex(rhs)))
    if aa == 0:
        return None
    sol = F(rhs) / aa
    assert sol == x0, (sol, x0)
    if aa != 1:
        steps.append(("Divide by $%s$: $%s = %s$." if en else "两边同时除以 $%s$：$%s = %s$。") % (tex(aa), var, tex(sol)))
    kw = dict(eq="$" + eq + "$", v=var)
    if en:
        q = fmt(rng, ["Solve for ${v}$: {eq}", "Solve the equation {eq}.", "Find ${v}$ if {eq}.", "What value of ${v}$ satisfies {eq}?"], kw)
    else:
        q = fmt(rng, ["解下列方程：{eq}", "求满足方程 {eq} 的 ${v}$ 的值。", "解关于 ${v}$ 的方程 {eq}。", "已知 {eq}，求 ${v}$ 的值。"], kw)
    gold = "%s=%s" % (var, tex(sol))
    return mk("linear", "math_comp", lang, q, "math", gold, steps, diff="hard" if hard else "medium", kind="eq", val=sol, variant=v_)


# =============================================================================================================== 19. 2x2 systems (+ chickens-and-rabbits style word problems)
def g_system(rng, lang):
    en = lang == "en"
    if rng.random() < 0.4:
        return _system_word(rng, lang)
    x0, y0 = rng.randint(-9, 9), rng.randint(-9, 9)
    nz = [i for i in range(-6, 7) if i != 0]
    a1, b1, a2, b2 = ch(rng, nz), ch(rng, nz), ch(rng, nz), ch(rng, nz)
    if a1 * b2 - a2 * b1 == 0:
        return None
    c1, c2 = a1 * x0 + b1 * y0, a2 * x0 + b2 * y0

    def eqs(a, b, c):
        s = lin(a, 0, "x") + (" + " if b > 0 else " - ") + (("" if abs(b) == 1 else str(abs(b))) + "y")
        return s + " = " + str(c)
    E1, E2 = eqs(a1, b1, c1), eqs(a2, b2, c2)
    L = abs(b1) * abs(b2) // math.gcd(abs(b1), abs(b2))
    m1, m2 = L // b1, L // b2  # m1*b1 == m2*b2 == L
    A, C = m1 * a1 - m2 * a2, m1 * c1 - m2 * c2
    assert A * x0 == C
    steps = []
    if en:
        if m1 != 1 or m2 != 1:
            steps.append("Multiply the first equation by $%d$ and the second by $%d$: $%s$, $%s$." % (m1, m2, eqs(m1 * a1, m1 * b1, m1 * c1), eqs(m2 * a2, m2 * b2, m2 * c2)))
        steps.append("Subtract to eliminate $y$: $%s = %d$, so $x = %d$." % (lin(A, 0, "x"), C, x0))
        r = c1 - a1 * x0
        steps.append("Substitute into the first equation: $%s = %d - %s = %d$, so $y = %d$." % (lin(b1, 0, "y"), c1, "%s \\cdot %s" % (texp(a1), texp(x0)), r, y0))
    else:
        if m1 != 1 or m2 != 1:
            steps.append("第一个方程乘 $%d$，第二个方程乘 $%d$：$%s$，$%s$。" % (m1, m2, eqs(m1 * a1, m1 * b1, m1 * c1), eqs(m2 * a2, m2 * b2, m2 * c2)))
        steps.append("两式相减消去 $y$：$%s = %d$，得 $x = %d$。" % (lin(A, 0, "x"), C, x0))
        r = c1 - a1 * x0
        steps.append("代入第一个方程：$%s = %d - %s = %d$，得 $y = %d$。" % (lin(b1, 0, "y"), c1, "%s \\cdot %s" % (texp(a1), texp(x0)), r, y0))
    ask = ch(rng, ("pair", "pair", "pair", "sum", "x"))
    sysx = "$\\begin{cases} %s \\\\ %s \\end{cases}$" % (E1, E2) if rng.random() < 0.5 else "$%s$ %s $%s$" % (E1, "and" if en else "和", E2)
    kw = dict(S=sysx)
    if en:
        q = {"pair": fmt(rng, ["Solve the system {S}.", "Find the solution $(x, y)$ of {S}.", "Solve for $x$ and $y$: {S}."], kw),
             "sum": fmt(rng, ["If {S}, what is $x + y$?", "Given {S}, find $x + y$."], kw),
             "x": fmt(rng, ["If {S}, what is $x$?", "Find $x$ given {S}."], kw)}[ask]
    else:
        q = {"pair": fmt(rng, ["解方程组 {S}。", "求方程组 {S} 的解。"], kw),
             "sum": fmt(rng, ["已知 {S}，求 $x + y$ 的值。", "若 {S}，则 $x + y$ 等于多少？"], kw),
             "x": fmt(rng, ["已知 {S}，求 $x$ 的值。", "方程组 {S} 中 $x$ 的值是多少？"], kw)}[ask]
    if ask == "pair":
        return mk("system", "math_comp", lang, q, "math", "(%d,%d)" % (x0, y0), steps, kind="tuple", val=[x0, y0], variant="pair")
    if ask == "sum":
        steps.append(("$x + y = %d + %s = %d$." if en else "$x + y = %d + %s = %d$。") % (x0, texp(y0), x0 + y0))
        return mk("system", "math_comp", lang, q, "num", str(x0 + y0), steps, variant="sum")
    return mk("system", "math_comp", lang, q, "num", str(x0), steps[:-1], variant="x")


def _system_word(rng, lang):
    en = lang == "en"
    kind = rng.randrange(4)
    N = rng.randint(10, 80)
    a = rng.randint(1, N - 1)
    b = N - a
    if kind == 0:   # legs: chickens/rabbits ; cars/motorcycles
        pa, pb = 4, 2
    elif kind == 1:  # tickets
        pa, pb = rng.randint(8, 25), rng.randint(3, 7)
    elif kind == 2:  # quiz: +p correct, -q wrong
        pa, pb = rng.randint(3, 10), -rng.randint(1, 3)
    else:           # tricycles/bicycles wheels, or big/small boats
        pa, pb = 3, 2
    tot = pa * a + pb * b
    base = pb * N
    extra = tot - base
    dp = pa - pb
    assert extra == dp * a
    kw = dict(N=N, a=a, b=b, pa=pa, pb=pb, qb=-pb, tot=tot, base=base, extra=extra, dp=dp)
    if en:
        if kind == 0:
            q = fmt(rng, ["A farmyard has chickens and rabbits: {N} heads and {tot} legs in total. How many rabbits are there?",
                          "A parking lot holds cars and motorcycles, {N} vehicles with {tot} wheels altogether. How many cars are there?"], kw)
            w = "rabbit" if "rabbit" in q else "car"
            steps = [fmt(rng, ["If all {N} had 2 legs: {N} × 2 = {base}.", "Suppose all {N} had only 2: {N} × 2 = {base}."], kw).replace("legs", "wheels" if w == "car" else "legs"),
                     fmt(rng, ["Extra: {tot} − {base} = {extra}; each {w} adds 2, so {extra} ÷ 2 = {a}.", "{tot} − {base} = {extra} extra, {extra} ÷ {dp} = {a}."], dict(kw, w=w))]
        elif kind == 1:
            q = fmt(rng, ["A theater sold {N} tickets for ${tot}. Adult tickets cost ${pa} and child tickets cost ${pb}. How many adult tickets were sold?",
                          "{N} people visited a museum and paid ${tot} in total. Adults pay ${pa} and children pay ${pb}. How many adults visited?"], kw)
            steps = [fmt(rng, ["If all were children: {N} × {pb} = {base}.", "All-child total: {N} × {pb} = {base}."], kw),
                     fmt(rng, ["Extra: {tot} − {base} = {extra}; each adult adds {pa} − {pb} = {dp}.", "Difference {tot} − {base} = {extra}, and each adult adds {dp}."], kw),
                     fmt(rng, ["Adults: {extra} ÷ {dp} = {a}.", "{extra} ÷ {dp} = {a} adults."], kw)]
        elif kind == 2:
            q = fmt(rng, ["A quiz has {N} questions. Each correct answer earns {pa} points and each wrong answer loses {qb}. {nm} answered every question and scored {tot}. How many were correct?",
                          "In a {N}-question contest, a right answer scores {pa} and a wrong answer costs {qb} points. With all questions answered, the score was {tot}. How many answers were right?"],
                    dict(kw, nm=en_person(rng)[0]))
            steps = [fmt(rng, ["If all were wrong: {N} × (−{qb}) = {base}.", "All wrong would give {N} × (−{qb}) = {base}."], kw),
                     fmt(rng, ["Each correct answer changes the score by {pa} + {qb} = {dp}; {tot} − ({base}) = {extra}.", "Gap: {tot} − ({base}) = {extra}; each right answer adds {dp}."], kw),
                     fmt(rng, ["Correct: {extra} ÷ {dp} = {a}.", "{extra} ÷ {dp} = {a}."], kw)]
        else:
            q = fmt(rng, ["A bike shop has tricycles and bicycles: {N} in all, with {tot} wheels. How many tricycles are there?",
                          "There are {N} tricycles and bicycles in a playground, with {tot} wheels in total. How many are tricycles?"], kw)
            steps = [fmt(rng, ["If all were bicycles: {N} × 2 = {base} wheels.", "All bicycles: {N} × 2 = {base}."], kw),
                     fmt(rng, ["Extra wheels: {tot} − {base} = {extra}, one per tricycle, so {extra} ÷ 1 = {a}.", "{tot} − {base} = {extra} extra wheels → {a} tricycles."], kw)]
    else:
        if kind == 0:
            q = fmt(rng, ["笼子里有若干只鸡和兔，从上面数有{N}个头，从下面数有{tot}只脚。兔有多少只？", "停车场里有汽车和摩托车共{N}辆，一共有{tot}个轮子。汽车有多少辆？"], kw)
            w, u = ("兔", "只") if "兔" in q else ("汽车", "辆")
            leg = "脚" if w == "兔" else "轮子"
            steps = [fmt(rng, ["假设全是{s}：{N} × 2 = {base}（{leg}）。"], dict(kw, s="鸡" if w == "兔" else "摩托车", leg="只脚" if w == "兔" else "个轮子")),
                     fmt(rng, ["多出 {tot} − {base} = {extra}，每只{w}比假设多2，{w}有 {extra} ÷ 2 = {a}（{u}）。"], dict(kw, w=w, u=u)).replace("每只汽车", "每辆汽车")]
        elif kind == 1:
            q = fmt(rng, ["剧院卖出{N}张票，收入{tot}元。成人票每张{pa}元，儿童票每张{pb}元。成人票卖出了多少张？",
                          "某景点一天接待游客{N}人，门票收入{tot}元，成人票{pa}元，儿童票{pb}元。当天有多少名成人游客？"], kw)
            steps = [fmt(rng, ["假设全是儿童票：{N} × {pb} = {base}（元）。"], kw), fmt(rng, ["相差 {tot} − {base} = {extra}（元），每张成人票多 {pa} − {pb} = {dp}（元）。"], kw),
                     fmt(rng, ["成人票：{extra} ÷ {dp} = {a}（张）。"], kw)]
        elif kind == 2:
            q = fmt(rng, ["知识竞赛共{N}道题，答对一题得{pa}分，答错一题扣{qb}分。{nm}全部作答，得了{tot}分，答对了几道题？",
                          "一次测验有{N}道题，规定答对一题得{pa}分，答错或不答扣{qb}分，{nm}得了{tot}分。{nm}答对了多少道？"], dict(kw, nm=zh_name(rng)))
            steps = [fmt(rng, ["假设全部答错：{N} × (−{qb}) = {base}（分）。"], kw), fmt(rng, ["每答对一题多得 {pa} + {qb} = {dp}（分），共多 {tot} − ({base}) = {extra}（分）。"], kw),
                     fmt(rng, ["答对：{extra} ÷ {dp} = {a}（道）。"], kw)]
        else:
            q = fmt(rng, ["车棚里有三轮车和自行车共{N}辆，一共有{tot}个轮子。三轮车有多少辆？"], kw)
            steps = [fmt(rng, ["假设全是自行车：{N} × 2 = {base}（个）。"], kw), fmt(rng, ["多出 {tot} − {base} = {extra}（个），每辆三轮车多1个，三轮车有{a}辆。"], kw)]
    return mk("system", "math_grade", lang, q, "num", str(a), steps, variant="word%d" % kind)


# =============================================================================================================== 20. quadratics
def g_quadratic(rng, lang):
    en = lang == "en"
    var = "x"
    rat = rng.random() < 0.2
    if rat:
        p = rng.randint(2, 4)
        qn = rng.choice([i for i in range(-9, 10) if i != 0 and math.gcd(i, p) == 1])
        r1 = F(qn, p)
        r2 = F(rng.randint(-9, 9))
        lead = p
        cs = [p, -(qn + p * r2), qn * r2]  # (p x - qn)(x - r2)
    else:
        r1, r2 = F(rng.randint(-16, 16)), F(rng.randint(-16, 16))
        if r1 == r2:
            return None
        lead = ch(rng, (1, 1, 1, 1, 1, 2, 3, 4, 5, -1, -2))
        cs = [lead, -lead * (r1 + r2), lead * r1 * r2]
    cs = [int(c) for c in cs]
    P = poly_tex(cs)
    lo, hi = min(r1, r2), max(r1, r2)

    def fac(r):
        if r == 0:
            return "x"
        if r.denominator != 1:
            return "(%dx %s %d)" % (r.denominator, "-" if r > 0 else "+", abs(r.numerator))
        return "(x %s %d)" % ("-" if r > 0 else "+", abs(r))
    if rat:
        fact = fac(r1) + fac(r2)
    else:
        fact = (fac(r1) + fac(r2)) if r1 != 0 else ("x" + fac(r2))
        if r2 == 0:
            fact = "x" + fac(r1)
    steps = []
    if not rat and lead != 1:
        steps.append(("Divide by $%d$: $%s = 0$." if en else "两边同除以 $%d$：$%s = 0$。") % (lead, poly_tex([1, -(r1 + r2), r1 * r2])))
    steps.append(("Factor: $%s = 0$." if en else "因式分解：$%s = 0$。") % fact)
    steps.append(("So $x = %s$ or $x = %s$." if en else "所以 $x_1 = %s$，$x_2 = %s$。") % (tex(r1), tex(r2)))
    ask = ch(rng, ("solve", "solve", "larger", "smaller", "sum", "product", "sumsq"))
    E = "$%s = 0$" % P
    kw = dict(E=E, P="$" + P + "$")
    if ask == "solve":
        q = fmt(rng, ["Solve {E}.", "Find all real solutions of {E}.", "Solve the quadratic equation {E}."] if en else ["解下列方程：{E}", "求方程 {E} 的所有实数根。", "解一元二次方程 {E}。"], kw)
        gold = "%s, %s" % (tex(lo), tex(hi))
        return mk("quadratic", "math_comp", lang, q, "math", gold, steps, diff="hard" if rat else "medium", kind="set", val=[lo, hi], variant=ask)
    if ask in ("larger", "smaller"):
        ans = hi if ask == "larger" else lo
        q = fmt(rng, ["What is the {w} root of {E}?", "Find the {w} solution of {E}."] if en else ["求方程 {E} 较{w}的根。", "方程 {E} 的两个根中较{w}的那个是多少？"],
                dict(kw, w=(ask if en else ("大" if ask == "larger" else "小"))))
        steps.append(("The %s one is $%s$." if en else "较%s的根是 $%s$。") % (ask if en else ("大" if ask == "larger" else "小"), tex(ans)))
    else:
        if ask == "sum":
            ans = r1 + r2
            if rng.random() < 0.5:
                steps = [("By Vieta's formulas the sum of the roots is $-\\frac{b}{a} = %s$." if en else "由韦达定理，两根之和为 $-\\frac{b}{a} = %s$。") % tex(ans)]
            else:
                steps.append(("Sum: $%s + %s = %s$." if en else "两根之和：$%s + %s = %s$。") % (tex(r1), texp(r2), tex(ans)))
            w_en, w_zh = "sum", "和"
        elif ask == "product":
            ans = r1 * r2
            if rng.random() < 0.5:
                steps = [("By Vieta's formulas the product of the roots is $\\frac{c}{a} = %s$." if en else "由韦达定理，两根之积为 $\\frac{c}{a} = %s$。") % tex(ans)]
            else:
                steps.append(("Product: $%s \\cdot %s = %s$." if en else "两根之积：$%s \\times %s = %s$。") % (texpow(r1), texpow(r2), tex(ans)))
            w_en, w_zh = "product", "积"
        else:
            ans = r1 * r1 + r2 * r2
            steps.append(("Sum of squares: $%s^2 + %s^2 = %s$." if en else "平方和：$%s^2 + %s^2 = %s$。") % (texp(r1), texp(r2), tex(ans)))
            w_en, w_zh = "sum of the squares", "平方和"
        q = fmt(rng, ["What is the {w} of the roots of {E}?", "Find the {w} of the solutions of {E}."] if en else ["方程 {E} 的两根之{w}是多少？", "求方程 {E} 两个根的{w}。"],
                dict(kw, w=w_en if en else w_zh))
        if not en and ask == "sumsq":
            q = q.replace("两根之平方和", "两根的平方和")
    at, g = rat_gold(ans)
    return mk("quadratic", "math_comp", lang, q, at, g, steps, diff="hard" if rat else "medium", kind="value", val=ans, variant=ask)


# =============================================================================================================== 21. inequalities
def g_inequality(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("extreme", "extreme", "count", "interval"))
    if v_ in ("extreme", "count"):
        a = rng.choice([i for i in range(-9, 10) if i not in (0, 1)])
        b = rng.randint(-30, 30)
        c = rng.randint(-40, 40)
        op = ch(rng, (">", "<", "\\ge", "\\le"))
        k = F(c - b, a)
        flip = a < 0
        rev = {">": "<", "<": ">", "\\ge": "\\le", "\\le": "\\ge"}
        op2 = rev[op] if flip else op
        strict = op2 in (">", "<")
        if op2 in (">", "\\ge"):
            ans = (math.floor(k) + 1 if strict else math.ceil(k))
            which = "smallest"
        else:
            ans = (math.ceil(k) - 1 if strict else math.floor(k))
            which = "largest"
        if v_ == "count":
            if which != "largest" or ans < 1 or ans > 60:
                return None
            ans_c = ans
        E = "$%s %s %d$" % (lin(a, b), op, c)
        steps = []
        if b != 0:
            steps.append(("Move the constant: $%s %s %d$." if en else "移项：$%s %s %d$。") % (lin(a, 0), op, c - b))
        if flip:
            steps.append(("Divide by $%d$ and reverse the inequality: $x %s %s$." if en else "两边同时除以 $%d$，不等号方向改变：$x %s %s$。") % (a, op2, tex(k)))
        else:
            steps.append(("Divide by $%d$: $x %s %s$." if en else "两边同时除以 $%d$：$x %s %s$。") % (a, op2, tex(k)))
        if v_ == "extreme":
            steps.append(("The %s integer with $x %s %s$ is $%d$." if en else "满足 $x %s %s$ 的%s整数是 $%d$。") %
                         ((which, op2, tex(k), ans) if en else (op2, tex(k), "最小" if which == "smallest" else "最大", ans)))
            q = fmt(rng, ["What is the {w} integer $x$ that satisfies {E}?", "Find the {w} integer solution of {E}."] if en else
                    ["满足不等式 {E} 的{w}整数 $x$ 是多少？", "求不等式 {E} 的{w}整数解。"], dict(E=E, w=which if en else ("最小" if which == "smallest" else "最大")))
            return mk("inequality", "math_comp", lang, q, "num", str(ans), steps, variant=v_)
        steps.append(("Positive integers from $1$ to $%d$: $%d$ of them." if en else "正整数解为 $1$ 到 $%d$，共 $%d$ 个。") % (ans_c, ans_c))
        q = fmt(rng, ["How many positive integers satisfy {E}?", "Find the number of positive integer solutions of {E}."] if en else
                ["满足不等式 {E} 的正整数有多少个？", "不等式 {E} 有几个正整数解？"], dict(E=E))
        return mk("inequality", "math_comp", lang, q, "num", str(ans_c), steps, variant=v_)
    # compound: m (<|<=) a x + b (<|<=) n with a > 0
    a = rng.randint(2, 7)
    b = rng.randint(-15, 15)
    lo_x, hi_x = sorted(rng.sample(range(-12, 13), 2))
    if hi_x - lo_x < 2:
        return None
    s1, s2 = ch(rng, ("<", "\\le")), ch(rng, ("<", "\\le"))
    if s1 == "<" and s2 == "<":
        s2 = "\\le"
    m, n = a * lo_x + b, a * hi_x + b
    E = "$%d %s %s %s %d$" % (m, s1, lin(a, b), s2, n)
    ask = ch(rng, ("interval", "count"))
    steps = []
    if b != 0:
        steps.append(("Subtract $%d$: $%d %s %s %s %d$." if en else "各部分减去 $%d$：$%d %s %s %s %d$。") % (b, m - b, s1, lin(a, 0), s2, n - b))
    steps.append(("Divide by $%d$: $%d %s x %s %d$." if en else "各部分除以 $%d$：$%d %s x %s %d$。") % (a, lo_x, s1, s2, hi_x))
    if ask == "interval":
        gold = "%s%d,%d%s" % ("(" if s1 == "<" else "[", lo_x, hi_x, ")" if s2 == "<" else "]")
        q = fmt(rng, ["Solve {E} and write the solution set in interval notation.", "Find all $x$ with {E}, as an interval."] if en else
                ["解不等式组 {E}，并用区间表示解集。", "求满足 {E} 的 $x$ 的取值范围（用区间表示）。"], dict(E=E))
        return mk("inequality", "math_comp", lang, q, "math", gold, steps, kind="interval", val=[lo_x, hi_x], variant="interval",
                  closed=[s1 != "<", s2 != "<"])
    first = lo_x + (1 if s1 == "<" else 0)
    last = hi_x - (1 if s2 == "<" else 0)
    cnt = last - first + 1
    steps.append(("Integers from $%d$ to $%d$: $%d - (%d) + 1 = %d$." if en else "整数从 $%d$ 到 $%d$，共 $%d - (%d) + 1 = %d$ 个。") % (first, last, last, first, cnt))
    q = fmt(rng, ["How many integers $x$ satisfy {E}?", "Count the integer solutions of {E}."] if en else ["满足 {E} 的整数 $x$ 有多少个？", "求不等式 {E} 的整数解的个数。"], dict(E=E))
    return mk("inequality", "math_comp", lang, q, "num", str(cnt), steps, variant="count2")


# =============================================================================================================== 22. gcd / lcm
def g_gcd_lcm(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("pure", "pure", "easy", "three", "word_gcd", "word_lcm"))
    g = ch(rng, (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24))
    while True:
        p, q_ = rng.randint(2, 15), rng.randint(2, 15)
        if p != q_ and math.gcd(p, q_) == 1:
            break
    a, b = g * p, g * q_
    G, L = g, a * b // g
    if v_ == "easy":
        a, b = rng.randint(2, 90), rng.randint(2, 90)
        if a == b:
            return None
        want = ch(rng, ("gcd", "lcm"))
        ans = math.gcd(a, b) if want == "gcd" else a * b // math.gcd(a, b)
        kw = dict(a=a, b=b)
        if en:
            q = fmt(rng, ["What is the greatest common divisor of {a} and {b}?", "Find gcd({a}, {b}).", "What is the GCF of {a} and {b}?"] if want == "gcd" else
                    ["What is the least common multiple of {a} and {b}?", "Find lcm({a}, {b}).", "What is the LCM of {a} and {b}?"], kw)
        else:
            q = fmt(rng, ["{a}和{b}的最大公因数是多少？", "求{a}与{b}的最大公约数。"] if want == "gcd" else ["{a}和{b}的最小公倍数是多少？", "求{a}与{b}的最小公倍数。"], kw)
        return mk("gcd_lcm", "math_grade", lang, q, "num", str(ans), [], diff="easy", variant=v_)
    fa, fb = factor(a), factor(b)
    kw = dict(a=a, b=b, G=G, L=L, fa=tex_factor(fa), fb=tex_factor(fb), pa=plain_factor(fa), pb=plain_factor(fb))
    if v_ == "pure":
        want = ch(rng, ("gcd", "lcm", "both"))
        if en:
            q = {"gcd": fmt(rng, ["Find the greatest common divisor of {a} and {b}.", "What is $\\gcd({a}, {b})$?"], kw),
                 "lcm": fmt(rng, ["Find the least common multiple of {a} and {b}.", "What is $\\operatorname{{lcm}}({a}, {b})$?"], kw),
                 "both": fmt(rng, ["What is the product of the GCD and the LCM of {a} and {b}?"], kw)}[want]
        else:
            q = {"gcd": fmt(rng, ["求{a}和{b}的最大公因数。", "{a}与{b}的最大公约数是多少？"], kw), "lcm": fmt(rng, ["求{a}和{b}的最小公倍数。", "{a}与{b}的最小公倍数是多少？"], kw),
                 "both": fmt(rng, ["{a}和{b}的最大公因数与最小公倍数的乘积是多少？"], kw)}[want]
        if rng.random() < 0.5:
            steps = [("Factor: $%s = %s$, $%s = %s$." if en else "分解质因数：$%s = %s$，$%s = %s$。") % (a, kw["fa"], b, kw["fb"])]
            if want in ("gcd", "both"):
                steps.append(("Common part: $\\gcd = %d$." if en else "公有的质因数相乘：最大公因数是 $%d$。") % G)
            if want in ("lcm", "both"):
                steps.append(("$\\operatorname{lcm} = %d \\times %d \\div %d = %d$." if en else "最小公倍数：$%d \\times %d \\div %d = %d$。") % (a, b, G, L))
        else:
            x, y = max(a, b), min(a, b)
            steps = []
            while y:
                qq, rr = divmod(x, y)
                steps.append(("$%d = %d \\times %d + %d$" % (x, qq, y, rr)) + ("." if en else "。"))
                x, y = y, rr
            steps.append(("So $\\gcd = %d$." if en else "所以最大公因数是 $%d$。") % G)
            if len(steps) > 6:
                return None
            if want in ("lcm", "both"):
                steps.append(("$\\operatorname{lcm} = %d \\times %d \\div %d = %d$." if en else "最小公倍数：$%d \\times %d \\div %d = %d$。") % (a, b, G, L))
        if want == "both":
            steps.append(("$%d \\times %d = %d$, which equals $%d \\times %d$." if en else "$%d \\times %d = %d$（等于 $%d \\times %d$）。") % (G, L, G * L, a, b))
        ans = G if want == "gcd" else L if want == "lcm" else G * L
        return mk("gcd_lcm", "math_comp", lang, q, "num", str(ans), steps, variant=v_ + "_" + want)
    if v_ == "three":
        c = g * rng.randint(2, 12)
        if c in (a, b):
            return None
        G3 = math.gcd(math.gcd(a, b), c)
        L3 = L * c // math.gcd(L, c)
        want = ch(rng, ("gcd", "lcm"))
        if want == "lcm" and L3 > 5000:
            return None
        kw.update(c=c, fc=tex_factor(factor(c)))
        q = (fmt(rng, ["Find the greatest common divisor of {a}, {b} and {c}.", "What is the GCD of {a}, {b}, and {c}?"] if want == "gcd" else
                 ["Find the least common multiple of {a}, {b} and {c}.", "What is the LCM of {a}, {b}, and {c}?"], kw) if en else
             fmt(rng, ["求{a}、{b}、{c}的最大公因数。"] if want == "gcd" else ["求{a}、{b}、{c}的最小公倍数。"], kw))
        steps = [("$%d = %s$, $%d = %s$, $%d = %s$." if en else "$%d = %s$，$%d = %s$，$%d = %s$。") % (a, kw["fa"], b, kw["fb"], c, kw["fc"])]
        if want == "gcd":
            steps.append(("Lowest power of each common prime: $%d$." if en else "取公有质因数的最低次幂相乘：$%d$。") % G3)
        else:
            f3 = {}
            for n_ in (a, b, c):
                for p_, e_ in factor(n_):
                    f3[p_] = max(f3.get(p_, 0), e_)
            steps.append(("Highest power of each prime: $%s = %d$." if en else "取每个质因数的最高次幂相乘：$%s = %d$。") % (tex_factor(sorted(f3.items())), L3))
        return mk("gcd_lcm", "math_comp", lang, q, "num", str(G3 if want == "gcd" else L3), steps, diff="hard", variant=v_)
    if v_ == "word_gcd":
        if a > 300 or b > 300:
            return None
        kind = rng.randrange(3)
        if en:
            q = [fmt(rng, ["Two ribbons are {a} cm and {b} cm long. They are cut into pieces of equal length with nothing left over. What is the longest possible piece length, in cm?"], kw),
                 fmt(rng, ["A florist has {a} roses and {b} tulips and wants identical bouquets using all the flowers. What is the greatest number of bouquets she can make?"], kw),
                 fmt(rng, ["A teacher splits {a} pencils and {b} erasers into identical kits with nothing left over. At most how many kits can be made?"], kw)][kind]
        else:
            q = [fmt(rng, ["有两根彩带，分别长{a}厘米和{b}厘米，要剪成同样长的小段且没有剩余，每段最长是多少厘米？"], kw),
                 fmt(rng, ["把{a}个苹果和{b}个梨平均分给一些小朋友，都正好分完，最多能分给多少个小朋友？"], kw),
                 fmt(rng, ["花店有{a}枝玫瑰和{b}枝百合，要扎成同样的花束且没有剩余，最多能扎多少束？"], kw)][kind]
        steps = [("We need the greatest common divisor of %d and %d." if en else "所求是%d和%d的最大公因数。") % (a, b),
                 ("$%d = %s$, $%d = %s$, so $\\gcd = %d$." if en else "$%d = %s$，$%d = %s$，最大公因数是 $%d$。") % (a, kw["fa"], b, kw["fb"], G)]
        return mk("gcd_lcm", "math_grade", lang, q, "num", str(G), steps, unit=("cm" if en else "厘米") if kind == 0 else None, variant=v_)
    if L > 600:
        return None
    kind = rng.randrange(3)
    if en:
        q = [fmt(rng, ["Hot dogs come in packs of {a} and buns in packs of {b}. What is the smallest number of hot dogs you can buy to have exactly as many buns as hot dogs?"], kw),
             fmt(rng, ["A box of candies can be shared equally among {a} children or among {b} children with none left over. What is the smallest possible number of candies?"], kw),
             fmt(rng, ["Two gears have {a} and {b} teeth. After how many teeth have passed will the same pair of teeth meet again?"], kw)][kind]
    else:
        q = [fmt(rng, ["一盒糖果，平均分给{a}个小朋友或{b}个小朋友都正好分完，这盒糖果至少有多少颗？"], kw),
             fmt(rng, ["用长{a}厘米、宽{b}厘米的长方形纸片拼成一个正方形（不重叠），正方形的边长最小是多少厘米？"], kw),
             fmt(rng, ["两个齿轮分别有{a}个齿和{b}个齿，从某一对齿相遇开始，至少要转过多少个齿，这对齿才会再次相遇？"], kw)][kind]
    steps = [("We need the least common multiple of %d and %d." if en else "所求是%d和%d的最小公倍数。") % (a, b),
             ("$\\operatorname{lcm} = %d \\times %d \\div %d = %d$." if en else "$%d \\times %d \\div %d = %d$。") % (a, b, G, L)]
    return mk("gcd_lcm", "math_grade", lang, q, "num", str(L), steps, unit=("厘米" if (not en and kind == 1) else None), variant=v_)


# =============================================================================================================== 23. primes / divisors
SMALL_PRIMES = [p for p in range(2, 400) if is_prime(p)]


def g_divisors(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("count", "count", "sum", "largest_pf", "primes_between", "which_prime"))
    if v_ in ("count", "sum", "largest_pf"):
        n = rng.randint(30, 60000 if v_ != "sum" else 6000)
        fs = factor(n)
        if len(fs) < 2 or max(fs)[0] > 200 or (v_ != "largest_pf" and len(fs) == 2 and all(e == 1 for _, e in fs) and rng.random() < 0.7):
            return None
        ps, es = [p for p, _ in fs], [e for _, e in fs]
        Ftex = tex_factor(fs)
        if v_ == "count":
            d = 1
            for e in es:
                d *= e + 1
            prod = " \\times ".join("(%d+1)" % e for e in es)
            q = fmt(rng, ["How many positive divisors does {n} have?", "Find the number of positive factors of {n}."] if en else ["{n}有多少个正因数？", "求{n}的正约数的个数。"], dict(n=n))
            steps = [("$%d = %s$." if en else "$%d = %s$。") % (n, Ftex), ("Number of divisors: $%s = %d$." if en else "正因数个数：$%s = %d$。") % (prod, d)]
            return mk("divisors", "math_comp", lang, q, "num", str(d), steps, variant=v_)
        if v_ == "sum":
            s, parts = 1, []
            for p, e in fs:
                t = sum(p ** i for i in range(e + 1))
                s *= t
                parts.append("(" + " + ".join(str(p ** i) for i in range(e + 1)) + ")")
            q = fmt(rng, ["What is the sum of all positive divisors of {n}?", "Find the sum of the positive factors of {n}."] if en else ["{n}的所有正因数之和是多少？", "求{n}的全部约数的和。"], dict(n=n))
            steps = [("$%d = %s$." if en else "$%d = %s$。") % (n, Ftex), ("Sum of divisors: $%s = %d$." if en else "约数和：$%s = %d$。") % (" \\times ".join(parts), s)]
            return mk("divisors", "math_comp", lang, q, "num", str(s), steps, diff="hard", variant=v_)
        lp = max(ps)
        q = fmt(rng, ["What is the largest prime factor of {n}?", "Find the greatest prime that divides {n}."] if en else ["{n}的最大质因数是多少？", "求{n}的最大的质因数。"], dict(n=n))
        steps = [("$%d = %s$." if en else "$%d = %s$。") % (n, Ftex)]
        return mk("divisors", "math_comp", lang, q, "num", str(lp), steps, variant=v_)
    if v_ == "primes_between":
        a = rng.randint(1, 180)
        b = a + rng.randint(8, 30)
        ps = [p for p in range(a + 1, b) if is_prime(p)]
        if not ps:
            return None
        lst = ", ".join(map(str, ps)) if en else "、".join(map(str, ps))
        q = fmt(rng, ["How many prime numbers are there between {a} and {b}?", "Count the primes strictly between {a} and {b}."] if en else
                 ["{a}和{b}之间（不含{a}和{b}）有多少个质数？", "大于{a}且小于{b}的质数有几个？"], dict(a=a, b=b))
        steps = [("Primes between %d and %d: %s." if en else "%d到%d之间的质数有：%s。") % (a, b, lst), ("That is %d primes." if en else "共%d个。") % len(ps)]
        return mk("divisors", "math_comp", lang, q, "num", str(len(ps)), steps, variant=v_)
    # which is prime (MC)
    pr = ch(rng, [p for p in SMALL_PRIMES if p > 50])
    comps = [n for n in range(51, 400, 2) if not is_prime(n) and n % 3 and n % 5]
    wr = rng.sample(comps, 4)
    opts = [str(pr)] + [str(w) for w in wr]
    chs, gi = make_mc(rng, str(pr), [str(w) for w in wr])
    if not chs:
        return None
    lines = []
    for c in chs:
        n = int(c)
        if n == pr:
            continue
        f = factor(n)
        p0 = f[0][0]
        lines.append("%d = %d × %d" % (n, p0, n // p0))
    steps = [("; ".join(lines) + ".") if en else ("；".join(lines) + "。"),
             ("%d has no prime factor up to √%d, so it is prime." if en else "%d没有不超过√%d的质因数，是质数。") % (pr, pr)]
    q = fmt(rng, ["Which of the following numbers is prime?", "Which number below is a prime?"] if en else ["下列各数中，哪一个是质数？", "下面哪个数是质数？"], {})
    return mk("divisors", "math_comp", lang, q, "mc", gi, steps, choices=chs, variant=v_)


# =============================================================================================================== 24. modular arithmetic
WEEK_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEK_ZH = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


def g_modular(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("lastdigit", "lastdigit", "powmod", "weekday", "prodmod", "easy", "crt"))
    if v_ == "easy":
        m = rng.randint(3, 25)
        N = rng.randint(m + 1, 9999)
        r = N % m
        q = fmt(rng, ["What is the remainder when {N} is divided by {m}?", "Find {N} mod {m}.", "What remainder does {N} leave on division by {m}?"] if en else
                ["{N}除以{m}的余数是多少？", "求{N}除以{m}所得的余数。"], dict(N=N, m=m))
        return mk("modular", "math_grade", lang, q, "num", str(r), [], diff="easy", variant=v_)
    if v_ in ("lastdigit", "powmod"):
        a = rng.randint(2, 29)
        n = rng.randint(15, 2100)
        m = 10 if v_ == "lastdigit" else rng.randint(3, 13)
        if v_ == "powmod" and math.gcd(a, m) != 1:
            return None
        seq, x = [], a % m
        while x not in seq:
            seq.append(x)
            x = x * a % m
        if seq[0] != x or len(seq) > 12:
            return None
        L = len(seq)
        r = n % L
        idx = r if r else L
        ans = pow(a, n, m)
        assert ans == seq[idx - 1]
        cyc = ", ".join(map(str, seq))
        if v_ == "lastdigit":
            q = fmt(rng, ["What is the units digit of ${a}^{{{n}}}$?", "Find the last digit of ${a}^{{{n}}}$."] if en else ["${a}^{{{n}}}$ 的个位数字是几？", "求 ${a}^{{{n}}}$ 的末位数字。"], dict(a=a, n=n))
            steps = [("Last digits of powers of $%d$ cycle: %s (period %d)." if en else "$%d$ 的乘方的个位数字依次循环：%s（周期为 %d）。") % (a, cyc, L),
                     ("$%d = %d \\times %d + %d$, so ${%d}^{%d}$ ends like ${%d}^{%d}$: %d." if en else "$%d = %d \\times %d + %d$，所以个位与 ${%d}^{%d}$ 相同，是 %d。") %
                     (n, L, n // L, r, a, n, a, idx, ans) if en else
                     ("$%d = %d \\times %d + %d$，所以个位与 ${%d}^{%d}$ 相同，是 %d。") % (n, L, n // L, r, a, idx, ans)]
        else:
            q = fmt(rng, ["What is the remainder when ${a}^{{{n}}}$ is divided by {m}?", "Find ${a}^{{{n}}} \\bmod {m}$."] if en else ["${a}^{{{n}}}$ 除以 {m} 的余数是多少？", "求 ${a}^{{{n}}}$ 被 {m} 除的余数。"], dict(a=a, n=n, m=m))
            steps = [("Powers of $%d$ mod $%d$ cycle: %s (period %d)." if en else "$%d$ 的各次幂除以 $%d$ 的余数依次为 %s，周期为 %d。") % (a, m, cyc, L),
                     ("$%d \\bmod %d = %d$, so the remainder is the %s term of the cycle: %d." if en else "$%d$ 除以 $%d$ 余 $%d$，对应循环中的第 %d 个，余数是 %d。") %
                     ((n, L, r, ORD_EN.get(idx, "first") if idx > 1 else "first", ans) if en else (n, L, r, idx, ans))]
        return mk("modular", "math_comp", lang, q, "num", str(ans), steps, variant=v_)
    if v_ == "weekday":
        d0 = rng.randrange(7)
        N = rng.randint(10, 1000)
        r = N % 7
        d1 = (d0 + r) % 7
        if en:
            q = fmt(rng, ["Today is {d}. What day of the week will it be {N} days from now?", "If today is a {d}, which weekday is it in {N} days?"], dict(d=WEEK_EN[d0], N=N))
            steps = ["$%d = 7 \\times %d + %d$." % (N, N // 7, r), "%d days after %s is %s." % (r, WEEK_EN[d0], WEEK_EN[d1]) if r else "A whole number of weeks, so it is %s again." % WEEK_EN[d0]]
            g, al = WEEK_EN[d1], [WEEK_EN[d1][:3]]
        else:
            q = fmt(rng, ["今天是{d}，再过{N}天是星期几？", "如果今天是{d}，那么{N}天后是星期几？"], dict(d=WEEK_ZH[d0], N=N))
            steps = ["$%d \\div 7 = %d$ 余 $%d$。" % (N, N // 7, r), ("%s再过%d天是%s。" % (WEEK_ZH[d0], r, WEEK_ZH[d1])) if r else "正好是整周，仍是%s。" % WEEK_ZH[d0]]
            g = WEEK_ZH[d1]
            al = [g.replace("星期", "周"), g.replace("星期", "礼拜")] + (["星期天", "周天"] if d1 == 6 else [])
        return mk("modular", "math_grade", lang, q, "text", g, steps, aliases=al, variant=v_)
    if v_ == "prodmod":
        a, b = rng.randint(100, 9999), rng.randint(100, 9999)
        m = ch(rng, (3, 4, 5, 7, 8, 9, 11))
        ra, rb = a % m, b % m
        ans = a * b % m
        q = fmt(rng, ["What is the remainder when {a} × {b} is divided by {m}?", "Find the remainder of ${a} \\times {b}$ upon division by {m}."] if en else
                ["${a} \\times {b}$ 除以 {m} 的余数是多少？", "求 {a} × {b} 的积除以 {m} 的余数。"], dict(a=a, b=b, m=m))
        steps = [("$%d \\equiv %d$ and $%d \\equiv %d \\pmod{%d}$." if en else "$%d$ 除以 $%d$ 余 $%d$，$%d$ 除以 $%d$ 余 $%d$。") % ((a, ra, b, rb, m) if en else (a, m, ra, b, m, rb)),
                 ("$%d \\times %d = %d \\equiv %d \\pmod{%d}$." if en else "$%d \\times %d = %d$，除以 $%d$ 余 $%d$。") % ((ra, rb, ra * rb, ans, m) if en else (ra, rb, ra * rb, m, ans))]
        return mk("modular", "math_comp", lang, q, "num", str(ans), steps, variant=v_)
    # small CRT
    m1, m2 = rng.sample((3, 4, 5, 7, 8, 9), 2)
    if math.gcd(m1, m2) != 1:
        return None
    r1, r2 = rng.randrange(m1), rng.randrange(m2)
    cands = [r2 + m2 * i for i in range(m1 + 1)]
    cands = [c for c in cands if c > 0]
    ans = next(c for c in cands if c % m1 == r1)
    shown = [c for c in cands if c <= ans]
    lst = ", ".join(map(str, shown)) if en else "、".join(map(str, shown))
    kw = dict(m1=m1, m2=m2, r1=r1, r2=r2, lst=lst, ans=ans)
    if en:
        q = fmt(rng, ["What is the smallest positive integer that leaves remainder {r1} when divided by {m1} and remainder {r2} when divided by {m2}?",
                      "A basket of eggs counted {m1} at a time leaves {r1} over, and counted {m2} at a time leaves {r2} over. What is the smallest possible number of eggs?"], kw)
        steps = ["Positive numbers with remainder %d mod %d: %s." % (r2, m2, lst), "The first that leaves remainder %d mod %d is %d." % (r1, m1, ans)]
    else:
        q = fmt(rng, ["一个正整数除以{m1}余{r1}，除以{m2}余{r2}，这个数最小是多少？", "一筐鸡蛋，{m1}个{m1}个地数余{r1}个，{m2}个{m2}个地数余{r2}个，这筐鸡蛋最少有多少个？"], kw)
        steps = ["除以%d余%d的正整数依次为：%s。" % (m2, r2, lst), "其中第一个除以%d余%d的是%d。" % (m1, r1, ans)]
    if ans == 0:
        return None
    return mk("modular", "math_comp", lang, q, "num", str(ans), steps, diff="hard", variant=v_)


# =============================================================================================================== 25. base conversion
ZH_BASE = {2: "二进制", 3: "三进制", 4: "四进制", 5: "五进制", 6: "六进制", 7: "七进制", 8: "八进制", 9: "九进制", 16: "十六进制"}


def to_base(n, b):
    digs = "0123456789ABCDEF"
    s = ""
    while n:
        s = digs[n % b] + s
        n //= b
    return s or "0"


def g_base(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("to_dec", "to_dec", "from_dec", "from_dec", "hex"))
    if v_ == "to_dec":
        b = ch(rng, (2, 2, 3, 4, 5, 6, 7, 8, 8, 9))
        n = rng.randint(b + 1, {2: 255, 3: 700, 4: 1000}.get(b, 3000))
        s = to_base(n, b)
        terms = ["%s \\cdot %d^{%d}" % (d, b, len(s) - 1 - i) for i, d in enumerate(s) if d != "0"]
        vals = [int(d) * b ** (len(s) - 1 - i) for i, d in enumerate(s) if d != "0"]
        q = fmt(rng, ["Convert ${s}_{{{b}}}$ to base 10.", "What is the base-{b} number ${s}_{{{b}}}$ in decimal?", "Write ${s}_{{{b}}}$ as a base-ten number."] if en else
                ["把{zb}数 ${s}_{{({b})}}$ 化成十进制数。", "{zb}数 {s} 等于十进制的多少？"], dict(s=s, b=b, zb=ZH_BASE[b]))
        steps = ["$%s = %s = %d$" % (" + ".join(terms), " + ".join(map(str, vals)), n) + ("." if en else "。")]
        if len(steps[0]) > (380 if en else 190):
            return None
        return mk("base", "math_comp", lang, q, "num", str(n), steps, variant=v_)
    if v_ == "from_dec":
        b = ch(rng, (2, 2, 3, 4, 5, 6, 7, 8, 8, 9))
        n = rng.randint(b + 1, {2: 255, 3: 700, 4: 1000}.get(b, 3000))
        s = to_base(n, b)
        if len(s) > 9:
            return None
        steps, x = [], n
        while x:
            if en:
                steps.append("%d ÷ %d = %d remainder %d." % (x, b, x // b, x % b))
            else:
                steps.append("%d ÷ %d = %d……%d。" % (x, b, x // b, x % b))
            x //= b
        steps.append(("Reading the remainders from bottom to top gives %s." if en else "把余数从下往上排列得 %s。") % s)
        if len(steps) > 11:
            return None
        q = fmt(rng, ["Convert {n} to base {b}.", "Write the decimal number {n} in base {b}.", "What is {n} (base 10) expressed in base {b}?"] if en else
                ["把十进制数{n}化成{zb}数。", "十进制数{n}用{zb}表示是多少？"], dict(n=n, b=b, zb=ZH_BASE[b]))
        return mk("base", "math_comp", lang, q, "num", s, steps, variant=v_, base=b)
    n = rng.randint(17, 4095)
    s = to_base(n, 16)
    if s.isdigit():
        return None
    dv = {"A": 10, "B": 11, "C": 12, "D": 13, "E": 14, "F": 15}
    terms = ["%d \\cdot 16^{%d}" % (dv.get(d, int(d) if d.isdigit() else 0), len(s) - 1 - i) for i, d in enumerate(s) if d != "0"]
    q = fmt(rng, ["What is the hexadecimal number {s} in decimal?", "Convert ${s}_{{16}}$ to base 10."] if en else ["十六进制数 {s} 等于十进制的多少？", "把十六进制数 {s} 化成十进制数。"], dict(s=s))
    steps = []
    letters = [d for d in s if d in dv]
    if letters:
        steps.append(("Digits: %s." if en else "其中 %s。") % ", ".join("%s = %d" % (d, dv[d]) for d in dict.fromkeys(letters)))
    steps.append("$%s = %d$" % (" + ".join(terms), n) + ("." if en else "。"))
    return mk("base", "math_comp", lang, q, "num", str(n), steps, variant=v_)


# =============================================================================================================== 26. digits / multiples
def g_digits(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("digitsum", "multiples", "multiples", "pagedigits", "extreme_multiple", "powdigits"))
    if v_ == "digitsum":
        n = rng.randint(100, 9999999)
        ds = [int(c) for c in str(n)]
        s = sum(ds)
        q = fmt(rng, ["What is the sum of the digits of {n}?", "Find the digit sum of {n}."] if en else ["{n}的各位数字之和是多少？", "求{n}各个数位上的数字之和。"], dict(n=n))
        steps = [] if rng.random() < 0.5 else [" + ".join(map(str, ds)) + " = %d" % s + ("." if en else "。")]
        return mk("digits", "math_grade", lang, q, "num", str(s), steps, diff="easy", variant=v_)
    if v_ == "multiples":
        k = rng.randint(3, 19)
        a = rng.randint(1, 500)
        b = a + rng.randint(50, 2000)
        hi, lo = b // k, (a - 1) // k
        ans = hi - lo
        q = fmt(rng, ["How many multiples of {k} are there from {a} to {b}, inclusive?", "How many integers between {a} and {b} (inclusive) are divisible by {k}?"] if en else
                ["从{a}到{b}（包括{a}和{b}）有多少个{k}的倍数？", "在{a}到{b}之间（含两端）能被{k}整除的整数有几个？"], dict(k=k, a=a, b=b))
        steps = [("Multiples of %d up to %d: $\\lfloor %d/%d \\rfloor = %d$." if en else "不超过%d的%d的倍数，从1到%d共有 $\\lfloor %d/%d \\rfloor = %d$ 个。") %
                 ((k, b, b, k, hi) if en else (b, k, b, b, k, hi)),
                 ("Up to %d: $\\lfloor %d/%d \\rfloor = %d$." if en else "不超过%d的有 $\\lfloor %d/%d \\rfloor = %d$ 个。") % (a - 1, a - 1, k, lo),
                 ("$%d - %d = %d$." if en else "$%d - %d = %d$。") % (hi, lo, ans)]
        return mk("digits", "math_comp", lang, q, "num", str(ans), steps, variant=v_)
    if v_ == "pagedigits":
        N = rng.randint(30, 999)
        one = 9
        two = 2 * (min(N, 99) - 9)
        three = 3 * (N - 99) if N > 99 else 0
        tot = one + two + three
        q = fmt(rng, ["A book has {N} pages numbered from 1. How many digits are printed in total to number all the pages?",
                      "To number the pages of a {N}-page booklet starting at 1, how many digits must be typed?"] if en else
                ["一本书共{N}页，从第1页开始编页码，一共要用多少个数字？", "给一本{N}页的书编页码（从1开始），共需要多少个数码？"], dict(N=N))
        steps = [("Pages 1–9: 9 digits." if en else "1～9页：9个数字。"), ("Pages 10–%d: %d × 2 = %d digits." if en else "10～%d页：%d × 2 = %d（个）。") % (min(N, 99), min(N, 99) - 9, two)]
        if three:
            steps.append(("Pages 100–%d: %d × 3 = %d digits." if en else "100～%d页：%d × 3 = %d（个）。") % (N, N - 99, three))
            steps.append(("Total: 9 + %d + %d = %d." if en else "一共：9 + %d + %d = %d（个）。") % (two, three, tot))
        else:
            steps.append(("Total: 9 + %d = %d." if en else "一共：9 + %d = %d（个）。") % (two, tot))
        return mk("digits", "math_comp", lang, q, "num", str(tot), steps, variant=v_)
    if v_ == "extreme_multiple":
        k = rng.randint(7, 97)
        d = ch(rng, (2, 3, 4))
        largest = rng.random() < 0.5
        if largest:
            top = 10 ** d - 1
            qq, rr = divmod(top, k)
            ans = k * qq
            steps = [("$%d = %d \\times %d + %d$." if en else "$%d \\div %d = %d$ 余 $%d$。") % ((top, k, qq, rr) if en else (top, k, qq, rr)),
                     ("$%d \\times %d = %d$." if en else "$%d \\times %d = %d$。") % (k, qq, ans)]
        else:
            low = 10 ** (d - 1)
            qq = -(-low // k)
            ans = k * qq
            steps = [("$%d \\div %d \\approx %s$, so take $%d$." if en else "$%d \\div %d \\approx %s$，取 $%d$。") % (low, k, num(F(round(low / k * 100), 100)), qq),
                     ("$%d \\times %d = %d$." if en else "$%d \\times %d = %d$。") % (k, qq, ans)]
        if ans < 10 ** (d - 1) or ans >= 10 ** d or k >= 10 ** (d - 1):
            return None
        dw = {2: ("two", "两"), 3: ("three", "三"), 4: ("four", "四")}[d]
        q = fmt(rng, ["What is the {w} {dw}-digit multiple of {k}?", "Find the {w} {dw}-digit number divisible by {k}."] if en else ["能被{k}整除的{w}{dw}位数是多少？", "{w}的{dw}位数中，是{k}的倍数的是多少？"],
                dict(w=("largest" if largest else "smallest") if en else ("最大" if largest else "最小"), dw=dw[0] if en else dw[1], k=k))
        return mk("digits", "math_comp", lang, q, "num", str(ans), steps, variant=v_)
    k = rng.randint(10, 40)
    base = ch(rng, (2, 3, 5, 7))
    n = base ** k
    if n > 10 ** 15 or n < 1000:
        return None
    ds = [int(c) for c in str(n)]
    s = sum(ds)
    q = fmt(rng, ["What is the sum of the digits of ${b}^{{{k}}}$?", "Find the digit sum of ${b}^{{{k}}}$."] if en else ["${b}^{{{k}}}$ 的各位数字之和是多少？"], dict(b=base, k=k))
    steps = [("${%d}^{%d} = %d$." if en else "${%d}^{%d} = %d$。") % (base, k, n), " + ".join(map(str, ds)) + " = %d" % s + ("." if en else "。")]
    return mk("digits", "math_comp", lang, q, "num", str(s), steps, diff="hard", variant=v_)


# =============================================================================================================== 27. sequences
def g_sequence(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("arith_nth", "arith_nth", "arith_which", "arith_two", "geo_nth", "geo_sum"))
    sep = ", " if en else "，"
    if v_.startswith("arith"):
        a1 = rng.randint(-30, 50)
        d = rng.choice([i for i in range(-9, 13) if i != 0])
        terms = [a1 + i * d for i in range(4)]
        T = sep.join(map(str, terms)) + sep + "…"
        if v_ == "arith_nth":
            n = rng.randint(8, 120)
            an = a1 + (n - 1) * d
            q = fmt(rng, ["What is the {n}th term of the arithmetic sequence {T}?", "Find term number {n} of the sequence {T}"] if en else
                    ["等差数列 {T} 的第{n}项是多少？", "求等差数列 {T} 的第{n}项。"], dict(n=n, T=T))
            if en and q.endswith("…"):
                q += "."
            q = q.replace("1th", "1st").replace("2th", "2nd").replace("3th", "3rd").replace("11st", "11th").replace("12nd", "12th").replace("13rd", "13th")
            steps = [("Common difference: $%d - %s = %d$." if en else "公差：$%d - %s = %d$。") % (terms[1], texp(terms[0]), d),
                     ("$a_{%d} = %d + (%d - 1) \\cdot %s = %d$." if en else "$a_{%d} = %d + (%d - 1) \\times %s = %d$。") % (n, a1, n, texp(d), an)]
            return mk("sequence", "math_comp", lang, q, "num", str(an), steps, variant=v_)
        if v_ == "arith_which":
            n = rng.randint(6, 150)
            an = a1 + (n - 1) * d
            q = fmt(rng, ["In the arithmetic sequence {T}, which term is equal to {an}?", "The number {an} appears in the sequence {T} Which term number is it?"] if en else
                    ["{an}是等差数列 {T} 的第几项？", "在等差数列 {T} 中，{an}是第几项？"], dict(T=T, an=an))
            steps = [("Common difference $d = %d$; solve $%d + (n - 1) \\cdot %s = %d$." if en else "公差 $d = %d$，由 $%d + (n - 1) \\times %s = %d$。") % (d, a1, texp(d), an),
                     ("$n - 1 = (%d - %s) \\div %s = %d$, so $n = %d$." if en else "$n - 1 = (%d - %s) \\div %s = %d$，所以 $n = %d$。") % (an, texp(a1), texp(d), n - 1, n)]
            return mk("sequence", "math_comp", lang, q, "num", str(n), steps, variant=v_)
        m, n = sorted(rng.sample(range(2, 30), 2))
        k = rng.randint(1, 60)
        if k in (m, n):
            return None
        am, an, ak = a1 + (m - 1) * d, a1 + (n - 1) * d, a1 + (k - 1) * d
        q = fmt(rng, ["In an arithmetic sequence, the {m}th term is {am} and the {n}th term is {an}. What is the {k}th term?"] if en else
                ["等差数列 $\\{{a_n\\}}$ 中，$a_{{{m}}} = {am}$，$a_{{{n}}} = {an}$，求 $a_{{{k}}}$。"], dict(m=m, n=n, k=k, am=am, an=an))
        q = re.sub(r"\b(\d*1)th", lambda mm: mm.group(1) + ("th" if mm.group(1).endswith("11") else "st"), q)
        q = re.sub(r"\b(\d*2)th", lambda mm: mm.group(1) + ("th" if mm.group(1).endswith("12") else "nd"), q)
        q = re.sub(r"\b(\d*3)th", lambda mm: mm.group(1) + ("th" if mm.group(1).endswith("13") else "rd"), q)
        steps = [("$d = (%d - %s) \\div (%d - %d) = %d$." if en else "公差 $d = (%d - %s) \\div (%d - %d) = %d$。") % (an, texp(am), n, m, d),
                 ("$a_{%d} = a_{%d} + (%d - %d) \\cdot %s = %d$." if en else "$a_{%d} = a_{%d} + (%d - %d) \\times %s = %d$。") % (k, m, k, m, texp(d), ak)]
        return mk("sequence", "math_comp", lang, q, "num", str(ak), steps, variant=v_)
    a1 = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, -1, -2, -3, -5, 32, 64, 81, 96, 128, 162, 243, 256, 486, 729])
    r = F(ch(rng, (2, 3, -2, 2, 3, "1/2", "-3", "1/3", "4", "-1/2", "3/2", "2/3", "5", "-1/3")))
    n = rng.randint(4, 9)
    terms = [a1 * r ** i for i in range(4)]
    T = sep.join(tex(t) if t.denominator == 1 else fr(t) for t in terms) + sep + "…"
    if any(abs(t) > 10 ** 7 for t in (a1 * r ** (n - 1),)):
        return None
    if v_ == "geo_nth":
        an = a1 * r ** (n - 1)
        if an.denominator > 2000:
            return None
        q = fmt(rng, ["What is term number {n} of the geometric sequence {T}", "Find the {n}th term of the geometric sequence {T}"] if en else
                ["等比数列 {T} 的第{n}项是多少？", "求等比数列 {T} 的第{n}项。"], dict(n=n, T=T))
        if en:
            q += "?" if q.startswith("What") else "."
        steps = [("Common ratio: $%s$." if en else "公比 $q = %s$。") % tex(r), ("$a_{%d} = %s \\cdot %s^{%d} = %s$." if en else "$a_{%d} = %s \\times %s^{%d} = %s$。") % (n, tex(a1), texpow(r), n - 1, tex(an))]
        at, g = rat_gold(an)
        return mk("sequence", "math_comp", lang, q, at, g, steps, kind="value", val=an, variant=v_)
    S = sum(a1 * r ** i for i in range(n))
    if S.denominator > 2000:
        return None
    q = fmt(rng, ["Find the sum of the first {n} terms of the geometric sequence {T}", "What is the sum of the first {n} terms of {T}"] if en else
            ["求等比数列 {T} 的前{n}项和。", "等比数列 {T} 前{n}项的和是多少？"], dict(n=n, T=T))
    if en:
        q += "?" if q.startswith("What") else "."
    steps = [("Ratio $r = %s$, first term $%s$." if en else "首项为 $%s$，公比 $q = %s$。") % ((tex(r), tex(a1)) if en else (tex(a1), tex(r))),
             ("$S_{%d} = %s \\cdot \\frac{1 - %s^{%d}}{1 - %s} = %s$." if en else "$S_{%d} = %s \\times \\frac{1 - %s^{%d}}{1 - %s} = %s$。") % (n, texp(a1), texpow(r), n, texp(r), tex(S))]
    at, g = rat_gold(S)
    return mk("sequence", "math_comp", lang, q, at, g, steps, diff="hard", kind="value", val=S, variant=v_)


# =============================================================================================================== 28. arithmetic series sums
def g_series(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("one_to_n", "odd", "a_to_l", "a_to_l", "multiples", "story"))
    if v_ == "one_to_n":
        n = rng.randint(10, 2000)
        S = n * (n + 1) // 2
        q = fmt(rng, ["What is $1 + 2 + 3 + \\cdots + {n}$?", "Find the sum of all integers from 1 to {n}."] if en else ["计算下面的和：$1 + 2 + 3 + \\cdots + {n}$。", "从1加到{n}的和是多少？"], dict(n=n))
        steps = [("$\\frac{%d \\times %d}{2} = %d$." if en else "$(1 + %d) \\times %d \\div 2 = %d$。") % ((n, n + 1, S) if en else (n, n, S))]
        return mk("series", "math_comp", lang, q, "num", str(S), steps, variant=v_)
    if v_ == "odd":
        n = rng.randint(5, 1000)
        L = 2 * n - 1
        q = fmt(rng, ["What is $1 + 3 + 5 + \\cdots + {L}$?", "Find the sum of the odd numbers from 1 to {L}."] if en else ["计算下面的和：$1 + 3 + 5 + \\cdots + {L}$。", "1到{L}之间所有奇数的和是多少？"], dict(L=L))
        steps = [("There are $(%d + 1) \\div 2 = %d$ odd numbers." if en else "共有 $(%d + 1) \\div 2 = %d$ 个奇数。") % (L, n),
                 ("Sum: $%d^2 = %d$." if en else "和为 $%d^2 = %d$。") % (n, n * n)]
        return mk("series", "math_comp", lang, q, "num", str(n * n), steps, variant=v_)
    if v_ in ("a_to_l", "story"):
        a = rng.randint(1, 40)
        d = rng.randint(2, 9)
        n = rng.randint(5, 60 if v_ == "a_to_l" else 25)
        L = a + (n - 1) * d
        S = n * (a + L) // 2
        assert S * 2 == n * (a + L)
        steps = [("Number of terms: $(%d - %d) \\div %d + 1 = %d$." if en else "项数：$(%d - %d) \\div %d + 1 = %d$。") % (L, a, d, n),
                 ("Sum: $(%d + %d) \\times %d \\div 2 = %d$." if en else "和：$(%d + %d) \\times %d \\div 2 = %d$。") % (a, L, n, S)]
        if v_ == "a_to_l":
            q = fmt(rng, ["Find the sum $" + "{a} + {a2} + {a3} + \\cdots + {L}" + "$.", "What is the sum of the arithmetic series ${a} + {a2} + {a3} + \\cdots + {L}$?"] if en else
                    ["计算下面的和：${a} + {a2} + {a3} + \\cdots + {L}$。", "求等差数列的和：${a} + {a2} + {a3} + \\cdots + {L}$。"], dict(a=a, a2=a + d, a3=a + 2 * d, L=L))
            return mk("series", "math_comp", lang, q, "num", str(S), steps, variant=v_)
        kind = rng.randrange(3)
        kw = dict(a=a, d=d, n=n, L=L)
        if en:
            q = [fmt(rng, ["A theater has {n} rows. The first row has {a} seats and each row has {d} more seats than the row in front of it. How many seats are there in all?"], kw),
                 fmt(rng, ["{nm} saves ${a} in the first week and ${d} more each week than the week before. How much has {nm} saved in total after {n} weeks?"], dict(kw, nm=en_person(rng)[0])),
                 fmt(rng, ["Logs are stacked in {n} layers: {a} logs in the top layer and {d} more in each layer below. How many logs are in the stack?"], kw)][kind]
            steps = [("Last term: $%d + (%d - 1) \\times %d = %d$." % (a, n, d, L)), "Total: $(%d + %d) \\times %d \\div 2 = %d$." % (a, L, n, S)]
        else:
            q = [fmt(rng, ["一个剧场共有{n}排座位，第一排有{a}个座位，后面每排都比前一排多{d}个。这个剧场一共有多少个座位？"], kw),
                 fmt(rng, ["{nm}第一周存了{a}元，以后每周都比前一周多存{d}元。{n}周后一共存了多少元？"], dict(kw, nm=zh_name(rng))),
                 fmt(rng, ["一堆钢管共堆了{n}层，最上层有{a}根，往下每层比上一层多{d}根。这堆钢管一共有多少根？"], kw)][kind]
            steps = [("最后一项：$%d + (%d - 1) \\times %d = %d$。" % (a, n, d, L)), "总数：$(%d + %d) \\times %d \\div 2 = %d$。" % (a, L, n, S)]
        unit = [None, "dollars", None][kind] if en else ["个", "元", "根"][kind]
        return mk("series", "math_grade", lang, q, "num", str(S), steps, unit=unit, variant=v_)
    k = rng.randint(3, 13)
    N = rng.randint(50, 1000)
    m = N // k
    S = k * m * (m + 1) // 2
    q = fmt(rng, ["What is the sum of all positive multiples of {k} that are at most {N}?", "Find the sum of the positive multiples of {k} not exceeding {N}."] if en else
            ["不超过{N}的所有{k}的正倍数之和是多少？", "求1到{N}中所有{k}的倍数的和。"], dict(k=k, N=N))
    steps = [("Largest multiple: $%d \\times %d = %d$." if en else "最大的倍数是 $%d \\times %d = %d$。") % (k, m, k * m),
             ("Sum: $%d \\times (1 + 2 + \\cdots + %d) = %d \\times %d = %d$." if en else "和：$%d \\times (1 + 2 + \\cdots + %d) = %d \\times %d = %d$。") % (k, m, k, m * (m + 1) // 2, S)]
    return mk("series", "math_comp", lang, q, "num", str(S), steps, variant=v_)


# =============================================================================================================== 29. counting
WORDS = ["LEVEL", "APPLE", "BANANA", "LETTER", "COFFEE", "PEPPER", "BALLOON", "SUCCESS", "GRAMMAR", "STREET", "TATTOO", "COOKIE", "ADDRESS",
         "CHEESE", "PUZZLE", "RABBIT", "BUBBLE", "COMMITTEE", "ALGEBRA", "PARALLEL", "BOOKKEEPER", "MAMMAL", "NOON", "REFERRAL", "BOOK", "HELLO",
         "SCHOOL", "BALL", "MOON", "GEESE", "KAYAK", "RADAR", "CANCEL", "PIZZA", "GIRAFFE", "BUTTER", "HAPPY", "SUMMER", "DINNER", "MIRROR",
         "COTTON", "KITTEN", "PAPER", "ARRAY", "ASSESS", "EFFECT", "ACCESS", "DOLLAR", "SPEECH", "FREEZE", "TOMATO", "POTATO", "MISSISSIPPI",
         "CALCULUS", "STATISTICS", "INDIANA", "ALABAMA", "BOOKSHELF", "CARROT", "LLAMA", "VILLAGE", "ATTITUDE", "CEREMONY", "DECADE", "EXCELLENT"]
EN_THINGS_ARR = ["different books", "distinct trophies", "different potted plants", "framed photos", "different mugs", "toy cars", "different vases",
                 "paintings", "different candles", "model planes", "different jars of jam", "souvenir plates"]
ZH_THINGS_ARR = [("本", "书"), ("个", "奖杯"), ("盆", "花"), ("张", "照片"), ("个", "杯子"), ("辆", "玩具车"), ("个", "花瓶"), ("幅", "画"), ("个", "玩偶"), ("个", "地球仪模型")]
EN_ROLES = [("a president, a vice president and a secretary", 3, "club"), ("a captain and a vice-captain", 2, "team"), ("gold, silver and bronze medals", 3, "race"),
            ("first, second and third prizes", 3, "contest"), ("a chair and a treasurer", 2, "committee"), ("a lead singer, a guitarist, a drummer and a bassist", 4, "band audition"),
            ("a driver and a navigator", 2, "rally")]
ZH_ROLES = [("班长、副班长和学习委员", 3, "名同学"), ("正、副队长各一名", 2, "名队员"), ("冠军、亚军和季军", 3, "名选手"), ("一、二、三等奖各一名", 3, "件参赛作品"),
            ("组长和副组长", 2, "名组员"), ("主持人、记分员、计时员和裁判员", 4, "名志愿者")]
EN_CHOOSE = [("people", "a {k}-person committee"), ("books", "{k} books to take on vacation"), ("pizza toppings", "{k} toppings"), ("songs", "{k} songs for a playlist"),
             ("students", "{k} students for a relay team"), ("ice-cream flavors", "{k} flavors for a sampler"), ("board games", "{k} games for game night"), ("paint colors", "{k} colors for a mural")]
ZH_CHOOSE = [("人", "{k}人组成一个小组"), ("本不同的书", "{k}本带去旅行"), ("种不同的水果", "{k}种做水果沙拉"), ("首歌", "{k}首组成歌单"), ("名同学", "{k}名参加接力赛"),
             ("种口味的冰淇淋", "{k}种组成拼盘"), ("门选修课", "{k}门来学习"), ("个景点", "{k}个安排进行程")]


def _perm(n, k):
    return math.factorial(n) // math.factorial(n - k)


def g_counting(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("arrange", "ordered", "committee", "together", "apart", "mixed", "atleast", "handshake", "outfits", "grid", "word", "digits"))
    fact = math.factorial
    nm = en_person(rng)[0] if en else zh_name(rng)
    if v_ == "arrange":
        n = rng.randint(3, 10)
        if en:
            obj = ch(rng, EN_THINGS_ARR)
            q = fmt(rng, ["In how many ways can {n} {o} be arranged in a row?", "{nm} wants to line up {n} {o} on a shelf. In how many different orders can they be placed?",
                          "How many different orderings are there for {n} {o} placed side by side?"], dict(n=n, o=obj, nm=nm))
        else:
            mw, obj = ch(rng, ZH_THINGS_ARR)
            q = fmt(rng, ["{nm}有{n}{mw}不同的{o}，要摆成一排，有多少种不同的摆法？", "把{n}{mw}不同的{o}排成一行，一共有多少种排法？"], dict(n=n, o=obj, nm=nm, mw=mw))
        steps = ["$%d! = %s = %d$" % (n, " \\times ".join(str(i) for i in range(n, 0, -1)), fact(n)) + ("." if en else "。")]
        return mk("counting", "math_comp", lang, q, "num", str(fact(n)), steps, variant=v_)
    if v_ == "ordered":
        if en:
            roles, k, grp = ch(rng, EN_ROLES)
            n = rng.randint(k + 2, 30)
            q = fmt(rng, ["A {g} has {n} members, and {r} are to be chosen from them, no one holding two posts. In how many ways can this be done?",
                          "In how many ways can {r} be assigned among {n} candidates in {nm}'s {g}, if each person gets at most one?"], dict(g=grp, n=n, r=roles, nm=nm))
            steps = ["$%s = %d$." % (" \\times ".join(str(n - i) for i in range(k)), _perm(n, k))]
        else:
            roles, k, grp = ch(rng, ZH_ROLES)
            n = rng.randint(k + 2, 30)
            q = fmt(rng, ["从{n}{g}中选出{r}，有多少种不同的选法？", "{nm}所在的小组有{n}{g}，要从中选出{r}（每人最多担任一项），共有多少种选法？"], dict(g=grp, n=n, r=roles, nm=nm))
            steps = ["$\\mathrm{A}_{%d}^{%d} = %s = %d$。" % (n, k, " \\times ".join(str(n - i) for i in range(k)), _perm(n, k))]
        return mk("counting", "math_comp", lang, q, "num", str(_perm(n, k)), steps, variant=v_)
    if v_ == "committee":
        n, k = rng.randint(5, 30), rng.randint(2, 6)
        if k >= n - 1:
            return None
        C = math.comb(n, k)
        if en:
            pool, what = ch(rng, EN_CHOOSE)
            q = fmt(rng, ["From {n} {p}, how many ways are there to choose {w}?", "{nm} must pick {w} from {n} {p}. How many different selections are possible?"], dict(n=n, p=pool, w=what.format(k=k), nm=nm))
        else:
            pool, what = ch(rng, ZH_CHOOSE)
            q = fmt(rng, ["从{n}{p}中选出{w}，有多少种不同的选法？", "{nm}要从{n}{p}中挑选{w}，共有多少种选法？"], dict(n=n, p=pool, w=what.format(k=k), nm=nm))
        num_s = " \\times ".join(str(n - i) for i in range(k))
        den_s = " \\times ".join(str(k - i) for i in range(k))
        steps = [("$\\binom{%d}{%d} = \\frac{%s}{%s} = %d$." if en else "$\\mathrm{C}_{%d}^{%d} = \\frac{%s}{%s} = %d$。") % (n, k, num_s, den_s, C)]
        return mk("counting", "math_comp", lang, q, "num", str(C), steps, variant=v_)
    if v_ in ("together", "apart"):
        n = rng.randint(4, 9)
        tog = 2 * fact(n - 1)
        a, b = en_names(rng, 2) if en else zh_names(rng, 2)
        if v_ == "together":
            q = ("%d people, including %s and %s, stand in a row for a photo. In how many arrangements are %s and %s next to each other?" % (n, a, b, a, b)) if en else \
                ("包括%s和%s在内的%d个人站成一排照相，%s和%s必须相邻，有多少种排法？" % (a, b, n, a, b))
            steps = [("Treat %s and %s as one block: $%d! = %d$ arrangements." if en else "把%s和%s看成一个整体，有 $%d! = %d$ 种排法。") % (a, b, n - 1, fact(n - 1)),
                     ("The block can be ordered in 2 ways: $2 \\times %d = %d$." if en else "两人内部有2种顺序：$2 \\times %d = %d$。") % (fact(n - 1), tog)]
            return mk("counting", "math_comp", lang, q, "num", str(tog), steps, variant=v_)
        ans = fact(n) - tog
        q = ("%d people, including %s and %s, line up in a row. In how many arrangements are %s and %s not next to each other?" % (n, a, b, a, b)) if en else \
            ("包括%s和%s在内的%d个人站成一排，%s和%s不相邻，有多少种排法？" % (a, b, n, a, b))
        steps = [("All arrangements: $%d! = %d$." if en else "全部排法：$%d! = %d$。") % (n, fact(n)),
                 ("Adjacent: $2 \\times %d! = %d$." if en else "相邻的排法：$2 \\times %d! = %d$。") % (n - 1, tog),
                 ("$%d - %d = %d$." if en else "$%d - %d = %d$。") % (fact(n), tog, ans)]
        return mk("counting", "math_comp", lang, q, "num", str(ans), steps, diff="hard", variant=v_)
    if v_ in ("mixed", "atleast"):
        M, W = rng.randint(3, 14), rng.randint(3, 14)
        g1, g2 = ch(rng, [("boys", "girls"), ("teachers", "parents"), ("seniors", "juniors"), ("violinists", "cellists"), ("men", "women")]) if en else \
            ch(rng, [("男生", "女生"), ("老师", "家长"), ("六年级学生", "五年级学生"), ("男队员", "女队员")])
        if v_ == "mixed":
            a, b = rng.randint(1, min(4, M - 1)), rng.randint(1, min(4, W - 1))
            ans = math.comb(M, a) * math.comb(W, b)
            q = ("From %d %s and %d %s, %s chooses %d %s and %d %s for a committee. How many committees are possible?" % (M, g1, W, g2, nm, a, g1, b, g2)) if en else \
                ("从%d名%s和%d名%s中选出%d名%s和%d名%s参加活动，有多少种选法？" % (M, g1, W, g2, a, g1, b, g2))
            steps = [("$\\binom{%d}{%d} \\times \\binom{%d}{%d} = %d \\times %d = %d$." if en else "$\\mathrm{C}_{%d}^{%d} \\times \\mathrm{C}_{%d}^{%d} = %d \\times %d = %d$。") %
                     (M, a, W, b, math.comb(M, a), math.comb(W, b), ans)]
            return mk("counting", "math_comp", lang, q, "num", str(ans), steps, variant=v_)
        k = rng.randint(2, 5)
        if k > M:
            return None
        tot, none = math.comb(M + W, k), math.comb(M, k)
        ans = tot - none
        q = ("From %d %s and %d %s, a group of %d is chosen. In how many ways can this be done so that at least one of the %s is included?" % (M, g1, W, g2, k, g2)) if en else \
            ("从%d名%s和%d名%s中选出%d人，要求至少有1名%s，有多少种选法？" % (M, g1, W, g2, k, g2))
        steps = [("All choices: $\\binom{%d}{%d} = %d$." if en else "全部选法：$\\mathrm{C}_{%d}^{%d} = %d$。") % (M + W, k, tot),
                 ("None of the %s: $\\binom{%d}{%d} = %d$." % (g2, M, k, none)) if en else "一个%s都没有：$\\mathrm{C}_{%d}^{%d} = %d$。" % (g2, M, k, none),
                 ("$%d - %d = %d$." if en else "$%d - %d = %d$。") % (tot, none, ans)]
        return mk("counting", "math_comp", lang, q, "num", str(ans), steps, diff="hard", variant=v_)
    if v_ == "handshake":
        n = rng.randint(4, 80)
        ans = n * (n - 1) // 2
        q = fmt(rng, ["At a meeting, each of {n} people shakes hands with every other person exactly once. How many handshakes take place?",
                      "In a round-robin tournament with {n} teams, each team plays every other team once. How many games are played?",
                      "{n} points lie on a circle. How many line segments can be drawn joining two of them?",
                      "{nm} invites {n1} friends to a party, and everyone there, including {nm}, clinks glasses with everyone else once. How many clinks are there?"] if en else
                ["{n}个人聚会，每两人都握一次手，一共握手多少次？", "{n}支球队进行单循环比赛（每两队赛一场），一共要比赛多少场？", "圆上有{n}个点，每两点连一条线段，一共可以连多少条？",
                 "{nm}和{n1}个同学互相赠送贺卡，每两人之间互通一次电话，一共要打多少次电话？".replace("互相赠送贺卡，", "")], dict(n=n, n1=n - 1, nm=nm))
        steps = [("$\\binom{%d}{2} = \\frac{%d \\times %d}{2} = %d$." if en else "$%d \\times %d \\div 2 = %d$。") % ((n, n, n - 1, ans) if en else (n, n - 1, ans))]
        return mk("counting", "math_comp", lang, q, "num", str(ans), steps, variant=v_)
    if v_ == "outfits":
        a, b, c = rng.randint(2, 12), rng.randint(2, 12), rng.randint(2, 8)
        ans = a * b * c
        if en:
            q = ch(rng, ["%s has %d shirts, %d pairs of pants and %d pairs of shoes. How many different outfits of one shirt, one pair of pants and one pair of shoes are possible?",
                         "A diner offers %d starters, %d main courses and %d desserts. %s orders one of each. How many different meals are possible?",
                         "An ice-cream stand has %d flavors, %d toppings and %d kinds of cone. If %s picks one of each, how many different treats can be made?"])
            q = q % ((nm, a, b, c) if q.startswith("%s") else (a, b, c, nm))
        else:
            q = ch(rng, ["%s有%d件上衣、%d条裤子和%d双鞋，各选一件（条、双）搭配，一共有多少种不同的穿法？", "餐厅有%d种凉菜、%d种热菜和%d种汤，%s各点一种，有多少种不同的点法？",
                         "从甲地到乙地有%d条路，从乙地到丙地有%d条路，从丙地到丁地有%d条路。%s从甲地经乙地、丙地到丁地，有多少种走法？"])
            q = q % ((nm, a, b, c) if q.startswith("%s") else (a, b, c, nm))
        steps = ["$%d \\times %d \\times %d = %d$" % (a, b, c, ans) + ("." if en else "。")]
        return mk("counting", "math_grade", lang, q, "num", str(ans), steps, diff="easy", variant=v_)
    if v_ == "grid":
        m, n = rng.randint(2, 10), rng.randint(2, 10)
        ans = math.comb(m + n, m)
        q = fmt(rng, ["On a grid, how many shortest paths go from $(0,0)$ to $({m},{n})$ moving only right or up one unit at a time?",
                      "{nm} walks through a city laid out in square blocks, going {m} blocks east and {n} blocks north. How many different shortest routes are there?"] if en else
                ["在方格网中，从点 $(0,0)$ 走到点 $({m},{n})$，每次只能向右或向上走一格，最短路线有多少条？", "{nm}家所在街区是方格形的，从家到学校要向东走{m}个街区、向北走{n}个街区，最短的路线有多少条？"],
                dict(m=m, n=n, nm=nm))
        steps = [("Each path has %d steps east and %d steps north: $\\binom{%d}{%d} = %d$." if en else "每条路线含%d步向右（东）、%d步向上（北），共 $\\mathrm{C}_{%d}^{%d} = %d$ 条。") % (m, n, m + n, m, ans)]
        return mk("counting", "math_comp", lang, q, "num", str(ans), steps, variant=v_)
    if v_ == "word":
        w = ch(rng, WORDS)
        cnt = {}
        for c in w:
            cnt[c] = cnt.get(c, 0) + 1
        rep = {c: k for c, k in cnt.items() if k > 1}
        if not rep:
            return None
        ans = fact(len(w))
        for k in rep.values():
            ans //= fact(k)
        den = " \\cdot ".join("%d!" % k for k in rep.values())
        q = fmt(rng, ["How many distinct arrangements of the letters in the word {w} are there?", "In how many different ways can the letters of {w} be arranged?",
                      "{nm} writes the letters of {w} on tiles. How many different strings can be made using all the tiles?"] if en else
                ["把单词 {w} 的字母重新排列，可以得到多少种不同的排列？", "用单词 {w} 中的全部字母可以排出多少个不同的字母串？"], dict(w=w, nm=nm))
        rl = ", ".join("%s ×%d" % (c, k) for c, k in rep.items())
        steps = [("%d letters with repeats %s." if en else "共%d个字母，重复的有 %s。") % (len(w), rl), ("$\\frac{%d!}{%s} = %d$." if en else "$\\frac{%d!}{%s} = %d$。") % (len(w), den, ans)]
        return mk("counting", "math_comp", lang, q, "num", str(ans), steps, variant=v_)
    S = sorted(rng.sample(range(1, 10), rng.randint(4, 7)))
    L = rng.randint(2, 4)
    if L > len(S):
        return None
    cond = ch(rng, ("any", "even", "odd"))
    k = len(S)
    ev = [d for d in S if d % 2 == 0]
    od = [d for d in S if d % 2]
    if cond == "any":
        ans = _perm(k, L)
    else:
        pool = ev if cond == "even" else od
        if not pool:
            return None
        ans = len(pool) * _perm(k - 1, L - 1)
    ds = (", " if en else "、").join(map(str, S))
    if en:
        lw = {2: "two", 3: "three", 4: "four"}[L]
        q = "Using only the digits %s, each at most once, how many %s-digit %snumbers can be formed?" % (ds, lw, {"any": "", "even": "even ", "odd": "odd "}[cond])
        if cond == "any":
            steps = ["$%s = %d$." % (" \\times ".join(str(k - i) for i in range(L)), ans)]
        else:
            steps = ["Units digit: %d %s choices; the other %d places: $%s$." % (len(pool), cond, L - 1, " \\times ".join(str(k - 1 - i) for i in range(L - 1))),
                     "$%d \\times %d = %d$." % (len(pool), _perm(k - 1, L - 1), ans)]
    else:
        lw = {2: "两", 3: "三", 4: "四"}[L]
        q = "用%s这%d个数字组成没有重复数字的%s位%s，一共可以组成多少个？" % (ds, k, lw, {"any": "数", "even": "偶数", "odd": "奇数"}[cond])
        if cond == "any":
            steps = ["$\\mathrm{A}_{%d}^{%d} = %s = %d$。" % (k, L, " \\times ".join(str(k - i) for i in range(L)), ans)]
        else:
            steps = ["个位有%d种选法，其余%d位有 $%s$ 种。" % (len(pool), L - 1, " \\times ".join(str(k - 1 - i) for i in range(L - 1))), "$%d \\times %d = %d$。" % (len(pool), _perm(k - 1, L - 1), ans)]
    return mk("counting", "math_comp", lang, q, "num", str(ans), steps, variant=v_)


# =============================================================================================================== 30. probability
EN_COLORS = ["red", "blue", "green", "yellow", "white", "black", "purple", "orange"]
ZH_COLORS = ["红", "蓝", "绿", "黄", "白", "黑", "紫"]
EN_BAGITEMS = ["marbles", "balls", "beads", "counters", "tokens", "candies"]
ZH_BAGITEMS = [("球", "个", "球"), ("珠子", "颗", "珠子"), ("棋子", "枚", "棋子"), ("糖果", "颗", "色糖果"), ("小球", "个", "色小球")]
EN_BAGS = ["A bag contains", "A jar holds", "A box has", "A drawstring pouch contains", "A tin holds"]
ZH_BAGS = ["袋子里有", "一个盒子里装着", "罐子里有", "一个不透明的口袋里有"]


def _join_en(parts):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def g_probability(rng, lang):
    en = lang == "en"
    v_ = rng.choices(("dice_sum", "dice_other", "coins", "bag_one", "bag_two", "bag_repl", "cards", "numcards", "spinner", "die"),
                     (0.25, 0.15, 0.5, 2.5, 2.5, 1.2, 0.25, 1.5, 0.4, 0.15))[0]
    steps = []
    wrong = []
    if v_ == "dice_sum":
        s = rng.randint(2, 12)
        mode = ch(rng, ("eq", "ge", "le"))
        pairs = [(i, j) for i in range(1, 7) for j in range(1, 7)
                 if (i + j == s if mode == "eq" else i + j >= s if mode == "ge" else i + j <= s)]
        fav = len(pairs)
        if fav in (0, 36):
            return None
        p = F(fav, 36)
        cond = ({"eq": "is %d", "ge": "is at least %d", "le": "is at most %d"}[mode] % s) if en else ({"eq": "等于%d", "ge": "不小于%d", "le": "不大于%d"}[mode] % s)
        q = (fmt(rng, ["Two fair dice are rolled. What is the probability that the sum {c}?", "When a pair of standard dice is thrown, what is the probability the total {c}?",
                       "{nm} rolls two six-sided dice. What is the probability that the sum of the numbers {c}?"], dict(c=cond, nm=en_person(rng)[0])) if en else
             fmt(rng, ["同时掷两枚质地均匀的骰子，点数之和{c}的概率是多少？", "掷两颗骰子，两个点数的和{c}的概率是多少？", "{nm}同时掷两枚骰子，朝上的点数之和{c}的概率是多少？"], dict(c=cond, nm=zh_name(rng))))
        if mode == "eq" and fav <= 6:
            pl = ", ".join("(%d,%d)" % pr for pr in pairs)
            steps = [("Favorable outcomes: %s, so %d of 36." if en else "满足条件的有 %s，共%d种，总共36种。") % (pl, fav)]
        else:
            steps = [("Counting the 36 equally likely outcomes gives %d favorable ones." if en else "36种等可能结果中，满足条件的有%d种。") % fav]
        steps.append(("$P = \\frac{%d}{36} = %s$." if en else "$P = \\frac{%d}{36} = %s$。") % (fav, tex(p)) if p.denominator != 36 else ("$P = %s$." if en else "$P = %s$。") % tex(p))
        wrong = [F(fav, 12), F(fav + 1, 36), 1 - p, F(fav, 21)]
    elif v_ == "dice_other":
        kind = ch(rng, ("doubles", "atleast6", "prod_even", "diff"))
        if kind == "doubles":
            fav, c_en, c_zh = 6, "both dice show the same number", "两个点数相同"
        elif kind == "atleast6":
            fav, c_en, c_zh = 11, "at least one die shows a 6", "至少有一枚是6点"
        elif kind == "prod_even":
            fav, c_en, c_zh = 27, "the product of the two numbers is even", "两个点数的积是偶数"
        else:
            dd = rng.randint(1, 5)
            fav = 2 * (6 - dd)
            c_en, c_zh = "the two numbers differ by exactly %d" % dd, "两个点数之差的绝对值是%d" % dd
        p = F(fav, 36)
        q = (fmt(rng, ["Two fair dice are rolled. What is the probability that {c}?", "{nm} throws a pair of dice. What is the probability that {c}?"], dict(c=c_en, nm=en_person(rng)[0])) if en else
             fmt(rng, ["同时掷两枚均匀的骰子，{c}的概率是多少？", "{nm}掷两颗骰子，{c}的概率是多少？"], dict(c=c_zh, nm=zh_name(rng))))
        if kind == "atleast6":
            steps = [("No 6 on either die: $5 \\times 5 = 25$ outcomes." if en else "两枚都不是6点有 $5 \\times 5 = 25$ 种。"), ("$P = 1 - \\frac{25}{36} = \\frac{11}{36}$." if en else "$P = 1 - \\frac{25}{36} = \\frac{11}{36}$。")]
        elif kind == "prod_even":
            steps = [("Product odd only if both are odd: $3 \\times 3 = 9$ outcomes." if en else "积为奇数要求两个都是奇数：$3 \\times 3 = 9$ 种。"), ("$P = 1 - \\frac{9}{36} = \\frac{3}{4}$." if en else "$P = 1 - \\frac{9}{36} = \\frac{3}{4}$。")]
        else:
            steps = [("Favorable outcomes: %d of 36." if en else "满足条件的结果有%d种，共36种。") % fav, ("$P = \\frac{%d}{36} = %s$." if en else "$P = \\frac{%d}{36} = %s$。") % (fav, tex(p))]
        wrong = [F(fav, 12) if fav < 12 else F(1, 2), 1 - p, F(fav + 1, 36), F(1, 6) if p != F(1, 6) else F(1, 3)]
    elif v_ == "coins":
        n = rng.randint(2, 10)
        kind = ch(rng, ("exact", "exact", "atleast1", "atmost1"))
        what = ch(rng, ("heads", "tails")) if en else ch(rng, ("正面", "反面"))
        obj_en = ch(rng, ["A fair coin is tossed %d times.", "%s flips a fair coin %d times.", "%d fair coins are tossed at once."])
        obj_en = obj_en % ((en_person(rng)[0], n) if obj_en.startswith("%s") else (n,))
        obj_zh = ch(rng, ["把一枚均匀的硬币连续抛%d次，", "%s把一枚硬币抛了%d次，", "同时抛掷%d枚均匀的硬币，"])
        obj_zh = obj_zh % ((zh_name(rng), n) if obj_zh.startswith("%s") else (n,))
        tot = 2 ** n
        if kind == "atleast1":
            p = 1 - F(1, tot)
            q = (obj_en + " What is the probability of getting at least one %s?" % what[:-1] if what == "heads" else obj_en + " What is the probability of at least one tail?") if en else obj_zh + "至少出现一次%s的概率是多少？" % what
            steps = [("No %s at all: $\\left(\\frac{1}{2}\\right)^{%d} = \\frac{1}{%d}$." % (what, n, tot)) if en else "一次%s都没有的概率是 $\\left(\\frac{1}{2}\\right)^{%d} = \\frac{1}{%d}$。" % (what, n, tot),
                     ("$P = 1 - \\frac{1}{%d} = %s$." if en else "$P = 1 - \\frac{1}{%d} = %s$。") % (tot, tex(p))]
            wrong = [F(1, tot), F(n, tot), F(1, 2), 1 - F(1, tot // 2)]
        elif kind == "atmost1":
            p = F(n + 1, tot)
            q = (obj_en + " What is the probability of getting at most one %s?" % ("head" if what == "heads" else "tail")) if en else obj_zh + "最多出现一次%s的概率是多少？" % what
            steps = [("Zero or one %s: $1 + %d = %d$ outcomes out of $2^{%d} = %d$." % (what, n, n + 1, n, tot)) if en else "出现0次或1次%s共有 $1 + %d = %d$ 种，总共 $2^{%d} = %d$ 种。" % (what, n, n + 1, n, tot),
                     ("$P = \\frac{%d}{%d} = %s$." if en else "$P = \\frac{%d}{%d} = %s$。") % (n + 1, tot, tex(p))]
            wrong = [F(n, tot), F(1, tot), F(n + 2, tot), 1 - p]
        else:
            k = rng.randint(0, n)
            c = math.comb(n, k)
            p = F(c, tot)
            q = (obj_en + " What is the probability of exactly %d %s?" % (k, what if k != 1 else what[:-1])) if en else obj_zh + "恰好出现%d次%s的概率是多少？" % (k, what)
            steps = [("Ways to get exactly %d: $\\binom{%d}{%d} = %d$; total outcomes $2^{%d} = %d$." if en else "恰好%d次的情况有 $\\mathrm{C}_{%d}^{%d} = %d$ 种，总共 $2^{%d} = %d$ 种。") % (k, n, k, c, n, tot),
                     ("$P = \\frac{%d}{%d} = %s$." if en else "$P = \\frac{%d}{%d} = %s$。") % (c, tot, tex(p))]
            wrong = [F(1, tot) if c != 1 else F(1, 2), F(k, n) if k else F(1, n), F(c, 2 * tot), 1 - p]
    elif v_ in ("bag_one", "bag_two", "bag_repl"):
        k = ch(rng, (2, 3, 3))
        cols = rng.sample(range(len(EN_COLORS) if en else len(ZH_COLORS)), k)
        cnt = [rng.randint(1, 15) for _ in range(k)]
        T = sum(cnt)
        names = [EN_COLORS[i] for i in cols] if en else [ZH_COLORS[i] for i in cols]
        if en:
            it = ch(rng, EN_BAGITEMS)
            have = _join_en(["%d %s" % (c, nmc) for c, nmc in zip(cnt, names)]) + " " + it
            lead = ch(rng, EN_BAGS) + " " + have + "."
        else:
            it, mw, suf = ch(rng, ZH_BAGITEMS)
            have = "、".join("%d%s%s%s" % (c, mw, nmc, suf) for c, nmc in zip(cnt, names))
            lead = ch(rng, ZH_BAGS) + have + "，它们除颜色外完全相同。"
        i0 = rng.randrange(k)
        c0, n0 = names[i0], cnt[i0]
        if v_ == "bag_one":
            neg = rng.random() < 0.25
            fav = T - n0 if neg else n0
            p = F(fav, T)
            if en:
                q = lead + " " + ch(rng, ["One is drawn at random. What is the probability that it is %s%s?", "If one is picked without looking, what is the probability it is %s%s?"]) % ("not " if neg else "", c0)
                steps = (["Not %s: %d − %d = %d of them." % (c0, T, n0, fav)] if neg else []) + ["$P = \\frac{%d}{%d} = %s$." % (fav, T, tex(p)) if F(fav, T).denominator != T else "$P = \\frac{%d}{%d}$." % (fav, T)]
            else:
                q = lead + ch(rng, ["从中任意摸出一" + mw + "，摸到%s%s的概率是多少？", "闭上眼睛随便摸一" + mw + "，摸到%s%s的可能性是多少？"]) % ("不是" if neg else "", c0 + suf.replace("色", "色" if suf.startswith("色") else ""))
                steps = (["不是%s色的有 %d − %d = %d（%s）。" % (c0, T, n0, fav, mw)] if neg else []) + ["$P = \\frac{%d}{%d} = %s$。" % (fav, T, tex(p)) if F(fav, T).denominator != T else "$P = \\frac{%d}{%d}$。" % (fav, T)]
            wrong = [F(fav, T - fav) if T - fav and fav < T - fav else F(1, k), F(fav, T + 1), 1 - p, F(1, k)]
        elif v_ == "bag_two":
            if n0 < 2 or T < 4:
                return None
            kind = ch(rng, ("both", "both", "mixed", "atleast"))
            if kind == "mixed" and k >= 2:
                i1 = (i0 + 1) % k
                c1, n1 = names[i1], cnt[i1]
                p = F(2 * n0 * n1, T * (T - 1))
                if en:
                    q = lead + " Two are drawn at random without replacement. What is the probability of getting one %s and one %s?" % (c0, c1)
                    steps = ["$P = 2 \\times \\frac{%d}{%d} \\times \\frac{%d}{%d} = %s$." % (n0, T, n1, T - 1, tex(p))]
                else:
                    q = lead + "从中不放回地任取两个，恰好一个%s色、一个%s色的概率是多少？" % (c0, c1)
                    steps = ["$P = 2 \\times \\frac{%d}{%d} \\times \\frac{%d}{%d} = %s$。" % (n0, T, n1, T - 1, tex(p))]
                wrong = [F(n0 * n1, T * (T - 1)), F(2 * n0 * n1, T * T), F(n0 * n1, T * T), F(n0 + n1, T) if n0 + n1 < T else F(1, 2)]
            elif kind == "atleast":
                rest = T - n0
                if rest < 2:
                    return None
                p = 1 - F(rest * (rest - 1), T * (T - 1))
                if en:
                    q = lead + " Two are drawn without replacement. What is the probability that at least one of them is %s?" % c0
                    steps = ["Neither is %s: $\\frac{%d}{%d} \\times \\frac{%d}{%d} = %s$." % (c0, rest, T, rest - 1, T - 1, tex(1 - p)), "$P = 1 - %s = %s$." % (tex(1 - p), tex(p))]
                else:
                    q = lead + "从中不放回地任取两个，至少有一个是%s色的概率是多少？" % c0
                    steps = ["两个都不是%s色的概率：$\\frac{%d}{%d} \\times \\frac{%d}{%d} = %s$。" % (c0, rest, T, rest - 1, T - 1, tex(1 - p)), "$P = 1 - %s = %s$。" % (tex(1 - p), tex(p))]
                wrong = [1 - p, F(n0, T), F(2 * n0, T) if 2 * n0 < T else F(n0, T + 1), 1 - F(rest * rest, T * T)]
            else:
                p = F(n0 * (n0 - 1), T * (T - 1))
                if en:
                    q = lead + " " + ch(rng, ["Two are drawn at random without replacement. What is the probability that both are %s?", "Two are taken out one after the other without putting the first back. What is the probability that both are %s?"]) % c0
                    steps = ["$P = \\frac{%d}{%d} \\times \\frac{%d}{%d} = %s$." % (n0, T, n0 - 1, T - 1, tex(p))]
                else:
                    q = lead + "从中不放回地先后取出两个，两个都是%s色的概率是多少？" % c0
                    steps = ["$P = \\frac{%d}{%d} \\times \\frac{%d}{%d} = %s$。" % (n0, T, n0 - 1, T - 1, tex(p))]
                wrong = [F(n0 * n0, T * T), F(n0, T), F(n0 * (n0 - 1), T * T), F(n0 - 1, T - 1)]
        else:
            p = F(n0 * n0, T * T)
            if en:
                q = lead + " One is drawn, its color noted, and it is put back; then a second is drawn. What is the probability that both draws are %s?" % c0
                steps = ["$P = \\frac{%d}{%d} \\times \\frac{%d}{%d} = %s$." % (n0, T, n0, T, tex(p))]
            else:
                q = lead + "从中摸出一个，记下颜色后放回，再摸一个。两次都摸到%s色的概率是多少？" % c0
                steps = ["$P = \\frac{%d}{%d} \\times \\frac{%d}{%d} = %s$。" % (n0, T, n0, T, tex(p))]
            wrong = [F(n0 * (n0 - 1), T * (T - 1)) if n0 > 1 else F(1, T), F(n0, T), F(2 * n0, T * T), F(n0, T * T)]
    elif v_ == "cards":
        ev = ch(rng, [("a heart", "红桃", 13), ("a face card (jack, queen or king)", "人头牌（J、Q、K）", 12), ("a red king", "红色的K", 2), ("an ace", "A", 4),
                      ("an ace or a heart", "A或红桃", 16), ("a number card from 2 to 10", "2到10的数字牌", 36), ("a black card", "黑色的牌", 26),
                      ("the queen of spades", "黑桃Q", 1), ("a club or a diamond", "梅花或方块", 26), ("a red card or a jack", "红色牌或J", 28),
                      ("a king or a queen", "K或Q", 8), ("a spade higher than 10 (J, Q, K or A)", "比10大的黑桃（J、Q、K、A）", 4), ("an even-numbered card (2, 4, 6, 8 or 10)", "点数为偶数的数字牌（2、4、6、8、10）", 20)])
        e_en, e_zh, fav = ev
        p = F(fav, 52)
        q = (fmt(rng, ["One card is drawn at random from a standard 52-card deck. What is the probability that it is {e}?",
                       "{nm} shuffles a standard deck of 52 cards and turns over the top card. What is the probability that it is {e}?"], dict(e=e_en, nm=en_person(rng)[0])) if en else
             fmt(rng, ["从一副去掉大小王的52张扑克牌中随机抽取一张，抽到{e}的概率是多少？", "{nm}把一副没有大小王的扑克牌（52张）洗匀后任意抽出一张，抽到{e}的概率是多少？"], dict(e=e_zh, nm=zh_name(rng))))
        steps = [("There are %d such cards, so $P = \\frac{%d}{52} = %s$." if en else "这样的牌有%d张，$P = \\frac{%d}{52} = %s$。") % (fav, fav, tex(p))]
        if fav == 16:
            steps.insert(0, ("13 hearts plus 3 other aces: 16 cards." if en else "13张红桃加上另外3张A，共16张。"))
        if fav == 28:
            steps.insert(0, ("26 red cards plus 2 black jacks: 28 cards." if en else "26张红色牌加上2张黑色的J，共28张。"))
        wrong = [F(fav, 54), F(fav + 1, 52), 1 - p, F(fav, 13) if fav < 13 else F(1, 2)]
    elif v_ in ("numcards", "spinner"):
        N = rng.randint(10, 300) if v_ == "numcards" else rng.randint(4, 36)
        kind = ch(rng, ("mult", "mult", "mult", "gt", "gt", "square", "prime", "odd", "digit"))
        if kind == "mult":
            kk = rng.randint(2, 12)
            favs = [x for x in range(1, N + 1) if x % kk == 0]
            e_en, e_zh = "a multiple of %d" % kk, "%d的倍数" % kk
        elif kind == "gt":
            m = rng.randint(1, N - 2)
            favs = [x for x in range(m + 1, N + 1)]
            e_en, e_zh = "greater than %d" % m, "大于%d的数" % m
        elif kind == "digit":
            dg = rng.randint(0, 9)
            favs = [x for x in range(1, N + 1) if x % 10 == dg]
            e_en, e_zh = "a number ending in %d" % dg, "个位是%d的数" % dg
        elif kind == "square":
            favs = [x * x for x in range(1, 18) if x * x <= N]
            e_en, e_zh = "a perfect square", "完全平方数"
        elif kind == "prime":
            if N > 100:
                return None
            favs = [x for x in range(2, N + 1) if is_prime(x)]
            e_en, e_zh = "a prime number", "质数"
        else:
            favs = [x for x in range(1, N + 1) if x % 2]
            e_en, e_zh = "an odd number", "奇数"
        fav = len(favs)
        if fav in (0, N):
            return None
        p = F(fav, N)
        if v_ == "numcards":
            q = (fmt(rng, ["Cards numbered 1 to {N} are shuffled and one is drawn at random. What is the probability that its number is {e}?",
                           "{nm} writes the numbers 1 through {N} on {N} identical slips and draws one at random. What is the probability that the number is {e}?"], dict(N=N, e=e_en, nm=en_person(rng)[0])) if en else
                 fmt(rng, ["把写有1～{N}的{N}张卡片打乱，从中任意抽取一张，抽到{e}的概率是多少？", "{nm}把1到{N}这{N}个数分别写在相同的纸条上，任意抽一张，抽到{e}的概率是多少？"], dict(N=N, e=e_zh, nm=zh_name(rng))))
        else:
            q = (fmt(rng, ["A spinner is divided into {N} equal sections numbered 1 to {N}. What is the probability that it lands on {e}?",
                           "A game spinner has {N} equal sectors labeled 1 through {N}. If it is spun once, what is the probability of landing on {e}?"], dict(N=N, e=e_en)) if en else
                 fmt(rng, ["一个转盘被平均分成{N}份，分别标有1～{N}。转动一次，指针指向{e}的概率是多少？", "把一个圆形转盘平均分成{N}个扇形区域，依次标上1到{N}，转动转盘一次，停在{e}上的可能性是多少？"], dict(N=N, e=e_zh)))
        if fav <= 10:
            lst = (", " if en else "、").join(map(str, favs))
            steps = [("Favorable numbers: %s (%d of %d)." if en else "符合条件的有：%s，共%d个，总数%d个。") % (lst, fav, N)]
        elif kind == "mult":
            steps = [("Multiples of %d up to %d: $\\lfloor %d/%d \\rfloor = %d$." if en else "1～%d中%d的倍数有 $\\lfloor %d/%d \\rfloor = %d$ 个。") % ((kk, N, N, kk, fav) if en else (N, kk, N, kk, fav))]
        elif kind == "gt":
            steps = [("Numbers from %d to %d: $%d - %d = %d$." if en else "从%d到%d共有 $%d - %d = %d$ 个。") % (m + 1, N, N, m, fav)]
        else:
            steps = [("There are %d favorable numbers out of %d." if en else "符合条件的数有%d个，总数%d个。") % (fav, N)]
        steps.append(("$P = \\frac{%d}{%d} = %s$." if en else "$P = \\frac{%d}{%d} = %s$。") % (fav, N, tex(p)) if p.denominator != N else ("$P = \\frac{%d}{%d}$." if en else "$P = \\frac{%d}{%d}$。") % (fav, N))
        wrong = [F(fav + 1, N), F(fav, N + 1), 1 - p, F(fav - 1, N) if fav > 1 else F(2, N)]
    else:
        kind = ch(rng, [("a prime number", "质数", [2, 3, 5]), ("a number greater than 4", "大于4的数", [5, 6]), ("an even number", "偶数", [2, 4, 6]),
                        ("a multiple of 3", "3的倍数", [3, 6]), ("a number less than 3", "小于3的数", [1, 2]), ("a factor of 6", "6的因数", [1, 2, 3, 6]),
                        ("a 6", "6点", [6]), ("a number other than 1", "不是1的点数", [2, 3, 4, 5, 6])])
        p = F(len(kind[2]), 6)
        q = (fmt(rng, ["A fair six-sided die is rolled once. What is the probability of rolling {e}?", "{nm} rolls a standard die. What is the probability of getting {e}?"], dict(e=kind[0], nm=en_person(rng)[0])) if en else
             fmt(rng, ["掷一枚质地均匀的骰子，掷出{e}的概率是多少？", "{nm}掷一次骰子，朝上的是{e}的可能性是多少？"], dict(e=kind[1], nm=zh_name(rng))))
        steps = [] if rng.random() < 0.6 else [("Favorable: %s, so $P = \\frac{%d}{6}$." if en else "符合条件的点数有 %s，$P = \\frac{%d}{6}$。") % ((", " if en else "、").join(map(str, kind[2])), len(kind[2]))]
        at, g = rat_gold(p)
        return mk("probability", "math_comp", lang, q, at, g, steps, diff="easy", kind="value", val=p, variant=v_)
    if p <= 0 or p >= 1:
        return None
    if rng.random() < 0.2:
        wr = ["$%s$" % tex(w) for w in wrong if 0 < w < 1 and w != p]
        chs, gi = make_mc(rng, "$%s$" % tex(p), wr)
        if chs:
            return mk("probability", "math_comp", lang, q, "mc", gi, steps, choices=chs, variant=v_ + "_mc")
    at, g = rat_gold(p)
    return mk("probability", "math_comp", lang, q, at, g, steps, kind="value", val=p, variant=v_)


# =============================================================================================================== 31. Pythagorean theorem
TRIPLES = [(a, b, math.isqrt(a * a + b * b)) for a in range(3, 150) for b in range(a + 1, 150) if math.isqrt(a * a + b * b) ** 2 == a * a + b * b and a * a + b * b <= 150 * 150]


def g_pythag(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("hyp", "leg", "ladder", "walk", "radical", "diag", "isosceles"))
    if v_ == "radical":
        a, b = rng.randint(1, 30), rng.randint(1, 30)
        s = a * a + b * b
        if int(math.isqrt(s)) ** 2 == s:
            return None
        g = tex_sqrt(s)
        q = fmt(rng, ["A right triangle has legs of length {a} and {b}. What is the length of the hypotenuse?", "Find the hypotenuse of a right triangle whose legs are {a} and {b}."] if en else
                ["直角三角形的两条直角边分别是{a}和{b}，斜边长是多少？", "已知直角三角形两直角边长为{a}和{b}，求斜边的长。"], dict(a=a, b=b))
        steps = [("$c^2 = %d^2 + %d^2 = %d + %d = %d$." if en else "$c^2 = %d^2 + %d^2 = %d + %d = %d$。") % (a, b, a * a, b * b, s), ("$c = \\sqrt{%d} = %s$." if en else "$c = \\sqrt{%d} = %s$。") % (s, g)]
        if g == "\\sqrt{%d}" % s:
            steps[-1] = ("$c = \\sqrt{%d}$." if en else "$c = \\sqrt{%d}$。") % s
        return mk("pythag", "math_comp", lang, q, "math", g, steps, kind="value", val=math.sqrt(s), variant=v_)
    a, b, c = ch(rng, TRIPLES)
    if rng.random() < 0.5:
        a, b = b, a
    kw = dict(a=a, b=b, c=c, a2=a * a, b2=b * b, c2=c * c)
    U = ch(rng, ("cm", "m", "ft", "in")) if en else ch(rng, ("厘米", "米"))
    kw["u"] = U
    if v_ in ("hyp", "diag", "walk"):
        if v_ == "hyp":
            q = fmt(rng, ["The legs of a right triangle are {a} {u} and {b} {u}. How long is the hypotenuse?", "A right triangle has legs {a} {u} and {b} {u}. Find its hypotenuse."] if en else
                    ["一个直角三角形的两条直角边分别长{a}{u}和{b}{u}，斜边长多少{u}？"], kw)
        elif v_ == "diag":
            q = fmt(rng, ["A rectangle is {a} {u} long and {b} {u} wide. How long is its diagonal?", "A rectangular screen measures {a} {u} by {b} {u}. What is the length of its diagonal?"] if en else
                    ["一个长方形长{a}{u}，宽{b}{u}，它的对角线长多少{u}？", "一块长方形屏幕长{a}{u}、宽{b}{u}，对角线长多少{u}？"], kw)
        else:
            if en:
                kw["u"] = U = ch(rng, ("m", "km", "blocks"))
            else:
                kw["u"] = U = ch(rng, ("米", "千米"))
            q = fmt(rng, ["{nm} walks {a} {u} east and then {b} {u} north. How far is {nm} from the starting point in a straight line?"] if en else
                    ["{nm}从家出发，先向东走了{a}{u}，又向北走了{b}{u}，这时{nm}离家的直线距离是多少{u}？"], dict(kw, nm=en_person(rng)[0] if en else zh_name(rng)))
        steps = [("$%d^2 + %d^2 = %d + %d = %d$." if en else "$%d^2 + %d^2 = %d + %d = %d$。") % (a, b, a * a, b * b, c * c), ("$\\sqrt{%d} = %d$." if en else "$\\sqrt{%d} = %d$。") % (c * c, c)]
        ans = c
        wrong = [a + b, c + 1, c * c, abs(a - b) if a != b else c - 2]
    elif v_ in ("leg", "ladder"):
        if v_ == "leg":
            q = fmt(rng, ["A right triangle has hypotenuse {c} {u} and one leg {a} {u}. How long is the other leg?"] if en else ["直角三角形的斜边长{c}{u}，一条直角边长{a}{u}，另一条直角边长多少{u}？"], kw)
        else:
            if U not in ("m", "ft", "米"):
                U = kw["u"] = "m" if en else "米"
            if c > 30:
                return None
            q = fmt(rng, ["A {c} {u} ladder leans against a wall with its foot {a} {u} from the wall. How high up the wall does it reach?",
                          "The foot of a {c}-{u} ladder stands {a} {u} from a vertical wall. At what height does the top touch the wall?"] if en else
                    ["一架长{c}{u}的梯子斜靠在墙上，梯子底端离墙{a}{u}，梯子顶端离地面多高？"], kw)
        steps = [("$%d^2 - %d^2 = %d - %d = %d$." if en else "$%d^2 - %d^2 = %d - %d = %d$。") % (c, a, c * c, a * a, b * b), ("$\\sqrt{%d} = %d$." if en else "$\\sqrt{%d} = %d$。") % (b * b, b)]
        ans = b
        wrong = [c - a, b + 1, c + a, b * b]
    else:
        if a % 2:
            return None
        half = a // 2
        hh = b
        cc = c
        base = 2 * a
        # isosceles triangle with base 2a, equal sides c, height b
        kw.update(base=2 * a, c=c, a=a)
        q = fmt(rng, ["An isosceles triangle has two equal sides of {c} {u} and a base of {base} {u}. What is its height to the base?"] if en else
                ["等腰三角形的两腰长都是{c}{u}，底边长{base}{u}，底边上的高是多少{u}？"], kw)
        steps = [("The height bisects the base: half is $%d$." if en else "底边上的高平分底边，一半是 $%d$。") % a,
                 ("$\\sqrt{%d^2 - %d^2} = \\sqrt{%d} = %d$." if en else "$\\sqrt{%d^2 - %d^2} = \\sqrt{%d} = %d$。") % (c, a, b * b, b)]
        ans = b
        wrong = [c - a, b + 1, int(math.isqrt(c * c - 4 * a * a)) if c * c > 4 * a * a else c + a, 2 * b]
    unit = {"厘米": "厘米", "米": "米", "千米": "千米"}.get(U, U)
    if rng.random() < 0.2:
        chs, gi = make_mc(rng, str(ans), [str(w) for w in wrong if w > 0])
        if chs:
            return mk("pythag", "math_grade", lang, q, "mc", gi, steps, choices=chs, variant=v_ + "_mc")
    return mk("pythag", "math_grade" if v_ in ("ladder", "walk", "diag") else "math_comp", lang, q, "num", str(ans), steps, unit=unit, variant=v_)


# =============================================================================================================== 32. polygon angles
POLY_EN = {3: "triangle", 4: "quadrilateral", 5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon", 9: "nonagon", 10: "decagon", 12: "dodecagon"}
POLY_ZH = {3: "三角形", 4: "四边形", 5: "五边形", 6: "六边形", 7: "七边形", 8: "八边形", 9: "九边形", 10: "十边形", 12: "十二边形"}


def g_polygon(rng, lang):
    en = lang == "en"
    v_ = rng.choices(("sum", "each", "ext", "sides", "diag", "tri", "quad", "iso"), (0.6, 0.5, 0.4, 0.4, 0.6, 2.5, 2.5, 0.5))[0]
    n = rng.randint(5, 40) if v_ in ("sum", "diag") else ch(rng, (5, 6, 8, 9, 10, 12, 15, 18, 20, 24, 30, 36, 40, 45, 60, 72))
    pname = (POLY_EN.get(n) or "%d-sided polygon" % n) if en else (POLY_ZH.get(n) or "%d边形" % n)
    an = "an" if pname[0] in "aeiouAEIOU" or pname.startswith("8") or pname.startswith("11") or pname.startswith("18") else "a"
    kw = dict(n=n, p=pname, an=an)
    unit = "degrees" if en else "度"
    if v_ == "sum":
        ans = (n - 2) * 180
        q = fmt(rng, ["What is the sum of the interior angles of {an} {p}?", "Find the total of the interior angles of {an} {p}."] if en else ["{p}的内角和是多少度？", "求{p}的内角和。"], kw)
        steps = [("$(%d - 2) \\times 180^\\circ = %d^\\circ$." if en else "$(%d - 2) \\times 180^\\circ = %d^\\circ$。") % (n, ans)]
        wrong = [n * 180, (n - 1) * 180, (n - 3) * 180, 360]
    elif v_ == "each":
        if 360 % n:
            return None
        ans = (n - 2) * 180 // n
        q = fmt(rng, ["What is the measure of each interior angle of a regular {p}?", "Each interior angle of a regular {p} measures how many degrees?"] if en else ["正{p}的每个内角是多少度？", "求正{p}每个内角的度数。"], dict(kw, p=pname.replace("polygon", "polygon")))
        steps = [("Sum: $(%d - 2) \\times 180^\\circ = %d^\\circ$." if en else "内角和：$(%d - 2) \\times 180^\\circ = %d^\\circ$。") % (n, (n - 2) * 180),
                 ("Each: $%d^\\circ \\div %d = %d^\\circ$." if en else "每个内角：$%d^\\circ \\div %d = %d^\\circ$。") % ((n - 2) * 180, n, ans)]
        wrong = [360 // n, 180 - ans + 10, (n - 2) * 180, ans + 10]
    elif v_ == "ext":
        if 360 % n:
            return None
        ans = 360 // n
        q = fmt(rng, ["What is the measure of each exterior angle of a regular {p}?"] if en else ["正{p}的每个外角是多少度？"], kw)
        steps = [("$360^\\circ \\div %d = %d^\\circ$." if en else "$360^\\circ \\div %d = %d^\\circ$。") % (n, ans)]
        wrong = [180 - ans, ans * 2, (n - 2) * 180 // n if (n - 2) * 180 % n == 0 else ans + 5, ans + 10]
    elif v_ == "sides":
        if 360 % n:
            return None
        ang = (n - 2) * 180 // n
        ans = n
        unit = None
        q = fmt(rng, ["Each interior angle of a regular polygon is {a}°. How many sides does it have?", "A regular polygon has interior angles of {a} degrees. Find the number of sides."] if en else
                ["一个正多边形的每个内角都是{a}°，它是几边形？", "正多边形每个内角为{a}度，求它的边数。"], dict(a=ang))
        steps = [("Each exterior angle: $180^\\circ - %d^\\circ = %d^\\circ$." if en else "每个外角：$180^\\circ - %d^\\circ = %d^\\circ$。") % (ang, 180 - ang),
                 ("Sides: $360 \\div %d = %d$." if en else "边数：$360 \\div %d = %d$。") % (180 - ang, n)]
        wrong = [n + 1, n - 1, n + 2, 2 * n]
    elif v_ == "diag":
        ans = n * (n - 3) // 2
        unit = None
        q = fmt(rng, ["How many diagonals does {an} {p} have?", "Find the number of diagonals of a convex {p}."] if en else ["{p}一共有多少条对角线？", "凸{p}有几条对角线？"], kw)
        steps = [("$\\frac{%d \\times (%d - 3)}{2} = %d$." if en else "$%d \\times (%d - 3) \\div 2 = %d$。") % (n, n, ans)]
        wrong = [n * (n - 3), n * (n - 1) // 2, ans + n, n - 3]
    elif v_ == "tri":
        a, b = rng.randint(15, 120), rng.randint(15, 120)
        if a + b >= 175:
            return None
        ans = 180 - a - b
        q = fmt(rng, ["Two angles of a triangle measure {a}° and {b}°. What is the third angle?", "In triangle ABC, ∠A = {a}° and ∠B = {b}°. Find ∠C."] if en else
                ["三角形的两个内角分别是{a}°和{b}°，第三个内角是多少度？", "在三角形ABC中，∠A = {a}°，∠B = {b}°，求∠C的度数。"], dict(a=a, b=b))
        steps = [] if rng.random() < 0.4 else [("$180^\\circ - %d^\\circ - %d^\\circ = %d^\\circ$." if en else "$180^\\circ - %d^\\circ - %d^\\circ = %d^\\circ$。") % (a, b, ans)]
        if not steps:
            return mk("polygon", "math_grade", lang, q, "num", str(ans), steps, diff="easy", unit=unit, variant=v_)
        wrong = [360 - a - b, a + b, 180 - a, ans + 10]
    elif v_ == "quad":
        a, b, c = rng.randint(40, 150), rng.randint(40, 150), rng.randint(40, 150)
        ans = 360 - a - b - c
        if not 20 <= ans <= 170:
            return None
        q = fmt(rng, ["Three angles of a quadrilateral are {a}°, {b}° and {c}°. What is the fourth angle?"] if en else ["四边形的三个内角分别是{a}°、{b}°和{c}°，第四个内角是多少度？"], dict(a=a, b=b, c=c))
        steps = [("$360^\\circ - %d^\\circ - %d^\\circ - %d^\\circ = %d^\\circ$." if en else "$360^\\circ - %d^\\circ - %d^\\circ - %d^\\circ = %d^\\circ$。") % (a, b, c, ans)]
        wrong = [180 - a - b - c if 180 - a - b - c > 0 else ans + 20, ans + 10, ans - 10, 540 - a - b - c]
    else:
        top = rng.randrange(20, 160, 2)
        ans = (180 - top) // 2
        q = fmt(rng, ["The vertex angle of an isosceles triangle is {t}°. What is each base angle?"] if en else ["等腰三角形的顶角是{t}°，它的一个底角是多少度？"], dict(t=top))
        steps = [("$(180^\\circ - %d^\\circ) \\div 2 = %d^\\circ$." if en else "$(180^\\circ - %d^\\circ) \\div 2 = %d^\\circ$。") % (top, ans)]
        wrong = [180 - top, 180 - 2 * top if 180 - 2 * top > 0 else ans + 15, top, ans + 10]
    if rng.random() < 0.2:
        chs, gi = make_mc(rng, str(ans) + ("°" if unit else ""), [str(w) + ("°" if unit else "") for w in wrong if w > 0])
        if chs:
            return mk("polygon", "math_comp", lang, q, "mc", gi, steps, choices=chs, variant=v_ + "_mc")
    return mk("polygon", "math_grade" if v_ in ("tri", "quad", "iso") else "math_comp", lang, q, "num", str(ans), steps, unit=unit, variant=v_)


# =============================================================================================================== 33. circles
def g_circle(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("area", "circ", "area_from_c", "sector", "arc", "annulus", "approx", "approx", "easy"))
    r = rng.randint(1, 60)
    use_d = rng.random() < 0.35
    d = 2 * r
    U = ch(rng, ("cm", "m", "in")) if en else ch(rng, ("厘米", "米", "分米"))
    giv_en = ("diameter %d %s" % (d, U)) if use_d else ("radius %d %s" % (r, U))
    giv_zh = ("直径是%d%s" % (d, U)) if use_d else ("半径是%d%s" % (r, U))
    pre_step = (("Radius: $%d \\div 2 = %d$." if en else "半径：$%d \\div 2 = %d$。") % (d, r)) if use_d else None
    if v_ == "easy":
        ask_area = rng.random() < 0.5
        coef = r * r if ask_area else 2 * r
        q = (("What is the %s of a circle with %s? Express the answer in terms of $\\pi$." % ("area" if ask_area else "circumference", giv_en)) if en else
             ("一个圆的%s，它的%s是多少？（用 $\\pi$ 表示）" % (giv_zh, "面积" if ask_area else "周长")))
        return mk("circle", "math_comp", lang, q, "math", tex_pi(coef), [], diff="easy", kind="value", val=coef * math.pi, variant=v_)
    if v_ in ("area", "circ"):
        ask_area = v_ == "area"
        coef = r * r if ask_area else 2 * r
        if en:
            q = fmt(rng, ["Find the {w} of a circle with {g}, in terms of $\\pi$.", "A circular {obj} has {g}. What is its {w}, in terms of $\\pi$?"],
                    dict(w="area" if ask_area else "circumference", g=giv_en, obj=ch(rng, ["garden", "rug", "pond", "table top", "clock face"])))
        else:
            q = fmt(rng, ["一个圆形{obj}的{g}，它的{w}是多少？（结果用 $\\pi$ 表示）", "已知圆的{g}，求圆的{w}（用含 $\\pi$ 的式子表示）。"],
                    dict(w="面积" if ask_area else "周长", g=giv_zh, obj=ch(rng, ["花坛", "水池", "桌面", "钟面", "草坪"])))
        steps = [pre_step] if pre_step else []
        steps.append(("$A = \\pi r^2 = \\pi \\times %d^2 = %s$." if ask_area else "$C = 2\\pi r = 2\\pi \\times %d = %s$.") % (r, tex_pi(coef)) if en else
                     ("$S = \\pi r^2 = \\pi \\times %d^2 = %s$。" if ask_area else "$C = 2\\pi r = 2\\pi \\times %d = %s$。") % (r, tex_pi(coef)))
        if rng.random() < 0.2:
            wr = ["$%s$" % tex_pi(x) for x in ((2 * r if ask_area else r * r), (4 * r * r if ask_area else r), (r * r + 1 if ask_area else 2 * r + 2), (d * d if ask_area else 4 * r))]
            chs, gi = make_mc(rng, "$%s$" % tex_pi(coef), wr)
            if chs:
                return mk("circle", "math_comp", lang, q, "mc", gi, steps, choices=chs, variant=v_ + "_mc")
        return mk("circle", "math_comp", lang, q, "math", tex_pi(coef), steps, kind="value", val=coef * math.pi, variant=v_)
    if v_ == "area_from_c":
        C = 2 * r
        q = (("A circle has circumference $%s$ %s. What is its area, in terms of $\\pi$?" % (tex_pi(C), U)) if en else
             ("一个圆的周长是 $%s$ %s，它的面积是多少？（用 $\\pi$ 表示）" % (tex_pi(C), U)))
        steps = [("$2\\pi r = %s$, so $r = %d$." if en else "由 $2\\pi r = %s$ 得 $r = %d$。") % (tex_pi(C), r), ("$A = \\pi \\times %d^2 = %s$." if en else "$S = \\pi \\times %d^2 = %s$。") % (r, tex_pi(r * r))]
        return mk("circle", "math_comp", lang, q, "math", tex_pi(r * r), steps, kind="value", val=r * r * math.pi, variant=v_)
    if v_ in ("sector", "arc"):
        th = ch(rng, (30, 45, 60, 72, 90, 120, 135, 150, 180, 240, 270))
        f = F(th, 360)
        coef = f * r * r if v_ == "sector" else f * 2 * r
        if coef.denominator > 12:
            return None
        if en:
            q = ("A sector of a circle with radius %d has a central angle of %d°. What is its %s, in terms of $\\pi$?" % (r, th, "area" if v_ == "sector" else "arc length"))
            steps = [("Fraction of the circle: $\\frac{%d}{360} = %s$." % (th, tex(f))),
                     ("$%s \\times \\pi \\times %d^2 = %s$." % (tex(f), r, tex_pi(coef))) if v_ == "sector" else ("$%s \\times 2\\pi \\times %d = %s$." % (tex(f), r, tex_pi(coef)))]
        else:
            q = ("一个扇形所在圆的半径是%d，圆心角是%d°，这个扇形的%s是多少？（用 $\\pi$ 表示）" % (r, th, "面积" if v_ == "sector" else "弧长"))
            steps = [("扇形占整个圆的 $\\frac{%d}{360} = %s$。" % (th, tex(f))),
                     ("$%s \\times \\pi \\times %d^2 = %s$。" % (tex(f), r, tex_pi(coef))) if v_ == "sector" else ("$%s \\times 2\\pi \\times %d = %s$。" % (tex(f), r, tex_pi(coef)))]
        return mk("circle", "math_comp", lang, q, "math", tex_pi(coef), steps, kind="value", val=float(coef) * math.pi, variant=v_)
    if v_ == "annulus":
        R = r + rng.randint(1, 10)
        coef = R * R - r * r
        q = (("A circular path lies between two concentric circles of radii %d %s and %d %s. What is the area of the path, in terms of $\\pi$?" % (r, U, R, U)) if en else
             ("一个环形的外圆半径是%d%s，内圆半径是%d%s，环形的面积是多少？（用 $\\pi$ 表示）" % (R, U, r, U)))
        steps = [("$\\pi(%d^2 - %d^2) = \\pi(%d - %d) = %s$." if en else "$\\pi(%d^2 - %d^2) = \\pi(%d - %d) = %s$。") % (R, r, R * R, r * r, tex_pi(coef))]
        return mk("circle", "math_comp", lang, q, "math", tex_pi(coef), steps, kind="value", val=coef * math.pi, variant=v_)
    # pi ~ 3.14
    ask_area = rng.random() < 0.5
    val = F(314, 100) * (r * r if ask_area else 2 * r)
    unit = (U + "^2" if ask_area else U) if en else (("平方" + U) if ask_area else U)
    if en:
        q = fmt(rng, ["Using π ≈ 3.14, find the {w} of a circle with {g}.", "A circular {obj} has {g}. Taking π as 3.14, what is its {w}?"],
                dict(w="area" if ask_area else "circumference", g=giv_en, obj=ch(rng, ["flower bed", "fountain", "trampoline", "pizza", "mirror"])))
    else:
        q = fmt(rng, ["一个圆形{obj}的{g}，它的{w}是多少{u}？（π取3.14）", "{obj}是圆形的，{g}，求它的{w}。（π取3.14）"],
                dict(w="面积" if ask_area else "周长", g=giv_zh, obj=ch(rng, ["花坛", "水池", "桌面", "广场", "蹦床"]), u=unit))
        if q.startswith("花坛是") or q.startswith("水池是"):
            pass
    steps = [pre_step] if pre_step else []
    if ask_area:
        steps.append(("$3.14 \\times %d^2 = 3.14 \\times %d = %s$" % (r, r * r, num(val))) + ("." if en else "（%s）。" % unit))
    else:
        steps.append(("$2 \\times 3.14 \\times %d = %s$" % (r, num(val))) + ("." if en else "（%s）。" % unit))
    return mk("circle", "math_grade", lang, q, "num", num(val), steps, unit=unit, variant="approx")


# =============================================================================================================== 34. coordinate geometry
def g_coord(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("dist", "dist", "mid", "slope", "line", "area", "easy"))

    def pt():
        return rng.randint(-10, 10), rng.randint(-10, 10)
    (x1, y1), (x2, y2) = pt(), pt()
    if (x1, y1) == (x2, y2):
        return None
    A, B = "A(%d, %d)" % (x1, y1), "B(%d, %d)" % (x2, y2)
    kw = dict(A="$" + A + "$", B="$" + B + "$")
    dx, dy = x2 - x1, y2 - y1
    if v_ == "easy":
        if rng.random() < 0.5:
            x2 = x1
        else:
            y2 = y1
        if (x1, y1) == (x2, y2):
            return None
        B = "B(%d, %d)" % (x2, y2)
        kw["B"] = "$" + B + "$"
        ans = abs(x2 - x1) + abs(y2 - y1)
        q = fmt(rng, ["What is the distance between {A} and {B}?", "Find the length of segment AB for {A} and {B}."] if en else ["点{A}与点{B}之间的距离是多少？", "求点{A}和{B}之间的距离。"], kw)
        return mk("coord", "math_comp", lang, q, "num", str(ans), [], diff="easy", variant=v_)
    if v_ == "dist":
        s = dx * dx + dy * dy
        g = tex_sqrt(s)
        q = fmt(rng, ["What is the distance between the points {A} and {B}?", "Find the length of the segment joining {A} and {B}."] if en else
                ["在平面直角坐标系中，点{A}和点{B}之间的距离是多少？", "求点{A}与点{B}的距离。"], kw)
        steps = [("$AB = \\sqrt{(%d - %s)^2 + (%d - %s)^2} = \\sqrt{%d + %d} = \\sqrt{%d}$." if en else "$AB = \\sqrt{(%d - %s)^2 + (%d - %s)^2} = \\sqrt{%d + %d} = \\sqrt{%d}$。") %
                 (x2, pn(x1), y2, pn(y1), dx * dx, dy * dy, s)]
        if g != "\\sqrt{%d}" % s:
            steps.append(("$\\sqrt{%d} = %s$." if en else "$\\sqrt{%d} = %s$。") % (s, g))
        at = "num" if g.isdigit() else "math"
        return mk("coord", "math_comp", lang, q, at, g, steps, kind="value", val=math.sqrt(s), variant=v_)
    if v_ == "mid":
        mx, my = F(x1 + x2, 2), F(y1 + y2, 2)
        g = "(%s,%s)" % (tex(mx), tex(my))
        q = fmt(rng, ["What is the midpoint of the segment with endpoints {A} and {B}?", "Find the midpoint of AB, where {A} and {B}."] if en else ["求线段AB的中点坐标，其中{A}，{B}。", "已知{A}、{B}，线段AB的中点坐标是什么？"], kw)
        steps = [("$\\left(\\frac{%d + %s}{2}, \\frac{%d + %s}{2}\\right) = (%s, %s)$." if en else "中点：$\\left(\\frac{%d + %s}{2}, \\frac{%d + %s}{2}\\right) = (%s, %s)$。") %
                 (x1, pn(x2), y1, pn(y2), tex(mx), tex(my))]
        return mk("coord", "math_comp", lang, q, "math", g, steps, kind="tuple", val=[mx, my], variant=v_)
    if dx == 0:
        return None
    m = F(dy, dx)
    if v_ == "slope":
        q = fmt(rng, ["What is the slope of the line through {A} and {B}?", "Find the slope of line AB, where {A} and {B}."] if en else ["经过点{A}和{B}的直线的斜率是多少？", "求直线AB的斜率，其中{A}，{B}。"], kw)
        steps = [("$m = \\frac{%d - %s}{%d - %s} = \\frac{%d}{%d} = %s$." if en else "$k = \\frac{%d - %s}{%d - %s} = \\frac{%d}{%d} = %s$。") % (y2, pn(y1), x2, pn(x1), dy, dx, tex(m))]
        at, g = rat_gold(m)
        return mk("coord", "math_comp", lang, q, at, g, steps, kind="value", val=m, variant=v_)
    if v_ == "line":
        b = y1 - m * x1
        if m.denominator > 6:
            return None
        rhs = lin(m, b, "x") if m != 0 else tex(b)
        g = "y=" + rhs.replace(" ", "")
        q = fmt(rng, ["Find the equation of the line through {A} and {B} in the form $y = mx + b$.", "Write the equation of the line passing through {A} and {B} in slope-intercept form."] if en else
                ["求经过点{A}和{B}的直线的解析式（写成 $y = kx + b$ 的形式）。", "已知直线经过{A}、{B}两点，求这条直线的函数解析式。"], kw)
        steps = [("Slope: $\\frac{%d}{%d} = %s$." if en else "斜率 $k = \\frac{%d}{%d} = %s$。") % (dy, dx, tex(m)),
                 ("Intercept: $b = %d - %s \\cdot %s = %s$." if en else "截距 $b = %d - %s \\times %s = %s$。") % (y1, texp(m), texp(x1), tex(b))]
        return mk("coord", "math_comp", lang, q, "math", g, steps, kind="line", val=[m, b], variant=v_)
    x3, y3 = pt()
    ar2 = abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if ar2 == 0:
        return None
    area = F(ar2, 2)
    C = "C(%d, %d)" % (x3, y3)
    kw["C"] = "$" + C + "$"
    q = fmt(rng, ["What is the area of the triangle with vertices {A}, {B} and {C}?", "Find the area of triangle ABC with {A}, {B}, {C}."] if en else ["求以{A}、{B}、{C}为顶点的三角形的面积。", "三角形ABC的顶点为{A}、{B}、{C}，它的面积是多少？"], kw)
    steps = [("Shoelace: $\\frac{1}{2}\\left|%d(%d - %s) + %d(%d - %s) + %d(%d - %s)\\right| = \\frac{%d}{2} = %s$." if en else
              "$S = \\frac{1}{2}\\left|%d(%d - %s) + %d(%d - %s) + %d(%d - %s)\\right| = \\frac{%d}{2} = %s$。") %
             (x1, y2, pn(y3), x2, y3, pn(y1), x3, y1, pn(y2), ar2, num(area))]
    return mk("coord", "math_comp", lang, q, "num", num(area), steps, diff="hard", variant=v_)


# =============================================================================================================== 35. statistics
EN_STAT_CTX = [("the points scored by a basketball team in {n} games", 40, 110), ("the minutes {nm} practiced piano on {n} days", 10, 90),
               ("the number of emails {nm} received on {n} days", 3, 60), ("the ages of {n} players on a soccer team", 9, 18),
               ("the daily rainfall in millimeters over {n} days", 0, 40), ("the shoe sizes of {n} students", 4, 12), ("{n} quiz scores", 50, 100)]
ZH_STAT_CTX = [("某小组{n}名同学一分钟跳绳的个数", 80, 200), ("一周中{n}天每天的最低气温（单位：℃）", -8, 20), ("{n}名同学的身高（单位：厘米）", 130, 175),
               ("某班{n}名同学的数学成绩", 50, 100), ("{nm}{n}天每天的阅读时间（单位：分钟）", 10, 90)]


def g_stats(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("mean", "median", "median", "mode", "range"))
    n = rng.randint(5, 10)
    ctx, lo, hi = ch(rng, EN_STAT_CTX if en else ZH_STAT_CTX)
    vals = [rng.randint(lo, hi) for _ in range(n)]
    if v_ == "mode":
        vals[rng.randrange(n)] = vals[0]
        vals[rng.randrange(n)] = vals[0]
    s = sorted(vals)
    cnts = {}
    for x in vals:
        cnts[x] = cnts.get(x, 0) + 1
    mx = max(cnts.values())
    modes = [x for x, c in cnts.items() if c == mx]
    mean = F(sum(vals), n)
    med = F(s[n // 2]) if n % 2 else F(s[n // 2 - 1] + s[n // 2], 2)
    rngv = s[-1] - s[0]
    if v_ == "mean" and not is_dec(mean, 1):
        return None
    if v_ == "mode" and (len(modes) != 1 or mx < 2):
        return None
    if rngv == 0:
        return None
    nm = en_person(rng)[0] if en else zh_name(rng)
    data = (", " if en else "、").join(map(str, vals))
    sd = (", " if en else "、").join(map(str, s))
    c = ctx.format(n=n, nm=nm)
    if en:
        stat = {"mean": "mean", "median": "median", "mode": "mode", "range": "range"}[v_]
        q = fmt(rng, ["The data below are {c}: {d}. What is the {s}?", "Here are {c}: {d}. Find the {s} of the data.", "Find the {s} of {c}: {d}."], dict(c=c, d=data, s=stat))
    else:
        stat = {"mean": "平均数", "median": "中位数", "mode": "众数", "range": "极差"}[v_]
        q = fmt(rng, ["{c}分别是：{d}。这组数据的{s}是多少？", "下面是{c}：{d}。求这组数据的{s}。"], dict(c=c, d=data, s=stat))
    if v_ == "mean":
        ans = mean
        steps = [("Sum: %s = %d." if en else "总和：%s = %d。") % (" + ".join(map(str, vals)), sum(vals)), ("Mean: %d ÷ %d = %s." if en else "平均数：%d ÷ %d = %s。") % (sum(vals), n, num(mean))]
        wrong = [med, F(sum(vals), n + 1), F(rngv), mean + 1]
    elif v_ == "median":
        ans = med
        steps = [("Sorted: %s." if en else "从小到大排列：%s。") % sd]
        if n % 2:
            steps.append(("The middle (%s) value is %d." if en else "中间的第%d个数是%d。") % ((ORD_EN.get(n // 2 + 1, "middle"), s[n // 2]) if en else (n // 2 + 1, s[n // 2])))
        else:
            steps.append(("Middle two values: (%d + %d) ÷ 2 = %s." if en else "中间两个数的平均数：(%d + %d) ÷ 2 = %s。") % (s[n // 2 - 1], s[n // 2], num(med)))
        wrong = [F(vals[n // 2]), mean if is_dec(mean, 2) else mean.numerator // mean.denominator, F(s[n // 2 - 1]), F(s[n // 2] + 1) if n % 2 else F(s[n // 2])]
    elif v_ == "mode":
        ans = F(modes[0])
        steps = [("%d appears %d times, more than any other value." if en else "%d出现了%d次，次数最多。") % (modes[0], mx)]
        wrong = [med, F(s[-1]), F(s[0]), F(rngv)]
    else:
        ans = F(rngv)
        steps = [("%d − %d = %d." if en else "最大值减最小值：%d − %d = %d。") % (s[-1], s[0], rngv)]
        wrong = [F(s[-1]), F(s[-1] + s[0]), med, F(rngv + 1)]
    if rng.random() < 0.2:
        ws = [num(w) for w in wrong if is_dec(F(w), 2)]
        chs, gi = make_mc(rng, num(ans), ws)
        if chs:
            return mk("stats", "math_grade", lang, q, "mc", gi, steps, choices=chs, variant=v_ + "_mc")
    return mk("stats", "math_grade", lang, q, "num", num(ans), steps, variant=v_)


# =============================================================================================================== 36. polynomial evaluation / derivative at a point
def g_poly(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("eval", "eval", "compose", "deriv", "deriv"))
    if v_ == "eval":
        deg = rng.randint(2, 3)
        cs = [rng.choice([i for i in range(-6, 7) if i]) ] + [rng.randint(-9, 9) for _ in range(deg)]
        a = rng.randint(-4, 4)
        terms = [(c, deg - i) for i, c in enumerate(cs) if c]
        vals = [c * a ** e for c, e in terms]
        ans = sum(vals)
        P = poly_tex(cs)
        q = fmt(rng, ["If $f(x) = {P}$, what is $f({a})$?", "Evaluate $f({a})$ for $f(x) = {P}$.", "Let $p(x) = {P}$. Find $p({a})$."] if en else
                ["已知 $f(x) = {P}$，求 $f({a})$ 的值。", "当 $x = {a}$ 时，求多项式 ${P}$ 的值。"], dict(P=P, a=a))
        parts = []
        for c, e in terms:
            parts.append("%s \\cdot %s^{%d}" % (texp(c), texp(a), e) if e > 1 else ("%s \\cdot %s" % (texp(c), texp(a)) if e == 1 else texp(c)))
        steps = [("$%s = %s = %d$" % (" + ".join(parts), " + ".join(texp(v) for v in vals), ans)) + ("." if en else "。")]
        return mk("poly", "math_comp", lang, q, "num", str(ans), steps, variant=v_)
    if v_ == "compose":
        a, b = rng.choice([2, 3, -2, 4, 5, -1]), rng.randint(-9, 9)
        p, qq = rng.choice([1, 2, -1]), rng.randint(-9, 9)
        x0 = rng.randint(-4, 4)
        g0 = p * x0 * x0 + qq
        ans = a * g0 + b
        Ff, G = lin(a, b), poly_tex([p, 0, qq])
        q = fmt(rng, ["Let $f(x) = {F}$ and $g(x) = {G}$. What is $f(g({x}))$?", "Given $f(x) = {F}$ and $g(x) = {G}$, compute $f(g({x}))$."] if en else
                ["已知 $f(x) = {F}$，$g(x) = {G}$，求 $f(g({x}))$ 的值。", "设 $f(x) = {F}$，$g(x) = {G}$，则 $f(g({x}))$ 等于多少？"], dict(F=Ff, G=G, x=x0))
        steps = [("$g(%d) = %s = %d$." if en else "$g(%d) = %s = %d$。") % (x0, "%s \\cdot %s^2 + %s" % (texp(p), texp(x0), texp(qq)) if qq else "%s \\cdot %s^2" % (texp(p), texp(x0)), g0),
                 ("$f(%d) = %s \\cdot %s + %s = %d$." if en else "$f(%d) = %s \\times %s + %s = %d$。") % (g0, texp(a), texp(g0), texp(b), ans)]
        return mk("poly", "math_comp", lang, q, "num", str(ans), steps, variant=v_)
    deg = rng.randint(2, 4)
    cs = [rng.choice([i for i in range(-5, 6) if i])] + [rng.randint(-8, 8) for _ in range(deg)]
    a = rng.randint(-3, 3)
    dcs = [c * (deg - i) for i, c in enumerate(cs[:-1])]
    dd = len(dcs) - 1
    terms = [(c, dd - i) for i, c in enumerate(dcs) if c]
    vals = [c * a ** e for c, e in terms]
    ans = sum(vals)
    P, D = poly_tex(cs), poly_tex(dcs)
    q = fmt(rng, ["Let $f(x) = {P}$. What is $f'({a})$?", "Find the derivative of $f(x) = {P}$ at $x = {a}$."] if en else
            ["已知 $f(x) = {P}$，求导数值 $f'({a})$。", "求函数 $f(x) = {P}$ 在 $x = {a}$ 处的导数值。"], dict(P=P, a=a))
    parts = []
    for c, e in terms:
        parts.append("%s \\cdot %s^{%d}" % (texp(c), texp(a), e) if e > 1 else ("%s \\cdot %s" % (texp(c), texp(a)) if e == 1 else texp(c)))
    steps = [("$f'(x) = %s$." if en else "$f'(x) = %s$。") % D, ("$f'(%d) = %s = %d$." if en else "$f'(%d) = %s = %d$。") % (a, " + ".join(parts), ans)]
    return mk("poly", "math_comp", lang, q, "num", str(ans), steps, diff="hard" if deg > 2 else "medium", variant=v_)


# =============================================================================================================== 37. determinants
def g_det(rng, lang):
    en = lang == "en"
    if rng.random() < 0.55:
        a, b, c, d = [rng.randint(-9, 9) for _ in range(4)]
        det = a * d - b * c
        M = "\\begin{vmatrix} %d & %d \\\\ %d & %d \\end{vmatrix}" % (a, b, c, d)
        Mp = "\\begin{pmatrix} %d & %d \\\\ %d & %d \\end{pmatrix}" % (a, b, c, d)
        steps = [("$%s \\cdot %s - %s \\cdot %s = %d - %s = %d$" % (texp(a), texp(d), texp(b), texp(c), a * d, texp(b * c), det)) + ("." if en else "。")]
        diff = "medium"
    else:
        m = [[rng.randint(-5, 5) for _ in range(3)] for _ in range(3)]
        (a, b, c), (d, e, f), (g, h, i) = m
        m1, m2, m3 = e * i - f * h, d * i - f * g, d * h - e * g
        det = a * m1 - b * m2 + c * m3
        M = "\\begin{vmatrix} %s \\end{vmatrix}" % " \\\\ ".join(" & ".join(map(str, r)) for r in m)
        Mp = "\\begin{pmatrix} %s \\end{pmatrix}" % " \\\\ ".join(" & ".join(map(str, r)) for r in m)
        steps = [("Expand along the first row: $%s(%s) - %s(%s) + %s(%s)$." if en else "按第一行展开：$%s(%s) - %s(%s) + %s(%s)$。") %
                 (texp(a), "%s \\cdot %s - %s \\cdot %s" % (texp(e), texp(i), texp(f), texp(h)), texp(b), "%s \\cdot %s - %s \\cdot %s" % (texp(d), texp(i), texp(f), texp(g)),
                  texp(c), "%s \\cdot %s - %s \\cdot %s" % (texp(d), texp(h), texp(e), texp(g))),
                 ("Minors: $%d$, $%d$, $%d$." if en else "三个余子式依次为 $%d$、$%d$、$%d$。") % (m1, m2, m3),
                 ("$%s \\cdot %s - %s \\cdot %s + %s \\cdot %s = %d$" % (texp(a), texp(m1), texp(b), texp(m2), texp(c), texp(m3), det)) + ("." if en else "。")]
        diff = "hard"
    if rng.random() < 0.5:
        q = fmt(rng, ["Compute the determinant ${M}$.", "Evaluate ${M}$."] if en else ["计算行列式 ${M}$。", "求行列式 ${M}$ 的值。"], dict(M=M))
    else:
        q = fmt(rng, ["What is the determinant of the matrix ${M}$?", "Find $\\det A$ for $A = {M}$."] if en else ["求矩阵 $A = {M}$ 的行列式。", "矩阵 ${M}$ 的行列式等于多少？"], dict(M=Mp))
    return mk("det", "math_comp", lang, q, "num", str(det), steps, diff=diff)


# =============================================================================================================== 38. percent-change chains
def g_pct_chain(rng, lang):
    en = lang == "en"
    v_ = ch(rng, ("updown", "two_disc", "compound", "reverse_up", "overall"))
    p = rng.randrange(5, 65, 5) if rng.random() < 0.7 else rng.randint(2, 60)
    qd = rng.randrange(5, 65, 5) if rng.random() < 0.7 else rng.randint(2, 60)
    if v_ in ("updown", "overall"):
        V = rng.randrange(20, 2000, ch(rng, (4, 10, 20, 100)))
        mid = F(V * (100 + p), 100)
        fin = mid * (100 - qd) / 100
        chg = F((100 + p) * (100 - qd), 100) - 100
        if v_ == "updown":
            if not is_dec(fin, 2):
                return None
            fm = money_fmt(lang, [V, mid, fin])
            kw = dict(V=fm(V), p=p, q=qd, M=fm(mid), Fn=fm(fin))
            if en:
                q = fmt(rng, ["A {thing} priced at {V} is marked up {p}%, then the new price is cut by {q}%. What is the final price?",
                              "The price of a {thing} rises {p}% from {V} and later falls {q}%. What does it cost after both changes?"], dict(kw, thing=ch(rng, EN_THINGS)))
                steps = [("After the increase: %s × %d%% = %s." % (kw["V"], 100 + p, kw["M"])), ("After the cut: %s × %d%% = %s." % (kw["M"], 100 - qd, kw["Fn"]))]
            else:
                q = fmt(rng, ["一件商品原价{V}元，先提价{p}%，再降价{q}%，现价是多少元？", "某商品的价格是{V}元，涨价{p}%后又降价{q}%，最后的价格是多少元？"], kw)
                steps = ["提价后：%s × %d%% = %s（元）。" % (kw["V"], 100 + p, kw["M"]), "降价后：%s × %d%% = %s（元）。" % (kw["M"], 100 - qd, kw["Fn"])]
            return mk("pct_chain", "math_comp", lang, q, "num", num(fin), steps, unit="dollars" if en else "元", variant=v_)
        if not is_dec(chg, 2):
            return None
        kw = dict(p=p, q=qd, a=num(F(100 + p, 100)), b=num(F(100 - qd, 100)), r=num(F((100 + p) * (100 - qd), 10000)), c=num(chg))
        if en:
            q = fmt(rng, ["A stock rises {p}% one day and falls {q}% the next. What is the overall percent change? (Use a negative number for a decrease.)".replace(" (Use a negative number for a decrease.)", ""),
                          "A town's population grows by {p}% and then shrinks by {q}%. By what percent has it changed overall, relative to the start?"], kw)
            steps = ["Multiplier: %s × %s = %s." % (kw["a"], kw["b"], kw["r"]), "Change: (%s − 1) × 100%% = %s%%." % (kw["r"], kw["c"])]
        else:
            q = fmt(rng, ["某商品先涨价{p}%，后降价{q}%，现价比原价变化了百分之几？（增加记为正，减少记为负）", "一个数先增加{p}%，再减少{q}%，结果比原数变化了百分之几？（增加为正，减少为负）"], kw)
            steps = ["现价是原价的 %s × %s = %s。" % (kw["a"], kw["b"], kw["r"]), "变化：(%s − 1) × 100%% = %s%%。" % (kw["r"], kw["c"])]
        return mk("pct_chain", "math_comp", lang, q, "num", num(chg), steps, unit="%", variant=v_)
    if v_ == "two_disc":
        keep = F((100 - p) * (100 - qd), 10000)
        off = (1 - keep) * 100
        kw = dict(p=p, q=qd, a=num(F(100 - p, 100)), b=num(F(100 - qd, 100)), k=num(keep), o=num(off))
        if en:
            q = fmt(rng, ["A store takes {p}% off an item, then an extra {q}% off the reduced price. What single percent discount is this equivalent to?",
                          "Successive discounts of {p}% and {q}% are applied to a price. What is the total percent discount?"], kw)
            steps = ["Remaining fraction: %s × %s = %s." % (kw["a"], kw["b"], kw["k"]), "Discount: (1 − %s) × 100%% = %s%%." % (kw["k"], kw["o"])]
        else:
            zp, zq = ZHE.get(p), ZHE.get(qd)
            if zp and zq and rng.random() < 0.6:
                q = "一件商品先打%s折，再在此基础上打%s折，相当于在原价基础上降价百分之几？" % (zp, zq)
            else:
                q = "一件商品先降价%d%%，再在降价后的基础上降价%d%%，相当于在原价基础上降价百分之几？" % (p, qd)
            steps = ["现价是原价的 %s × %s = %s。" % (kw["a"], kw["b"], kw["k"]), "降价：(1 − %s) × 100%% = %s%%。" % (kw["k"], kw["o"])]
        return mk("pct_chain", "math_comp", lang, q, "num", num(off), steps, unit="%", variant=v_)
    if v_ == "compound":
        V = rng.randrange(100, 100000, ch(rng, (100, 1000)))
        p = ch(rng, (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25))
        y1 = F(V * (100 + p), 100)
        y2 = y1 * (100 + p) / 100
        if not is_dec(y2, 2):
            return None
        kw = dict(V=num(V), p=p, a=num(y1), b=num(y2), m=num(F(100 + p, 100)))
        if en:
            q = fmt(rng, ["A town of {V} people grows by {p}% each year. What will its population be after 2 years?" if y2.denominator == 1 else
                          "An account holding ${V} grows by {p}% per year, compounded yearly. How much is in it after 2 years?",
                          "A collection of {V} rare stamps grows by {p}% per year. How many stamps will there be after 2 years?" if y2.denominator == 1 else
                          "A ${V} investment gains {p}% in each of two consecutive years. What is it worth at the end?"], kw)
            steps = ["Year 1: %s × %s = %s." % (kw["V"], kw["m"], kw["a"]), "Year 2: %s × %s = %s." % (kw["a"], kw["m"], kw["b"])]
            unit = "dollars" if "$" in q else None
        else:
            if y2.denominator == 1:
                q = fmt(rng, ["某镇现有人口{V}人，如果每年增长{p}%，两年后有人口多少人？", "一个工厂今年产值{V}万元，计划每年增长{p}%，两年后产值是多少万元？"], kw)
                unit = "人" if "人口" in q else "万元"
            else:
                q = fmt(rng, ["一个工厂今年产值{V}万元，计划每年增长{p}%，两年后产值是多少万元？"], kw)
                unit = "万元"
            steps = ["一年后：%s × %s = %s。" % (kw["V"], kw["m"], kw["a"]), "两年后：%s × %s = %s。" % (kw["a"], kw["m"], kw["b"])]
        return mk("pct_chain", "math_comp", lang, q, "num", num(y2), steps, unit=unit, variant=v_)
    V = rng.randrange(20, 5000, ch(rng, (4, 10, 20)))
    after = F(V * (100 + p), 100)
    if after.denominator != 1:
        return None
    kw = dict(V=V, p=p, A=num(after), m=100 + p)
    if en:
        q = fmt(rng, ["After a {p}% increase, the price of a train pass is ${A}. What was the price before the increase?",
                      "A school's enrollment rose {p}% to {A} students. How many students were enrolled before?"], kw)
        steps = ["%s is %d%% of the original." % (kw["A"], 100 + p), "%s ÷ %d%% = %d." % (kw["A"], 100 + p, V)]
        unit = "dollars" if "$" in q else None
    else:
        q = fmt(rng, ["一种商品提价{p}%后售价是{A}元，提价前的价格是多少元？", "今年学校的学生人数比去年增加了{p}%，今年有{A}人，去年有多少人？"], kw)
        steps = ["现在是原来的 %d%%。" % (100 + p), "%s ÷ %d%% = %d。" % (kw["A"], 100 + p, V)]
        unit = "元" if "元" in q else "人"
    return mk("pct_chain", "math_grade", lang, q, "num", str(V), steps, unit=unit, variant=v_)


# =============================================================================================================== registry
_L = ("en", "zh")
GENERATORS = {
    # grade-school word problems
    "math.shopping": dict(fn=g_shopping, langs=_L, weight=1.2),
    "math.unit_price": dict(fn=g_unit_price, langs=_L, weight=1.0),
    "math.speed": dict(fn=g_speed, langs=_L, weight=1.2),
    "math.work": dict(fn=g_work, langs=_L, weight=1.0),
    "math.percent": dict(fn=g_percent, langs=_L, weight=1.2),
    "math.ratio": dict(fn=g_ratio, langs=_L, weight=1.0),
    "math.average": dict(fn=g_average, langs=_L, weight=1.0),
    "math.age": dict(fn=g_age, langs=_L, weight=0.8),
    "math.clock": dict(fn=g_clock, langs=_L, weight=0.9),
    "math.convert": dict(fn=g_convert, langs=_L, weight=1.0),
    "math.area": dict(fn=g_area, langs=_L, weight=1.1),
    "math.interest": dict(fn=g_interest, langs=_L, weight=0.7),
    "math.compare": dict(fn=g_compare, langs=_L, weight=1.0),
    "math.remainder": dict(fn=g_remainder, langs=_L, weight=0.9),
    "math.schedule": dict(fn=g_schedule, langs=_L, weight=0.8),
    "math.mental": dict(fn=g_mental, langs=_L, weight=4.5),
    # arithmetic / algebra / number theory / combinatorics / geometry / statistics
    "math.order_ops": dict(fn=g_order_ops, langs=_L, weight=1.0),
    "math.linear": dict(fn=g_linear, langs=_L, weight=1.0),
    "math.system": dict(fn=g_system, langs=_L, weight=0.9),
    "math.quadratic": dict(fn=g_quadratic, langs=_L, weight=0.8),
    "math.inequality": dict(fn=g_inequality, langs=_L, weight=0.7),
    "math.gcd_lcm": dict(fn=g_gcd_lcm, langs=_L, weight=0.8),
    "math.divisors": dict(fn=g_divisors, langs=_L, weight=0.6),
    "math.modular": dict(fn=g_modular, langs=_L, weight=0.7),
    "math.base": dict(fn=g_base, langs=_L, weight=0.5),
    "math.digits": dict(fn=g_digits, langs=_L, weight=0.6),
    "math.sequence": dict(fn=g_sequence, langs=_L, weight=0.7),
    "math.series": dict(fn=g_series, langs=_L, weight=0.6),
    "math.counting": dict(fn=g_counting, langs=_L, weight=0.8),
    "math.probability": dict(fn=g_probability, langs=_L, weight=0.8),
    "math.pythag": dict(fn=g_pythag, langs=_L, weight=0.6),
    "math.polygon": dict(fn=g_polygon, langs=_L, weight=0.5),
    "math.circle": dict(fn=g_circle, langs=_L, weight=0.6),
    "math.coord": dict(fn=g_coord, langs=_L, weight=0.7),
    "math.stats": dict(fn=g_stats, langs=_L, weight=0.7),
    "math.poly": dict(fn=g_poly, langs=_L, weight=0.6),
    "math.det": dict(fn=g_det, langs=_L, weight=0.4),
    "math.pct_chain": dict(fn=g_pct_chain, langs=_L, weight=0.6),
}


# =============================================================================================================== self-test helpers
_ARITH = re.compile(r"[0-9.+\-*/() ]+")


def _norm_step(s):
    s = s.replace("$", "").replace("−", "-").replace("×", "*").replace("÷", "/").replace("\\times", "*").replace("\\div", "/").replace("\\cdot", "*")
    s = s.replace("\\left(", "(").replace("\\right)", ")").replace("\\left", "").replace("\\right", "")
    for _ in range(3):
        s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
    s = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", s)
    s = re.sub(r"\^\{(\d+)\}", r"**\1", s)
    s = re.sub(r"\^(\d+)", r"**\1", s)
    s = re.sub(r"(\d)²", r"\1**2", s)
    s = s.replace(")(", ")*(")
    return s


_ARITH2 = re.compile(r"[0-9.+\-*/() ]+")


def check_step_arith(step):
    """verify every 'expr = number' claim in a step; returns list of mismatches"""
    if any(t in step for t in ("remainder", "……", "余", "≈", "\\equiv", "\\bmod", "lfloor", "R ")):
        return []
    s = _norm_step(step)
    bad = []
    parts = s.split("=")
    for i in range(len(parts) - 1):
        L, R = parts[i], parts[i + 1]
        lm = re.search(r"[0-9.+\-*/() ]+$", L)
        rm = re.match(r"[0-9.+\-*/() ]+", R)
        if not lm or not rm:
            continue
        ls, rs = lm.group(0), rm.group(0)
        pre = L[:lm.start()]
        if pre and (pre[-1].isalnum() or pre[-1] in "_^{}\\|,'"):
            continue
        post = R[rm.end():]
        if post[:1].isalpha() and post[:1] not in "（":
            if not re.match(r"[a-zA-Z]{2,}|[一-鿿]", post) and post[:1] in "xyntmkr":
                continue
        if post.startswith("**") or post.startswith("^"):
            continue
        ls = ls.strip().lstrip("+*/").strip()
        rs = rs.strip().rstrip("(+-*/ ").strip()
        while rs.count("(") > rs.count(")"):
            rs = rs[rs.index("(") + 1:] if rs.startswith("(") else rs.rsplit("(", 1)[0].strip().rstrip("+-*/ ")
        while ls.count(")") > ls.count("("):
            ls = ls[ls.index(")") + 1:].strip().lstrip("+*/").strip() if ")" in ls else ls
        if not re.search(r"\d", ls) or not re.search(r"\d", rs):
            continue
        if not re.search(r"\d\s*[-+*/]|\)\s*[-+*/]|\*\*", ls) and not re.search(r"\d\s*[-+*/]\s*[\d(]", rs):
            continue
        try:
            lv, rv = eval(ls, {"__builtins__": {}}), eval(rs, {"__builtins__": {}})
        except Exception:
            continue
        if abs(lv - rv) > 1e-6 * max(1, abs(lv)):
            bad.append("%s = %s  (%r vs %r)" % (ls, rs, lv, rv))
    return bad


def _tex2sympy(s, sp):
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application
    t = s.strip()
    for _ in range(3):
        t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", t)
    t = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", t).replace("\\pi", "pi").replace("\\infty", "oo")
    return parse_expr(t, transformations=standard_transformations + (implicit_multiplication_application,), local_dict={"x": sp.Symbol("x")})


def check_math_gold(it, sp):
    """parse a 'math' gold with sympy and compare to meta val; returns '' or a reason"""
    g, m = it["gold"], it["meta"]
    kind, val = m.get("kind", "value"), m.get("val")
    try:
        if kind == "eq":
            v, rhs = g.split("=", 1)
            got = [float(_tex2sympy(rhs, sp))]
        elif kind == "line":
            rhs = g.split("=", 1)[1]
            e = _tex2sympy(rhs, sp)
            x = sp.Symbol("x")
            got = [float(e.subs(x, 1) - e.subs(x, 0)), float(e.subs(x, 0))]
        elif kind == "interval":
            got = [float(_tex2sympy(p, sp)) for p in g[1:-1].split(",")]
            if g[0] not in "([" or g[-1] not in ")]":
                return "interval_brackets"
        elif kind == "tuple":
            got = [float(_tex2sympy(p, sp)) for p in g.strip("()").split(",")]
        elif kind == "set":
            got = sorted(float(_tex2sympy(p, sp)) for p in g.split(","))
        else:
            got = [float(_tex2sympy(g, sp))]
    except Exception as e:  # noqa
        return "sympy_parse:%s:%s" % (type(e).__name__, g)
    want = val if isinstance(val, list) else [val]
    if want is None or None in want:
        return ""
    if kind == "set":
        want = sorted(want)
    if len(got) != len(want) or any(abs(a - b) > 1e-9 * max(1, abs(b)) for a, b in zip(got, want)):
        return "sympy_mismatch:%s vs %s" % (got, want)
    return ""


def _selftest(argv):
    import argparse
    import collections
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--examples", type=int, default=2)
    ap.add_argument("--sympy_max", type=int, default=150)
    ap.add_argument("--arith_max", type=int, default=400)
    ap.add_argument("--mix", type=int, default=20000)
    ap.add_argument("--duponly", action="store_true", help="only measure exact-duplicate question rate at --n per (task, lang)")
    a = ap.parse_args(argv)
    if a.duponly:
        for task, spec in GENERATORS.items():
            if a.only and a.only not in task:
                continue
            for lang in spec["langs"]:
                rng = random.Random("%d:%s:%s" % (a.seed, task, lang))
                seen, got, t0 = set(), 0, time.perf_counter()
                while got < a.n:
                    it = spec["fn"](rng, lang)
                    if it is None:
                        continue
                    got += 1
                    seen.add(it["question"] + "|" + "|".join(map(str, it.get("choices") or [])))
                print("%-18s %-3s dup %6.2f%% at n=%d  (%.1fs)" % (task[5:], lang, 100 * (1 - len(seen) / got), got, time.perf_counter() - t0), flush=True)
        return
    try:
        import sympy as sp
    except Exception:  # noqa
        sp = None
        print("sympy not importable: skipping math-gold parse checks")
    tot_items = tot_time = 0.0
    fails_all = collections.Counter()
    print("%-18s %-3s %7s %7s %7s %6s %6s %6s" % ("task", "lng", "rej%", "dup%", "fail", "easy%", "mc%", "it/s"))
    rows = []
    for task, spec in GENERATORS.items():
        if a.only and a.only not in task:
            continue
        for lang in spec["langs"]:
            rng = random.Random("%d:%s:%s" % (a.seed, task, lang))
            items, calls, rej = [], 0, 0
            t0 = time.perf_counter()
            while len(items) < a.n and calls < 50 * a.n:
                calls += 1
                it = spec["fn"](rng, lang)
                if it is None:
                    rej += 1
                    continue
                items.append(it)
            dt = time.perf_counter() - t0
            tot_items += len(items)
            tot_time += dt
            fails = collections.Counter()
            for i, it in enumerate(items):
                r = validate(it)
                if r:
                    fails[r] += 1
                    if fails[r] <= 2:
                        print("   VALIDATE", r, task, lang, it["question"][:150], it.get("steps"))
                if it["task"] != task or it["lang"] != lang or it["source"] != SRC:
                    fails["meta_mismatch"] += 1
                if it["atype"] == "num":
                    try:
                        float(it["gold"])
                    except Exception:  # noqa
                        fails["num_float"] += 1
                if it["atype"] == "math" and sp is not None and i < a.sympy_max:
                    r = check_math_gold(it, sp)
                    if r:
                        fails[r.split(":")[0]] += 1
                        if fails[r.split(":")[0]] <= 2:
                            print("   SYMPY", task, lang, r, it["gold"])
                if i < a.arith_max:
                    for st in it["steps"]:
                        bad = check_step_arith(st)
                        if bad:
                            fails["step_arith"] += 1
                            if fails["step_arith"] <= 3:
                                print("   ARITH", task, lang, bad, "|", st)
                if lang == "zh" and it["question"].count("{") != it["question"].count("}"):
                    fails["brace"] += 1
                if re.search(r"(?<![A-Za-z}])\{[a-zA-Z_]{2,}\}", it["question"] + " ".join(it["steps"])):
                    fails["unfilled_placeholder"] += 1
                    if fails["unfilled_placeholder"] <= 2:
                        print("   PLACEHOLDER", task, lang, it["question"][:200], it["steps"])
            qs = [it["question"] + "|" + "|".join(map(str, it.get("choices") or [])) for it in items]
            dup = 1 - len(set(qs)) / max(1, len(qs))
            easy = sum(it["difficulty"] == "easy" for it in items) / max(1, len(items))
            mcr = sum(it["atype"] == "mc" for it in items) / max(1, len(items))
            nf = sum(fails.values())
            fails_all.update(fails)
            print("%-18s %-3s %6.1f%% %6.2f%% %7d %5.0f%% %5.0f%% %6.0f" % (task[5:], lang, 100 * rej / max(1, calls), 100 * dup, nf, 100 * easy, 100 * mcr, len(items) / max(dt, 1e-9)))
            rows.append((task, lang, rej / max(1, calls), dup, nf, easy))
            if a.examples:
                er = random.Random(a.seed)
                for it in er.sample(items, min(a.examples, len(items))):
                    print("      Q:", it["question"])
                    if it.get("choices"):
                        print("      C:", it["choices"])
                    for st in it["steps"]:
                        print("      -", st)
                    print("      G:", repr(it["gold"]), it.get("unit") or "", "|", it["atype"], it["difficulty"], it["family"])
    print("\nper-(task,lang) generation: %.0f items/s over %d items" % (tot_items / max(tot_time, 1e-9), tot_items))
    print("validate/check failures:", dict(fails_all) or 0)
    # weighted mix throughput + easy share
    if not a.only and a.mix:
        rng = random.Random(a.seed)
        names = list(GENERATORS)
        ws = [GENERATORS[k]["weight"] for k in names]
        t0 = time.perf_counter()
        got = easy = 0
        while got < a.mix:
            k = rng.choices(names, ws)[0]
            it = GENERATORS[k]["fn"](rng, ch(rng, GENERATORS[k]["langs"]))
            if it is None:
                continue
            got += 1
            easy += it["difficulty"] == "easy"
        dt = time.perf_counter() - t0
        print("weighted mix: %d items in %.2fs = %.0f items/s; easy share %.1f%%" % (got, dt, got / dt, 100 * easy / got))


if __name__ == "__main__":
    _selftest(sys.argv[1:])
