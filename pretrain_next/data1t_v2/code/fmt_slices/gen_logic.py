#!/usr/bin/env python3
"""gen_logic.py - programmatic LOGIC / RELATIONAL / ALGORITHMIC reasoning Items (en + native zh) for the fmt_follow /
concise_reason pretraining slices (2026-12-01). Contract: fmt_item.py (Item fields, atypes, step rules, GENERATORS).

Every gold answer is computed by program:
  * rule deduction (open / closed world): forward chaining with proof tracking, contradiction -> reject
  * FOLIO-style monadic first-order premises + syllogisms: exact model checking over "types" (bitmasks of unary predicates),
    which is complete for monadic FOL with top-level all/some/ground sentences; the intended derivation is only kept when the
    model checker agrees with it
  * kinship: composition of primitive edges (parent/child/sibling/spouse) with an explicit term table; compositions that are not
    determined (father's wife, son's sister, ...) are never generated; zh terms use the side (paternal/maternal) and the
    older/younger information present in the story
  * knights & knaves: brute force over 2^n for uniqueness, steps from unit propagation + single-assumption case analysis
  * grid / ordering puzzles: sound domain propagation solver; an instance is kept only when propagation alone fixes every
    cell and the result satisfies every clue (=> unique solution); the propagation trace becomes the steps
  * algorithmic: direct evaluation (datetime for dates, stack for brackets, ...)
All wording is our own (no benchmark templates). Self-test: python3 gen_logic.py --n 2000 --seed 1
"""
import collections, datetime, itertools, json, os, random, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fmt_item  # noqa: E402

SRC = "gen_logic"


def mk(task, lang, question, atype, gold, steps, diff, **kw):
    return fmt_item.item(task, task.split(".")[0], lang, question, atype, gold, steps=steps, difficulty=diff, source=SRC,
                         license="generated", **kw)


def pick_diff(rng, p_easy=0.2, p_hard=0.35):
    r = rng.random()
    return "easy" if r < p_easy else ("hard" if r < p_easy + p_hard else "medium")


def cap(s):
    return s[:1].upper() + s[1:] if s else s


def a_an(w):
    return ("an " if w[:1].lower() in "aeiou" else "a ") + w


def join_en(xs, conj="and"):
    xs = list(xs)
    if len(xs) == 1: return xs[0]
    if len(xs) == 2: return f"{xs[0]} {conj} {xs[1]}"
    return ", ".join(xs[:-1]) + f", {conj} " + xs[-1]


def join_zh(xs, conj="和"):
    xs = list(xs)
    if len(xs) == 1: return xs[0]
    return "、".join(xs[:-1]) + conj + xs[-1]


EN_ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]
ZH_NUM = "零一二三四五六七八九十"


def zh_cnt(n):
    """number before a measure word: 两 instead of 二"""
    return "两" if n == 2 else zh_num(n)


def zh_num(n):
    if n <= 10: return ZH_NUM[n]
    if n < 20: return "十" + (ZH_NUM[n - 10] if n > 10 else "")
    if n < 100: return ZH_NUM[n // 10] + "十" + (ZH_NUM[n % 10] if n % 10 else "")
    return str(n)


# ----------------------------------------------------------------------------------------------------------- name pools
EN_M = ("Aaron Adrian Albert Alfred Andrew Anton Arthur Austin Barry Bernard Bruce Bryan Caleb Carl Cedric Charles Clark Colin "
        "Conrad Craig Daniel Darren Dennis Derek Dominic Douglas Duncan Edgar Edward Elliot Ernest Ethan Felix Fergus Floyd Frank "
        "Frederick Gavin George Gerald Gilbert Gordon Graham Gregory Harold Harvey Hector Henry Herbert Howard Hugo Ian Isaac Ivan "
        "Jacob James Jasper Jeffrey Jerome Joel Jonah Joseph Julian Keith Kenneth Kevin Lance Leon Leonard Lewis Lionel Lloyd Lucas "
        "Malcolm Marcus Martin Mason Matthew Maurice Max Melvin Miles Mitchell Neil Nathan Nigel Noah Norman Oliver Oscar Owen "
        "Patrick Peter Philip Quentin Ralph Raymond Reggie Richard Robert Roger Roland Ronald Rupert Russell Samuel Scott Sebastian "
        "Simon Stanley Stephen Stuart Theodore Thomas Timothy Tobias Trevor Victor Vincent Wallace Walter Wesley William Xavier "
        "Zachary Ahmed Diego Hiroshi Kofi Mateo Omar Rahul Sven Tariq Yusuf").split()
EN_F = ("Abigail Ada Agnes Alice Amanda Amelia Angela Anna Audrey Barbara Beatrice Bella Bridget Camila Carmen Caroline Catherine "
        "Cecilia Charlotte Chloe Claire Clara Daisy Daphne Deborah Diana Dorothy Edith Eleanor Elena Eliza Ella Eloise Emily Emma "
        "Esther Eva Evelyn Fiona Flora Frances Gemma Georgia Gloria Grace Hannah Harriet Hazel Heidi Helen Irene Iris Isabel Ivy "
        "Jane Janet Jasmine Jessica Joan Josephine Judith Julia June Karen Katherine Laura Lena Leah Lillian Linda Louise Lucy Lydia "
        "Mabel Madeline Margaret Maria Martha Maya Megan Melanie Mia Miriam Molly Monica Nadia Naomi Natalie Nina Nora Olivia "
        "Paula Pauline Penelope Phoebe Rachel Rebecca Rita Rose Ruth Sabrina Sally Sandra Sarah Sophie Stella Susan Sylvia Tessa "
        "Ursula Valerie Vanessa Vera Victoria Violet Wendy Yvonne Zoe Aisha Fatima Ingrid Keiko Leila Priya Rosa Yara").split()
ZH_SUR = list("王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭"
              "陆汪范金石廖贾夏韦方白邹孟熊秦邱江尹薛段雷侯龙史陶黎贺顾毛郝龚邵万钱严武戴莫孔向汤") + ["欧阳", "司马", "诸葛"]
ZH_GM = ("伟 强 磊 军 洋 勇 杰 涛 斌 超 明 刚 平 辉 鹏 华 飞 鑫 波 宁 浩 宇 凯 健 俊 帅 峰 林 亮 晨 建国 志强 建华 俊杰 文博 浩然 "
         "子轩 宇航 天佑 嘉豪 晨阳 明哲 振宇 国栋 立新 海涛 永刚 学文 思远 博文 皓轩 一鸣 家明 志刚 文彬 国强 宏伟 子豪 承泽 建军").split()
ZH_GF = ("芳 娜 敏 静 丽 艳 娟 霞 燕 玲 婷 雪 慧 颖 琳 倩 洁 萍 红 梅 晴 悦 瑶 莹 薇 蕾 秀英 桂英 欣怡 雨涵 诗琪 梓涵 静怡 佳怡 "
         "晓燕 丽华 美玲 婉清 思琪 若曦 雅婷 梦瑶 紫萱 晓雯 海燕 春兰 秋菊 雨桐 心怡 嘉欣 慧敏 淑芬 玉兰 晓梅 佳琪 雪莹 可欣").split()


def person_names(rng, lang, k, genders=None):
    """k distinct names; genders: None (random) or list of 'm'/'f'. returns (names, genders)"""
    if genders is None: genders = [rng.choice("mf") for _ in range(k)]
    out, seen = [], set()
    for g in genders:
        for _ in range(200):
            if lang == "en":
                n = rng.choice(EN_M if g == "m" else EN_F)
            else:
                n = rng.choice(ZH_SUR) + rng.choice(ZH_GM if g == "m" else ZH_GF)
            # avoid same given name (zh) / same name (en) inside one item
            key = n if lang == "en" else n[-1]
            if n not in seen and key not in seen:
                seen.add(n); seen.add(key); out.append(n); break
        else:
            return None, None
    return out, genders


def plain_names(rng, lang, k):
    ns, _ = person_names(rng, lang, k)
    return ns


def pron(lang, g, case="subj"):
    if lang == "zh": return "他" if g == "m" else ("她" if g == "f" else "它")
    return {"subj": {"m": "he", "f": "she", "n": "it"}, "obj": {"m": "him", "f": "her", "n": "it"},
            "pos": {"m": "his", "f": "her", "n": "its"}}[case][g]


def ctx_layout(rng, lang, sents, numbered=None):
    """render a list of sentences as paragraph or lines"""
    if numbered is None: numbered = rng.random() < 0.3
    if numbered:
        return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sents))
    if rng.random() < 0.5:
        return ("" if lang == "zh" else " ").join(sents)
    return "\n".join(sents)


# =========================================================================================================================
# logic_deduction.rules_open (tfu) / rules_closed (tf)
# =========================================================================================================================
PROPS = [("kind", "善良"), ("tall", "高大"), ("quiet", "安静"), ("brave", "勇敢"), ("honest", "诚实"), ("curious", "好奇"),
         ("patient", "耐心"), ("calm", "冷静"), ("clever", "聪明"), ("cheerful", "开朗"), ("strong", "强壮"), ("rich", "富有"),
         ("busy", "忙碌"), ("tired", "疲惫"), ("young", "年轻"), ("polite", "礼貌"), ("careful", "细心"), ("shy", "害羞"),
         ("friendly", "友好"), ("generous", "慷慨"), ("lazy", "懒惰"), ("proud", "骄傲"), ("gentle", "温和"), ("bold", "大胆"),
         ("wise", "睿智"), ("funny", "幽默"), ("serious", "严肃"), ("humble", "谦虚"), ("lucky", "幸运"), ("stubborn", "固执"),
         ("thrifty", "节俭"), ("punctual", "守时"), ("sleepy", "困倦"), ("famous", "出名"), ("hungry", "饥饿"), ("modern", "时髦")]


def _p(lang, i):
    return PROPS[i][0 if lang == "en" else 1]


def _body_en(lang, body):
    return join_en([("" if s else "not ") + _p(lang, p) for p, s in body])


def _body_zh(body):
    return "且".join([("" if s else "不") + _p("zh", p) for p, s in body])


def _rule_text(rng, lang, body, head):
    hp, hs = head
    if lang == "en":
        B = _body_en(lang, body); H = ("" if hs else "not ") + _p(lang, hp)
        allpos = all(s for _, s in body)
        forms = [f"If someone is {B}, then they are {H}.", f"Anyone who is {B} is {H}.", f"Whoever is {B} is also {H}.",
                 f"A person who is {B} is {H}.", f"People who are {B} are {H}.", f"Every person who is {B} is {H}."]
        if allpos and len(body) == 1:
            forms.append(f"All {B} people are {H}.")
        return rng.choice(forms)
    B = _body_zh(body); H = ("很" if hs else "不") + _p("zh", hp); H2 = ("" if hs else "不") + _p("zh", hp)
    forms = [f"如果一个人{B}，那么这个人{H}。", f"凡是{B}的人都{H}。", f"{B}的人一定{H2}。", f"只要一个人{B}，这个人就{H}。",
             f"所有{B}的人都{H}。", f"一个{B}的人必然{H2}。"]
    return rng.choice(forms)


def _rule_short(lang, body, head):
    hp, hs = head
    if lang == "en":
        return f"whoever is {_body_en(lang, body)} is {'' if hs else 'not '}{_p(lang, hp)}"
    return f"凡是{_body_zh(body)}的人都{'很' if hs else '不'}{_p('zh', hp)}"


def _lit(lang, e, p, s, period=False):
    if lang == "en":
        t = f"{e} is {'' if s else 'not '}{_p(lang, p)}"
        return t + "." if period else t
    t = f"{e}{'很' if s else '不'}{_p('zh', p)}"
    return t + "。" if period else t


def _forward(facts, rules, ents):
    """open-world forward chaining. known[(e,p)] = (sign, depth, rule_idx|None). None on contradiction"""
    known = {}
    for e, p, s in facts:
        if (e, p) in known and known[(e, p)][0] != s: return None
        known[(e, p)] = (s, 0, None)
    while True:
        new = {}
        for ri, (body, head) in enumerate(rules):
            for e in ents:
                d = 0
                for p, s in body:
                    k = known.get((e, p))
                    if k is None or k[0] != s: break
                    d = max(d, k[1])
                else:
                    key = (e, head[0]); k = known.get(key)
                    if k is None:
                        if key in new and new[key][0] != head[1]: return None
                        new.setdefault(key, (head[1], d + 1, ri))
                    elif k[0] != head[1]:
                        return None
        if not new: return known
        known.update(new)


def _proof_apps(known, rules, e, p, out, seen):
    """post-order list of (e, rule_idx) applications needed for (e,p)"""
    if (e, p) in seen: return
    seen.add((e, p))
    k = known[(e, p)]
    if k[2] is None: return
    body, head = rules[k[2]]
    for bp, _ in body:
        if (e, bp) in known:  # closed world: negated body literals hold by failure and need no proof
            _proof_apps(known, rules, e, bp, out, seen)
    out.append((e, k[2]))


def _render_proof(rng, lang, known, rules, e, p, closed_naf=None):
    apps = []; _proof_apps(known, rules, e, p, apps, set())
    steps = []
    stated = set()
    for ee, ri in apps:
        body, head = rules[ri]
        parts = []
        for bp, bs in body:
            k = known.get((ee, bp))
            if k is not None and k[2] is None and (ee, bp) not in stated:
                parts.append(_lit(lang, ee, bp, bs) + (" (given)" if lang == "en" else "（已知）"))
            elif k is None:  # closed-world negation as failure
                parts.append(_lit(lang, ee, bp, bs) + (" (nothing establishes otherwise)" if lang == "en" else "（无从推出相反情况）"))
            else:
                parts.append(_lit(lang, ee, bp, bs))
            stated.add((ee, bp))
        concl = _lit(lang, ee, head[0], head[1]); rs = _rule_short(lang, body, head)
        if lang == "en":
            P = "; ".join(parts) if len(parts) > 1 else parts[0]
            t = rng.choice([f"{P}. Since {rs}, {concl}.", f"{P}; because {rs}, {concl}.", f"As {rs} and {P}, {concl}."])
        else:
            P = "，".join(parts)
            t = rng.choice([f"{P}；而{rs}，所以{concl}。", f"由于{rs}，且{P}，可知{concl}。", f"{P}，根据“{rs}”，{concl}。"])
        steps.append(t); stated.add((ee, head[0]))
    return steps


def _theory(rng, lang, D, closed):
    nprops = D + rng.randint(3, 6)
    props = rng.sample(range(len(PROPS)), nprops)
    ne = rng.randint(1, 3)
    ents = plain_names(rng, lang, ne)
    if ents is None: return None
    e0 = ents[0]
    chain = props[:D + 1]; others = props[D + 1:]
    rank = {}
    if closed:  # stratification order: chain increasing, others random
        order = list(chain)
        for o in others: order.insert(rng.randint(0, len(order)), o)
        rank = {p: i for i, p in enumerate(order)}
    facts = [(e0, chain[0], True)]
    rules = []
    sign = True
    for i in range(1, D + 1):
        body = [(chain[i - 1], sign)]
        if rng.random() < 0.3:
            cand = [o for o in others if (not closed or rank[o] < rank[chain[i]])]
            if cand:
                x = rng.choice(cand)
                if closed and rng.random() < 0.3:
                    body.append((x, False))  # negation as failure: never asserted for e0
                else:
                    xs = True if closed else rng.random() < 0.75
                    body.append((x, xs)); facts.append((e0, x, xs))
        sign = True if closed else (rng.random() < 0.75)
        rules.append((tuple(body), (chain[i], sign)))
    # distractor facts / rules
    for e in ents[1:]:
        for p in rng.sample(props, min(len(props), rng.randint(1, 3))):
            facts.append((e, p, True if closed else rng.random() < 0.7))
    for p in rng.sample(others, min(len(others), rng.randint(0, 2))):
        if closed and any(b[0] == p and not b[1] for r in rules for b in r[0]): continue
        facts.append((e0, p, True if closed else rng.random() < 0.7))
    for _ in range(rng.randint(1, 4)):
        h = rng.choice(props)
        if h == chain[0]: continue
        pool = [q for q in props if q != h and (not closed or rank[q] < rank[h])]
        if not pool: continue
        body = tuple((q, True if (not closed or rng.random() < 0.8) else False) if closed else (q, rng.random() < 0.8)
                     for q in rng.sample(pool, min(len(pool), rng.choice([1, 1, 2]))))
        rules.append((body, (h, True if closed else rng.random() < 0.7)))
    # dedupe facts
    fs, seen = [], set()
    for f in facts:
        if (f[0], f[1]) in seen: continue
        seen.add((f[0], f[1])); fs.append(f)
    return ents, props, fs, rules, chain, rank


def _dpll(clauses, assign):
    """tiny DPLL; clauses: lists of (var, sign); assign: dict var->bool. returns True if satisfiable"""
    assign = dict(assign)
    while True:
        unit = None
        for cl in clauses:
            sat = False; free = None; nfree = 0
            for v, s in cl:
                a = assign.get(v)
                if a is None:
                    nfree += 1; free = (v, s)
                elif a == s:
                    sat = True; break
            if sat: continue
            if nfree == 0: return False
            if nfree == 1: unit = free; break
        if unit is None: break
        assign[unit[0]] = unit[1]
    for cl in clauses:
        if any(assign.get(v) == s for v, s in cl): continue
        v = next(v for v, s in cl if v not in assign)
        for val in (True, False):
            assign[v] = val
            if _dpll(clauses, assign): return True
        return False
    return True


def _classical(facts, rules, e, extra=None):
    """classical satisfiability of the theory restricted to entity e (+ optional extra literal)"""
    cls = [[(bp, not bs) for bp, bs in body] + [head] for body, head in rules]
    asg = {}
    for ee, p, s in facts:
        if ee == e:
            if p in asg and asg[p] != s: return False
            asg[p] = s
    if extra is not None:
        if extra[0] in asg and asg[extra[0]] != extra[1]: return False
        asg[extra[0]] = extra[1]
    return _dpll(cls, asg)


def _closed_model(ents, props, facts, rules, rank):
    """stratified evaluation: rule head rank > body ranks. returns known[(e,p)] = (True, depth, rule) for holding atoms"""
    known = {(e, p): (True, 0, None) for e, p, s in facts if s}
    for p in sorted(props, key=lambda q: rank[q]):
        for e in ents:
            if (e, p) in known: continue
            best = None
            for ri, (body, head) in enumerate(rules):
                if head[0] != p: continue
                d = 0; ok = True
                for bp, bs in body:
                    k = known.get((e, bp))
                    if bs:
                        if k is None: ok = False; break
                        d = max(d, k[1])
                    elif k is not None:
                        ok = False; break
                if ok and (best is None or d + 1 < best[1]): best = (True, d + 1, ri)
            if best: known[(e, p)] = best
    return known


def _why_not(rng, lang, known, rules, e, p, closed):
    """explain why (e,p) is not derivable (closed) / undetermined (open)"""
    rel = [(b, h) for b, h in rules if h[0] == p and (closed or True)]
    if len(rel) > 3: return None
    if not rel:
        return [f"No fact or rule says anything about {e} being {_p(lang, p)}." if lang == "en"
                else f"没有任何事实或规则涉及{e}是否{_p('zh', p)}。"]
    parts = []
    for body, head in rel:
        miss = []
        for bp, bs in body:
            k = known.get((e, bp))
            have = (k is not None and k[0] == bs) if not closed else ((k is not None) == bs)
            if not have:
                miss.append((bp, bs, k is not None))
        if not miss: return None
        bp, bs, opp = miss[0]
        need = _lit(lang, e, bp, bs)
        if lang == "en":
            st = "fails" if (opp or closed) else "is not established"
            parts.append(f"the rule \"{_rule_short(lang, body, head)}\" needs \"{need}\", which {st}")
        else:
            st = "不成立" if (opp or closed) else "无法确定"
            parts.append(f"规则“{_rule_short(lang, body, head)}”需要{need}，而这一点{st}")
    if lang == "en":
        return [cap("; ".join(parts)) + "."]
    return ["；".join(parts) + "。"]


TFU_FRAMES_EN = [
    "{ctx}\n\nIs the following statement true, false, or unknown based on the information above?\n{s}",
    "{ctx}\n\nUsing only these facts and rules, evaluate the claim: {s}",
    "Facts and rules:\n{ctx}\n\nClaim: {s}\nDoes the claim follow, is it contradicted, or can it not be decided?",
    "{ctx}\n\nWhat is the truth value of the statement \"{s0}\" given only what is written above?",
    "Consider this small knowledge base.\n{ctx}\n\nDecide whether the following is provably true, provably false, or undetermined: {s}",
    "{ctx}\n\nQuestion: judging solely from the statements above, does it hold that {s0}, does it fail, or is it impossible to tell?",
    "Here is what we know:\n{ctx}\n\nStatement to check: {s}",
]
TFU_FRAMES_ZH = [
    "{ctx}\n\n根据以上信息，下面这个陈述是真、假，还是无法确定？\n{s}",
    "{ctx}\n\n仅凭上述事实和规则，判断这个说法：{s}",
    "事实与规则：\n{ctx}\n\n待判断的说法：{s}\n这个说法能被推出、被否定，还是无法判定？",
    "{ctx}\n\n只依据上面写明的内容，“{s0}”这句话的真假如何？",
    "下面是一个小型知识库。\n{ctx}\n\n请判断下面的陈述是可证为真、可证为假，还是无法确定：{s}",
    "已知：\n{ctx}\n\n问题：仅凭上述内容，“{s0}”成立、不成立，还是无法判断？",
    "{ctx}\n\n请评估下面这条结论：{s}",
]
TF_FRAMES_EN = [
    "{ctx}\n\nIs the following statement true or false?\n{s}",
    "{ctx}\n\nTrue or false: {s}",
    "Facts and rules:\n{ctx}\n\nStatement: {s}\nDetermine whether the statement is true.",
    "{ctx}\n\nBased on the statements above, decide if this holds: {s}",
    "Read the following.\n{ctx}\n\nIs it correct that {s0}?",
    "{ctx}\n\nEvaluate the statement \"{s0}\".",
    "Given:\n{ctx}\n\nCheck this claim: {s}",
]
TF_FRAMES_ZH = [
    "{ctx}\n\n下面的陈述是真还是假？\n{s}",
    "{ctx}\n\n判断正误：{s}",
    "事实与规则：\n{ctx}\n\n陈述：{s}\n请判断该陈述是否成立。",
    "{ctx}\n\n根据上述内容，判断这句话是否正确：{s}",
    "阅读下列内容。\n{ctx}\n\n“{s0}”这一说法对吗？",
    "已知：\n{ctx}\n\n请判断：{s}",
    "{ctx}\n\n问：{s0}，这是真的吗？",
]


def _frame(rng, frames, ctx, s):
    s0 = s.rstrip("。.")
    return rng.choice(frames).format(ctx=ctx, s=s, s0=s0)


def _render_theory(rng, lang, ents, facts, rules, closed):
    fs = [_lit(lang, e, p, s, period=True) for e, p, s in facts]
    if lang == "en":
        fs = [rng.choice([f, f.replace(" is ", " is definitely ", 1)]) if rng.random() < 0.15 else f for f in fs]
    rs = [_rule_text(rng, lang, b, h) for b, h in rules]
    if rng.random() < 0.5:
        sents = fs + rs; rng.shuffle(sents)
    else:
        rng.shuffle(fs); rng.shuffle(rs); sents = fs + rs
    ctx = ctx_layout(rng, lang, sents)
    if closed:
        note = ("Assume a closed world: anything that is not stated and cannot be derived from the rules is false."
                if lang == "en" else "采用封闭世界假设：凡是没有写明、也无法由规则推出的情况，一律视为不成立。")
        ctx = (note + "\n" + ctx) if rng.random() < 0.5 else (ctx + "\n" + note)
    return ctx


def g_rules_open(rng, lang):
    diff = pick_diff(rng)
    D = rng.choice([0, 1]) if diff == "easy" else (rng.choice([2, 3]) if diff == "medium" else rng.choice([4, 5]))
    T = _theory(rng, lang, D, closed=False)
    if T is None: return None
    ents, props, facts, rules, chain, _ = T
    known = _forward(facts, rules, ents)
    if known is None: return None
    if not all(_classical(facts, rules, e) for e in ents): return None
    label = rng.choice(["True", "False", "Unknown"])
    e0 = ents[0]
    if label in ("True", "False"):
        key = (e0, chain[-1])
        if key not in known: return None
        s, depth, _ = known[key]
        qs = s if label == "True" else (not s)
        stmt = _lit(lang, e0, chain[-1], qs, period=True)
        steps = _render_proof(rng, lang, known, rules, e0, chain[-1])
        if depth == 0:
            steps = [(f"The facts state directly that {_lit(lang, e0, chain[-1], s)}." if lang == "en"
                      else f"事实中直接写明{_lit(lang, e0, chain[-1], s)}。")]
        if label == "False":
            steps.append(f"This contradicts the statement, so it is false." if lang == "en" else "这与待判断的陈述相反，因此该陈述为假。")
    else:
        heads = {h[0] for _, h in rules}
        cands = [(e, p) for e in ents for p in props if (e, p) not in known]
        if not cands: return None
        near = [c for c in cands if c[1] in heads and c[0] == e0]
        e, p = rng.choice(near) if (near and rng.random() < 0.8) else rng.choice(cands)
        # classical check: contrapositive reasoning must not settle it either
        if not (_classical(facts, rules, e, (p, True)) and _classical(facts, rules, e, (p, False))): return None
        depth = D
        stmt = _lit(lang, e, p, rng.random() < 0.6, period=True)
        steps = _why_not(rng, lang, known, rules, e, p, closed=False)
        if steps is None: return None
        steps.append("So neither the statement nor its negation can be derived." if lang == "en" else "因此既推不出该陈述，也推不出它的否定。")
    if len(steps) > 12: return None
    ctx = _render_theory(rng, lang, ents, facts, rules, closed=False)
    q = _frame(rng, TFU_FRAMES_EN if lang == "en" else TFU_FRAMES_ZH, ctx, stmt)
    return mk("logic_deduction.rules_open", lang, q, "tfu", label, steps, diff, meta=dict(depth=depth))


def g_rules_closed(rng, lang):
    diff = pick_diff(rng)
    D = rng.choice([0, 1]) if diff == "easy" else (rng.choice([2, 3]) if diff == "medium" else rng.choice([4, 5]))
    T = _theory(rng, lang, D, closed=True)
    if T is None: return None
    ents, props, facts, rules, chain, rank = T
    known = _closed_model(ents, props, facts, rules, rank)
    e0 = ents[0]
    if rng.random() < 0.55:
        e, p = e0, chain[-1]
    else:
        e, p = rng.choice(ents), rng.choice(props)
    holds = (e, p) in known
    neg_form = rng.random() < 0.4
    stmt = _lit(lang, e, p, not neg_form, period=True)
    gold = holds != neg_form
    if holds:
        if known[(e, p)][2] is None:
            steps = [f"It is stated directly that {_lit(lang, e, p, True)}." if lang == "en" else f"题目直接给出{_lit(lang, e, p, True)}。"]
        else:
            steps = _render_proof(rng, lang, known, rules, e, p)
        if neg_form:
            steps.append("So the statement is false." if lang == "en" else "所以该陈述不成立。")
    else:
        steps = _why_not(rng, lang, known, rules, e, p, closed=True)
        if steps is None: return None
        steps.append(f"Under the closed-world assumption, {_lit(lang, e, p, False)}." if lang == "en"
                     else f"按封闭世界假设，{_lit(lang, e, p, False)}。")
    if len(steps) > 12: return None
    depth = known[(e, p)][1] if holds else 0
    ctx = _render_theory(rng, lang, ents, facts, rules, closed=True)
    q = _frame(rng, TF_FRAMES_EN if lang == "en" else TF_FRAMES_ZH, ctx, stmt)
    return mk("logic_deduction.rules_closed", lang, q, "tf", gold, steps, diff, meta=dict(depth=depth))


# =========================================================================================================================
# logic_deduction.ontology (tf)
# =========================================================================================================================
REAL_CATS = [("animal", "animals", "动物"), ("mammal", "mammals", "哺乳动物"), ("bird", "birds", "鸟类"), ("insect", "insects", "昆虫"),
             ("reptile", "reptiles", "爬行动物"), ("plant", "plants", "植物"), ("tree", "trees", "树木"), ("fruit", "fruits", "水果"),
             ("tool", "tools", "工具"), ("machine", "machines", "机器"), ("vehicle", "vehicles", "交通工具"), ("mineral", "minerals", "矿物"),
             ("metal", "metals", "金属"), ("crystal", "crystals", "晶体"), ("instrument", "instruments", "乐器"), ("robot", "robots", "机器人"),
             ("planet", "planets", "行星"), ("cat", "cats", "猫"), ("dog", "dogs", "狗"), ("flower", "flowers", "花卉"), ("toy", "toys", "玩具"),
             ("gadget", "gadgets", "小装置"), ("creature", "creatures", "生物"), ("spirit", "spirits", "精灵"), ("gem", "gems", "宝石")]
ONT_ADJ = [("bright", "明亮的"), ("sticky", "黏的"), ("wooden", "木质的"), ("metallic", "金属质地的"), ("transparent", "透明的"),
           ("fragrant", "芳香的"), ("hollow", "中空的"), ("luminous", "会发光的"), ("spiky", "多刺的"), ("slimy", "黏滑的"),
           ("fluffy", "毛茸茸的"), ("bitter", "苦的"), ("sour", "酸的"), ("heavy", "沉重的"), ("tiny", "微小的"), ("cold", "冰冷的"),
           ("shiny", "闪亮的"), ("sweet", "甜的"), ("spicy", "辣的"), ("striped", "有条纹的"), ("spotted", "有斑点的"),
           ("magnetic", "有磁性的"), ("fast", "快速的"), ("loud", "吵闹的"), ("round", "圆的"), ("soft", "柔软的"), ("wet", "潮湿的"),
           ("blue", "蓝色的"), ("green", "绿色的"), ("red", "红色的"), ("feathered", "长羽毛的"), ("venomous", "有毒的")]
_BAN_WORDS = {"wumpus", "yumpus", "zumpus", "dumpus", "rompus", "numpus", "tumpus", "vumpus", "impus", "jompus", "gorpus", "shumpus",
              "lempus", "sterpus", "grimpus", "lorpus", "brimpus", "bimpus", "worpus", "lirpus", "kerpus", "felpus", "boompus"}
_ONS = "b bl br d dr f fl fr g gl gr k kr l m n p pl pr r s sk sl sn sp st t tr v w z zh".split()
_VOW = "a e i o u oo ai ee".split()
_MID = "b d g k l m n p r t v z rb rd lk nt mb sk".split()
_END = "ix ox ub ump urk ax eek oop ib ux orp ell ond".split()
_ZH_SYL = list("斯塔克莫拉维诺卡普泽林布洛德米佐特兰贝萨库帕尼弗格达瑞奥伊丘蒙索图雅琪昆乌鲁赛菲")


def _inv_en(rng):
    for _ in range(50):
        w = rng.choice(_ONS) + rng.choice(_VOW) + rng.choice(_MID) + rng.choice(_END)
        if 5 <= len(w) <= 10 and w not in _BAN_WORDS and "pus" not in w and w not in _WORDS:
            pl = w + ("es" if w.endswith(("x", "s", "sh")) else "s")
            return (w, pl, None)
    return ("zorble", "zorbles", None)


def _inv_zh(rng):
    return (None, None, "".join(rng.sample(_ZH_SYL, rng.choice([2, 3, 3]))))


def _cats(rng, lang, n):
    out, seen = [], set()
    reals = rng.sample(REAL_CATS, len(REAL_CATS))
    for _ in range(n * 5):
        if len(out) >= n: break
        if rng.random() < 0.3 and reals:
            c = reals.pop()
        else:
            c = _inv_en(rng) if lang == "en" else _inv_zh(rng)
        key = c[0] if lang == "en" else c[2]
        if key in seen: continue
        seen.add(key); out.append(c)
    return out if len(out) == n else None


ZH_PETNAMES = "豆豆 小黑 旺财 球球 糖糖 阿福 毛毛 点点 乐乐 花花 小白 咪咪 丁丁 果果 皮皮 团团 闪电 雪球 大黄 布丁 可乐 芝麻 年糕 汤圆".split()


def g_ontology(rng, lang):
    diff = pick_diff(rng)
    D = 1 if diff == "easy" else (rng.choice([2, 3]) if diff == "medium" else rng.choice([4, 5]))
    ncat = D + 1 + rng.randint(2, 4)
    cats = _cats(rng, lang, ncat)
    if cats is None: return None
    chain = list(range(D + 1)); others = list(range(D + 1, ncat))
    adjs = rng.sample(range(len(ONT_ADJ)), 5)
    X = rng.choice(EN_M + EN_F) if lang == "en" else rng.choice(ZH_PETNAMES)

    def sg(c): return cats[c][0] if lang == "en" else cats[c][2]

    def pl(c): return cats[c][1] if lang == "en" else cats[c][2]

    def adj(a): return ONT_ADJ[a][0 if lang == "en" else 1]
    sub = [(chain[i], chain[i + 1]) for i in range(D)]
    # distractor branches: other cats under some chain cat or above
    for o in others:
        if rng.random() < 0.7:
            sub.append((o, rng.choice(chain[1:] if D >= 1 else chain)))
    props = []  # (cat, kind, target, sign) kind 'adj' or 'cat'
    # the asked property sits on chain level qlev (query depth = qlev + 1); or query membership
    qkind = rng.choice(["adj", "adj", "adj", "cat", "disj"])
    if qkind == "adj":
        qlev = D
        props.append((chain[qlev], "adj", adjs[0], rng.random() < 0.6))
    elif qkind == "disj":
        if not others: return None
        qlev = D
        props.append((chain[qlev], "cat", others[0], False))
        sub = [s for s in sub if s[0] != others[0]]
    else:
        qlev = D - 1
    for _ in range(rng.randint(1, 3)):  # distractor properties
        c = rng.choice(chain + others)
        a = rng.choice(adjs)
        props.append((c, "adj", a, rng.random() < 0.5))
    # compute membership and properties of X
    mem = {chain[0]}; ch = True
    while ch:
        ch = False
        for a, b in sub:
            if a in mem and b not in mem: mem.add(b); ch = True
    derived = {}
    for c, kind, tgt, s in props:
        if c in mem:
            key = (kind, tgt)
            if key in derived and derived[key] != s: return None
            derived[key] = s
    for (kind, tgt), s in derived.items():
        if kind == "cat" and (tgt in mem) == (not s) and tgt in mem: return None
    if qkind == "cat":
        target = chain[D]; true_sign = True
        steps_chain_to = D
    else:
        target = props[0][2]; true_sign = derived[(props[0][1], target)]
        steps_chain_to = D
    gold = rng.random() < 0.5
    qs = true_sign if gold else (not true_sign)

    def stmt_member(x, c, s):
        if lang == "en": return f"{x} is {'' if s else 'not '}{a_an(sg(c))}."
        return f"{x}{'是' if s else '不是'}{sg(c)}。"

    def stmt_adj(x, a, s):
        if lang == "en": return f"{x} is {'' if s else 'not '}{adj(a)}."
        return f"{x}{'是' if s else '不是'}{adj(a)}。"
    if qkind in ("cat", "disj"):
        stmt = stmt_member(X, target, qs)
    else:
        stmt = stmt_adj(X, target, qs)

    # context sentences
    def t_sub(a, b):
        if lang == "en":
            return rng.choice([f"Every {sg(a)} is {a_an(sg(b))}.", f"Each {sg(a)} is {a_an(sg(b))}.", f"All {pl(a)} are {pl(b)}.",
                               f"{cap(pl(a))} are {pl(b)}.", f"Any {sg(a)} is also {a_an(sg(b))}."])
        return rng.choice([f"每个{sg(a)}都是{sg(b)}。", f"所有{sg(a)}都是{sg(b)}。", f"{sg(a)}都是{sg(b)}。", f"凡是{sg(a)}都属于{sg(b)}。",
                           f"任何{sg(a)}都是一种{sg(b)}。"])

    def t_prop(c, kind, tgt, s):
        if lang == "en":
            if kind == "cat":
                return rng.choice([f"No {sg(c)} is {a_an(sg(tgt))}.", f"Each {sg(c)} is not {a_an(sg(tgt))}.",
                                   f"{cap(pl(c))} are never {pl(tgt)}."])
            if s:
                return rng.choice([f"Every {sg(c)} is {adj(tgt)}.", f"{cap(pl(c))} are {adj(tgt)}.", f"Each {sg(c)} is {adj(tgt)}."])
            return rng.choice([f"No {sg(c)} is {adj(tgt)}.", f"{cap(pl(c))} are not {adj(tgt)}.", f"Each {sg(c)} is not {adj(tgt)}."])
        if kind == "cat":
            return rng.choice([f"{sg(c)}都不是{sg(tgt)}。", f"没有任何{sg(c)}是{sg(tgt)}。", f"每个{sg(c)}都不是{sg(tgt)}。"])
        if s:
            return rng.choice([f"每个{sg(c)}都是{adj(tgt)}。", f"{sg(c)}都是{adj(tgt)}。", f"所有{sg(c)}都是{adj(tgt)}。"])
        return rng.choice([f"{sg(c)}都不是{adj(tgt)}。", f"没有一个{sg(c)}是{adj(tgt)}。", f"每个{sg(c)}都不是{adj(tgt)}。"])
    sents = [t_sub(a, b) for a, b in sub] + [t_prop(*p) for p in props]
    sents.append(stmt_member(X, chain[0], True))
    if others and rng.random() < 0.5:
        Y = rng.choice([n for n in (EN_M + EN_F if lang == "en" else ZH_PETNAMES) if n != X])
        sents.append(stmt_member(Y, rng.choice(others), True))
    rng.shuffle(sents)
    ctx = ctx_layout(rng, lang, sents, numbered=False)
    # steps
    steps = []
    last = steps_chain_to if qkind != "cat" else D
    for i in range(last):
        a, b = chain[i], chain[i + 1]
        if lang == "en":
            pre = f"{X} is {a_an(sg(a))}" + (" (given)" if i == 0 else "")
            steps.append(rng.choice([f"{pre}, and every {sg(a)} is {a_an(sg(b))}, so {X} is {a_an(sg(b))}.",
                                     f"{pre}; all {pl(a)} are {pl(b)}, hence {X} is {a_an(sg(b))}."]))
        else:
            pre = f"{X}是{sg(a)}" + ("（已知）" if i == 0 else "")
            steps.append(rng.choice([f"{pre}，而{sg(a)}都是{sg(b)}，所以{X}是{sg(b)}。", f"{pre}；每个{sg(a)}都是{sg(b)}，因此{X}是{sg(b)}。"]))
    if qkind == "adj":
        c = chain[D]; s = true_sign
        if lang == "en":
            rule = f"every {sg(c)} is {adj(target)}" if s else f"no {sg(c)} is {adj(target)}"
            steps.append(f"Since {rule}, {X} is {'' if s else 'not '}{adj(target)}.")
        else:
            rule = f"{sg(c)}都是{adj(target)}" if s else f"{sg(c)}都不是{adj(target)}"
            steps.append(f"由于{rule}，{X}{'是' if s else '不是'}{adj(target)}。")
    elif qkind == "disj":
        c = chain[D]
        steps.append(f"Since no {sg(c)} is {a_an(sg(target))}, {X} is not {a_an(sg(target))}." if lang == "en"
                     else f"由于{sg(c)}都不是{sg(target)}，{X}不是{sg(target)}。")
    if D == 0 and not steps: return None
    if not gold:
        steps.append("So the statement is false." if lang == "en" else "因此该陈述为假。")
    q = _frame(rng, TF_FRAMES_EN if lang == "en" else TF_FRAMES_ZH, ctx, stmt)
    return mk("logic_deduction.ontology", lang, q, "tf", gold, steps, diff, meta=dict(depth=D + (qkind != "cat")))


# =========================================================================================================================
# monadic first-order model checking (FOLIO-like + syllogisms)
#   open formula: ("P",i) ("N",f) ("A",f,g) ("O",f,g) ("X",f,g) ("I",f,g) ("T",)
#   sentence: ("all", r, b)  ("some", r, b)  ("gnd", c, f)
# A model is a set of inhabited "types" (bitmask over the k predicates) plus a type per constant. Universal sentences restrict
# the allowed types, existential ones need one allowed type, ground ones need an allowed type per constant. Since new elements
# of any allowed type can always be added, this check is exact for these sentence shapes.
# =========================================================================================================================
def _cmp(f):
    op = f[0]
    if op == "P":
        i = f[1]; return lambda t: (t >> i) & 1 == 1
    if op == "T": return lambda t: True
    if op == "N":
        g = _cmp(f[1]); return lambda t: not g(t)
    a, b = _cmp(f[1]), _cmp(f[2])
    if op == "A": return lambda t: a(t) and b(t)
    if op == "O": return lambda t: a(t) or b(t)
    if op == "X": return lambda t: a(t) != b(t)
    if op == "I": return lambda t: (not a(t)) or b(t)
    raise ValueError(op)


def _neg_sent(s):
    if s[0] == "all": return ("some", s[1], ("N", s[2]))
    if s[0] == "some": return ("all", s[1], ("N", s[2]))
    return ("gnd", s[1], ("N", s[2]))


def _msat(sents, k):
    types = range(1 << k)
    alls = [_cmp(("I", s[1], s[2])) for s in sents if s[0] == "all"]
    A = [t for t in types if all(f(t) for f in alls)]
    if not A: return False
    for s in sents:
        if s[0] == "some":
            f = _cmp(("A", s[1], s[2]))
            if not any(f(t) for t in A): return False
    g = collections.defaultdict(list)
    for s in sents:
        if s[0] == "gnd": g[s[1]].append(_cmp(s[2]))
    for c, fs in g.items():
        if not any(all(f(t) for f in fs) for t in A): return False
    return True


def _label(prem, conc, k):
    """'True' / 'False' / 'Unknown' or None when the premises are inconsistent"""
    if not _msat(prem, k): return None
    t = not _msat(prem + [_neg_sent(conc)], k)
    f = not _msat(prem + [conc], k)
    if t and f: return None
    return "True" if t else ("False" if f else "Unknown")


# predicate pools: en (sg, pl, neg_sg, neg_pl), zh (vp, neg, rel)
_PEOPLE = [
    ("plays chess", "play chess", "does not play chess", "do not play chess", "下棋", "不下棋", "下棋的人"),
    ("drinks coffee", "drink coffee", "does not drink coffee", "do not drink coffee", "喝咖啡", "不喝咖啡", "喝咖啡的人"),
    ("owns a dog", "own a dog", "does not own a dog", "do not own a dog", "养狗", "不养狗", "养狗的人"),
    ("is a doctor", "are doctors", "is not a doctor", "are not doctors", "是医生", "不是医生", "医生"),
    ("is a teacher", "are teachers", "is not a teacher", "are not teachers", "是老师", "不是老师", "老师"),
    ("speaks French", "speak French", "does not speak French", "do not speak French", "会说法语", "不会说法语", "会说法语的人"),
    ("lives in the city", "live in the city", "does not live in the city", "do not live in the city", "住在城里", "不住在城里", "住在城里的人"),
    ("cycles to work", "cycle to work", "does not cycle to work", "do not cycle to work", "骑车上班", "不骑车上班", "骑车上班的人"),
    ("has a garden", "have a garden", "does not have a garden", "do not have a garden", "有花园", "没有花园", "有花园的人"),
    ("gets up early", "get up early", "does not get up early", "do not get up early", "早起", "不早起", "早起的人"),
    ("plays the piano", "play the piano", "does not play the piano", "do not play the piano", "弹钢琴", "不弹钢琴", "弹钢琴的人"),
    ("is a vegetarian", "are vegetarians", "is not a vegetarian", "are not vegetarians", "吃素", "不吃素", "吃素的人"),
    ("can swim", "can swim", "cannot swim", "cannot swim", "会游泳", "不会游泳", "会游泳的人"),
    ("writes novels", "write novels", "does not write novels", "do not write novels", "写小说", "不写小说", "写小说的人"),
    ("works night shifts", "work night shifts", "does not work night shifts", "do not work night shifts", "上夜班", "不上夜班", "上夜班的人"),
    ("drinks green tea", "drink green tea", "does not drink green tea", "do not drink green tea", "喝绿茶", "不喝绿茶", "喝绿茶的人"),
    ("owns a cat", "own a cat", "does not own a cat", "do not own a cat", "养猫", "不养猫", "养猫的人"),
    ("is a student", "are students", "is not a student", "are not students", "是学生", "不是学生", "学生"),
    ("travels abroad often", "travel abroad often", "does not travel abroad often", "do not travel abroad often", "经常出国旅行", "不常出国旅行", "经常出国旅行的人"),
    ("is a musician", "are musicians", "is not a musician", "are not musicians", "是音乐家", "不是音乐家", "音乐家"),
    ("likes hiking", "like hiking", "does not like hiking", "do not like hiking", "喜欢徒步", "不喜欢徒步", "喜欢徒步的人"),
    ("works in a hospital", "work in a hospital", "does not work in a hospital", "do not work in a hospital", "在医院工作", "不在医院工作", "在医院工作的人"),
    ("owns a car", "own a car", "does not own a car", "do not own a car", "有汽车", "没有汽车", "有汽车的人"),
    ("is a programmer", "are programmers", "is not a programmer", "are not programmers", "是程序员", "不是程序员", "程序员"),
    ("lives near the sea", "live near the sea", "does not live near the sea", "do not live near the sea", "住在海边", "不住在海边", "住在海边的人"),
    ("collects stamps", "collect stamps", "does not collect stamps", "do not collect stamps", "集邮", "不集邮", "集邮的人"),
    ("is a nurse", "are nurses", "is not a nurse", "are not nurses", "是护士", "不是护士", "护士"),
    ("bakes bread", "bake bread", "does not bake bread", "do not bake bread", "烤面包", "不烤面包", "烤面包的人"),
]
_ANIMALS = [
    ("can fly", "can fly", "cannot fly", "cannot fly", "会飞", "不会飞", "会飞的动物"),
    ("eats insects", "eat insects", "does not eat insects", "do not eat insects", "吃昆虫", "不吃昆虫", "吃昆虫的动物"),
    ("lives in water", "live in water", "does not live in water", "do not live in water", "生活在水中", "不生活在水中", "生活在水中的动物"),
    ("has fur", "have fur", "does not have fur", "do not have fur", "有皮毛", "没有皮毛", "有皮毛的动物"),
    ("lays eggs", "lay eggs", "does not lay eggs", "do not lay eggs", "产卵", "不产卵", "产卵的动物"),
    ("is active at night", "are active at night", "is not active at night", "are not active at night", "夜间活动", "不在夜间活动", "夜间活动的动物"),
    ("hibernates", "hibernate", "does not hibernate", "do not hibernate", "冬眠", "不冬眠", "冬眠的动物"),
    ("migrates", "migrate", "does not migrate", "do not migrate", "迁徙", "不迁徙", "迁徙的动物"),
    ("has stripes", "have stripes", "does not have stripes", "do not have stripes", "有条纹", "没有条纹", "有条纹的动物"),
    ("hunts other animals", "hunt other animals", "does not hunt other animals", "do not hunt other animals", "捕食其他动物", "不捕食其他动物", "捕食其他动物的动物"),
    ("lives in a zoo", "live in a zoo", "does not live in a zoo", "do not live in a zoo", "住在动物园", "不住在动物园", "住在动物园的动物"),
    ("eats grass", "eat grass", "does not eat grass", "do not eat grass", "吃草", "不吃草", "吃草的动物"),
    ("can climb trees", "can climb trees", "cannot climb trees", "cannot climb trees", "会爬树", "不会爬树", "会爬树的动物"),
    ("has a long tail", "have a long tail", "does not have a long tail", "do not have a long tail", "有长尾巴", "没有长尾巴", "有长尾巴的动物"),
    ("is venomous", "are venomous", "is not venomous", "are not venomous", "有毒", "没有毒", "有毒的动物"),
    ("sleeps during the day", "sleep during the day", "does not sleep during the day", "do not sleep during the day", "白天睡觉", "白天不睡觉", "白天睡觉的动物"),
]
_ANIMAL_NAMES_EN = "Rufus Biscuit Pepper Juniper Mango Shadow Nibbles Comet Pippin Ziggy Clover Marble Sprout Truffle Bramble Waffles".split()
_ANIMAL_NAMES_ZH = "豆豆 小黑 旺财 球球 糖糖 阿福 毛毛 点点 乐乐 花花 小白 咪咪 丁丁 果果 皮皮 团团 闪电 雪球 大黄 布丁".split()


class _FB:
    """sentence builder for one FOLIO-like instance (formula + rendered text)"""

    def __init__(self, rng, lang, animals, preds, consts, genders):
        self.r, self.l, self.an = rng, lang, animals
        self.P = preds  # list of pool tuples, index = local predicate id
        self.C = consts; self.G = genders

    # ---- phrase helpers
    def v(self, i, s=True, num="sg"):
        p = self.P[i]
        if self.l == "en":
            return (p[0] if s else p[2]) if num == "sg" else (p[1] if s else p[3])
        return p[4] if s else p[5]

    def rel(self, i, s=True):  # zh noun phrase "people who ..."
        p = self.P[i]
        if s: return p[6]
        return p[5] + ("的动物" if self.an else "的人")

    def who(self, kind):  # en restrictor heads
        a = self.an
        return {"every": "every animal that" if a else "everyone who", "all": "all animals that" if a else "all people who",
                "any": "any animal that" if a else "anyone who", "no": "no animal that" if a else "no one who",
                "some": "some animals that" if a else "some people who", "one": "at least one animal that" if a else "at least one person who",
                "notevery": "not every animal that" if a else "not everyone who", "only": "only animals that" if a else "only people who",
                "none": "none of the animals that" if a else "none of the people who"}[kind]

    def pr(self, c):
        return pron(self.l, self.G[c])

    # ---- sentences: return (formula, text)
    def all_(self, i, j, si=True, sj=True):
        f = ("all", ("P", i) if si else ("N", ("P", i)), ("P", j) if sj else ("N", ("P", j)))
        r = self.r
        if self.l == "en":
            vi = self.v(i, si)
            if sj:
                t = r.choice([f"{cap(self.who('every'))} {vi} {self.v(j)}.", f"{cap(self.who('all'))} {self.v(i, si, 'pl')} {self.v(j, True, 'pl')}.",
                              f"{cap(self.who('any'))} {vi} {self.v(j)}."])
            else:
                opts = [f"{cap(self.who('every'))} {vi} {self.v(j, False)}."]
                if si: opts += [f"{cap(self.who('no'))} {vi} {self.v(j)}.", f"{cap(self.who('none'))} {self.v(i, True, 'pl')} {self.v(j, True, 'pl')}."]
                t = r.choice(opts)
        else:
            R = self.rel(i, si)
            if sj:
                opts = [f"所有{R}都{self.v(j)}。", f"凡是{R}都{self.v(j)}。", f"{R}都{self.v(j)}。"]
                if si and not self.an: opts.append(f"只要一个人{self.v(i)}，这个人就{self.v(j)}。")
            else:
                opts = [f"{R}都{self.v(j, False)}。", f"任何{R}都{self.v(j, False)}。"]
                if si: opts.append(f"没有一个{R}{self.v(j)}。")
            t = r.choice(opts)
        return f, t

    def only(self, i, j):  # only i-people j  ==  all j -> i
        f = ("all", ("P", j), ("P", i))
        if self.l == "en":
            t = f"{cap(self.who('only'))} {self.v(i, True, 'pl')} {self.v(j, True, 'pl')}."
        else:
            t = f"只有{self.rel(i)}才{self.v(j)}。"
        return f, t

    def some(self, i, j, sj=True):
        f = ("some", ("P", i), ("P", j) if sj else ("N", ("P", j)))
        r = self.r
        if self.l == "en":
            if sj:
                t = r.choice([f"{cap(self.who('some'))} {self.v(i, True, 'pl')} {self.v(j, True, 'pl')}.",
                              f"{cap(self.who('one'))} {self.v(i)} also {self.v(j)}."])
            else:
                t = r.choice([f"{cap(self.who('some'))} {self.v(i, True, 'pl')} {self.v(j, False, 'pl')}.",
                              f"{cap(self.who('notevery'))} {self.v(i)} {self.v(j)}."])
        else:
            if sj:
                t = r.choice([f"有些{self.rel(i)}{self.v(j)}。", f"至少有一个{self.rel(i)}{self.v(j)}。"])
            else:
                t = r.choice([f"有些{self.rel(i)}{self.v(j, False)}。", f"并非所有{self.rel(i)}都{self.v(j)}。"])
        return f, t

    def all_or(self, i, j, k, excl):
        f = ("all", ("P", i), ("X" if excl else "O", ("P", j), ("P", k)))
        if self.l == "en":
            if excl: t = f"{cap(self.who('every'))} {self.v(i)} either {self.v(j)} or {self.v(k)}, but not both."
            else: t = f"{cap(self.who('every'))} {self.v(i)} {self.v(j)}, {self.v(k)}, or both."
        else:
            if excl: t = f"每个{self.rel(i)}要么{self.v(j)}，要么{self.v(k)}，但不会两者兼有。"
            else: t = f"每个{self.rel(i)}都{self.v(j)}或者{self.v(k)}（也可能两者兼有）。"
        return f, t

    def gnd(self, c, i, s=True):
        f = ("gnd", c, ("P", i) if s else ("N", ("P", i)))
        if self.l == "en": return f, f"{self.C[c]} {self.v(i, s)}."
        return f, f"{self.C[c]}{self.v(i, s)}。"

    def gor(self, c, i, j, excl):
        f = ("gnd", c, ("X" if excl else "O", ("P", i), ("P", j)))
        n = self.C[c]
        if self.l == "en":
            t = f"{n} either {self.v(i)} or {self.v(j)}, but not both." if excl else f"{n} {self.v(i)} or {self.v(j)}, or both."
        else:
            t = f"{n}要么{self.v(i)}，要么{self.v(j)}，但不会两者兼有。" if excl else f"{n}{self.v(i)}或者{self.v(j)}，也可能两者兼有。"
        return f, t

    def gif(self, c, i, j, si=True, sj=True):
        f = ("gnd", c, ("I", ("P", i) if si else ("N", ("P", i)), ("P", j) if sj else ("N", ("P", j))))
        n = self.C[c]
        if self.l == "en": return f, f"If {n} {self.v(i, si)}, then {self.pr(c)} {self.v(j, sj)}."
        return f, f"如果{n}{self.v(i, si)}，那么{self.pr(c)}{self.v(j, sj)}。"

    def gand(self, c, i, j, si=True, sj=True):
        f = ("gnd", c, ("A", ("P", i) if si else ("N", ("P", i)), ("P", j) if sj else ("N", ("P", j))))
        n = self.C[c]
        if self.l == "en": return f, f"{n} {self.v(i, si)} and {self.v(j, sj)}."
        return f, f"{n}{self.v(i, si)}，而且{self.v(j, sj)}。"

    # literal text without period
    def lit(self, c, i, s=True):
        return f"{self.C[c]} {self.v(i, s)}" if self.l == "en" else f"{self.C[c]}{self.v(i, s)}"


FOL_FRAMES_EN = [
    "Premises:\n{p}\n\nConclusion: {c}\n\nGiven the premises, is the conclusion true, false, or uncertain?",
    "{p}\n\nBased only on these statements, what is the status of the following claim? {c}",
    "Consider the premises below.\n{p}\n\nDoes the conclusion \"{c0}\" follow from them, contradict them, or neither?",
    "Statements:\n{p}\n\nProposed conclusion: {c}\nAssess the conclusion against the statements.",
    "Here is what we know:\n{p}\n\nIs it true, false, or undetermined that {c1}?",
    "Read the premises and evaluate the conclusion.\n{p}\nConclusion: {c}",
    "Assume all of the following are true.\n{p}\n\nWhat can be said about this statement: {c}",
]
FOL_FRAMES_ZH = [
    "前提：\n{p}\n\n结论：{c}\n\n根据这些前提，结论是真、是假，还是不确定？",
    "{p}\n\n仅依据上述陈述，下面这个说法的真假情况如何？{c}",
    "请看以下前提。\n{p}\n\n结论“{c0}”是能由前提推出、与前提矛盾，还是两者都不是？",
    "已知陈述：\n{p}\n\n待检验的结论：{c}\n请对照已知陈述评估这个结论。",
    "我们知道：\n{p}\n\n“{c0}”是真的、假的，还是无法确定？",
    "阅读前提并评价结论。\n{p}\n结论：{c}",
    "假设下列陈述全部成立。\n{p}\n\n对于“{c0}”这一说法，能得出什么判断？",
]

_UNK_END_EN = ["So the premises neither prove nor refute the conclusion.", "Hence the conclusion cannot be settled from the premises.",
               "Both outcomes remain consistent with the premises, so the conclusion is undetermined."]
_UNK_END_ZH = ["所以前提既不能证明也不能否定这个结论。", "因此仅凭前提无法判定该结论。", "两种情况都与前提相容，所以结论无法确定。"]


def g_folio(rng, lang):
    diff = pick_diff(rng)
    animals = rng.random() < 0.3
    pool = _ANIMALS if animals else _PEOPLE
    npred = 7
    pidx = rng.sample(range(len(pool)), npred)
    preds = [pool[i] for i in pidx]
    if animals:
        cn = rng.sample(_ANIMAL_NAMES_EN if lang == "en" else _ANIMAL_NAMES_ZH, 2); gs = ["n", "n"]
    else:
        cn, gs = person_names(rng, lang, 2)
        if cn is None: return None
    B = _FB(rng, lang, animals, preds, cn, gs)
    en = lang == "en"
    prem, steps = [], []
    target = rng.choice(["True", "False", "Unknown"])
    used = set()
    pattern = rng.choice(["chain", "chain", "univ", "unk"]) if target != "Unknown" else "unk"
    if target != "Unknown" and pattern == "unk": pattern = "chain"
    L = 1 if diff == "easy" else (rng.choice([2, 3]) if diff == "medium" else rng.choice([3, 4]))
    c = 0; nm = cn[0]; pr = B.pr(0)
    if pattern == "chain":
        cur, cs = 0, True; nxt = 1
        if rng.random() < 0.3 and diff != "easy":
            x = nxt; nxt += 1
            prem += [B.gor(c, cur, x, rng.random() < 0.5), B.gnd(c, x, False)]
            steps.append(f"{nm} {B.v(cur)} or {B.v(x)}; {pr} {B.v(x, False)}, so {pr} {B.v(cur)}." if en else
                         f"{nm}{B.v(cur)}或者{B.v(x)}；{pr}{B.v(x, False)}，所以{pr}{B.v(cur)}。")
        else:
            prem.append(B.gnd(c, cur, True))
        for _ in range(L):
            j = nxt; nxt += 1
            if cs:
                kind = rng.choice(["all", "all", "no", "only", "if"])
                if kind == "all":
                    prem.append(B.all_(cur, j)); ns = True
                    st = (f"{B.lit(c, cur)}, and {B.who('every')} {B.v(cur)} {B.v(j)}, so {B.lit(c, j)}." if en else
                          f"{B.lit(c, cur)}，而{B.rel(cur)}都{B.v(j)}，所以{B.lit(c, j)}。")
                elif kind == "no":
                    prem.append(B.all_(cur, j, True, False)); ns = False
                    st = (f"Because {B.lit(c, cur)} and {B.who('no')} {B.v(cur)} {B.v(j)}, {B.lit(c, j, False)}." if en else
                          f"因为{B.lit(c, cur)}，而{B.rel(cur)}都{B.v(j, False)}，所以{B.lit(c, j, False)}。")
                elif kind == "only":
                    prem.append(B.only(j, cur)); ns = True
                    st = (f"{cap(B.who('only'))} {B.v(j, True, 'pl')} {B.v(cur, True, 'pl')}; since {B.lit(c, cur)}, {pr} {B.v(j)}." if en else
                          f"只有{B.rel(j)}才{B.v(cur)}；既然{B.lit(c, cur)}，{pr}一定{B.v(j)}。")
                else:
                    prem.append(B.gif(c, cur, j)); ns = True
                    st = (f"Since {B.lit(c, cur)}, the conditional about {nm} gives that {pr} {B.v(j)}." if en else
                          f"既然{B.lit(c, cur)}，由关于{nm}的条件句可知{pr}{B.v(j)}。")
            else:
                kind = rng.choice(["mt", "or", "negr"])
                if kind == "mt":
                    prem.append(B.all_(j, cur)); ns = False
                    st = (f"{cap(B.who('every'))} {B.v(j)} {B.v(cur)}, but {B.lit(c, cur, False)}; so {B.lit(c, j, False)}." if en else
                          f"{B.rel(j)}都{B.v(cur)}，但{B.lit(c, cur, False)}，所以{B.lit(c, j, False)}。")
                elif kind == "or":
                    prem.append(B.gor(c, cur, j, rng.random() < 0.5)); ns = True
                    st = (f"{nm} {B.v(cur)} or {B.v(j)}; {pr} {B.v(cur, False)}, so {pr} {B.v(j)}." if en else
                          f"{nm}{B.v(cur)}或者{B.v(j)}；{pr}{B.v(cur, False)}，所以{pr}{B.v(j)}。")
                else:
                    prem.append(B.all_(cur, j, False, True)); ns = True
                    st = (f"{B.lit(c, cur, False)}, and {B.who('every')} {B.v(cur, False)} {B.v(j)}; so {B.lit(c, j)}." if en else
                          f"{B.lit(c, cur, False)}，而{B.rel(cur, False)}都{B.v(j)}，所以{B.lit(c, j)}。")
            steps.append(st); cur, cs = j, ns
        if target == "True":
            conc = B.gnd(c, cur, cs)
        else:
            conc = B.gnd(c, cur, not cs)
            steps.append(f"This is the opposite of the conclusion, so the conclusion is false." if en else "这与结论相反，所以结论为假。")
        used = set(range(nxt))
    elif pattern == "univ":
        n = 2 if diff == "easy" else rng.choice([2, 3])
        sg = [True] * n
        if rng.random() < 0.4: sg[-1] = False
        ex = rng.random() < 0.4  # existential version
        for t in range(n):
            prem.append(B.all_(t, t + 1, True, sg[t]))
        last, ls = n, sg[-1]
        if en:
            st = f"{cap(B.who('every'))} {B.v(0)} {B.v(1)}"
            for t in range(1, n):
                st += f", and {B.who('every') if sg[t] else B.who('no')} {B.v(t)} {B.v(t + 1)}"
            st += f"; so {B.who('every')} {B.v(0)} {B.v(last, ls)}."
        else:
            st = f"{B.rel(0)}都{B.v(1)}"
            for t in range(1, n):
                st += f"，{B.rel(t)}都{B.v(t + 1, sg[t])}"
            st += f"，所以{B.rel(0)}都{B.v(last, ls)}。"
        steps.append(st)
        if ex:
            h = n + 1
            prem.append(B.some(h, 0))
            steps.append(f"Some of those who {B.v(h, True, 'pl')} {B.v(0, True, 'pl')}, and each of them {B.v(last, ls)}." if en else
                         f"有些{B.rel(h)}{B.v(0)}，而这些人都{B.v(last, ls)}。".replace("这些人", "这些动物" if animals else "这些人"))
            if target == "True":
                conc = B.some(h, last, ls)
            else:
                conc = B.all_(h, last, True, not ls)
                steps.append("So the conclusion is false." if en else "所以结论为假。")
            used = set(range(n + 2))
        else:
            if target == "True":
                conc = B.all_(0, last, True, ls)
            else:
                conc = B.some(0, last, not ls)
                steps.append("Nobody can be an exception, so the conclusion is false." if en else "不可能有例外，所以结论为假。")
            used = set(range(n + 1))
    else:  # unknown patterns
        kind = rng.choice(["affirm", "deny", "somesome", "someall", "incl", "unrel"])
        if kind == "affirm":
            prem += [B.all_(0, 1), B.gnd(c, 1)]
            conc = B.gnd(c, 0, rng.random() < 0.5)
            steps.append(f"The rule only goes one way: {B.who('every')} {B.v(0)} {B.v(1)}. Knowing that {B.lit(c, 1)} does not tell us whether {pr} {B.v(0)}." if en else
                         f"规则只说明{B.rel(0)}都{B.v(1)}，反过来不成立；知道{B.lit(c, 1)}，并不能判断{pr}是否{B.v(0)}。")
            used = {0, 1}
        elif kind == "deny":
            prem += [B.all_(0, 1), B.gnd(c, 0, False)]
            conc = B.gnd(c, 1, rng.random() < 0.5)
            steps.append(f"{B.lit(c, 0, False)}, so the rule about those who {B.v(0, True, 'pl')} says nothing about {B.C[c]}." if en else
                         f"{B.lit(c, 0, False)}，所以关于{B.rel(0)}的规则对{nm}不适用。")
            steps.append(f"No other premise settles whether {pr} {B.v(1)}." if en else f"也没有其他前提能确定{pr}是否{B.v(1)}。")
            used = {0, 1}
        elif kind == "somesome":
            prem += [B.some(0, 1), B.some(1, 2)]
            conc = B.some(0, 2)
            steps.append(f"The ones who {B.v(0, True, 'pl')} and {B.v(1, True, 'pl')} need not be the ones who {B.v(1, True, 'pl')} and {B.v(2, True, 'pl')}." if en else
                         f"既{B.v(0)}又{B.v(1)}的那些个体，不一定就是既{B.v(1)}又{B.v(2)}的那些。")
            used = {0, 1, 2}
        elif kind == "someall":
            prem += [B.some(0, 1), B.all_(1, 2)]
            conc = B.all_(0, 2)
            steps.append(f"The premises only show that some who {B.v(0, True, 'pl')} {B.v(1, True, 'pl')}, and those {B.v(2, True, 'pl')}; nothing is said about the others who {B.v(0, True, 'pl')}." if en else
                         f"前提只说明有些{B.rel(0)}{B.v(1)}，而这些{'动物' if animals else '人'}{B.v(2)}；对其余{B.rel(0)}则没有任何限制。")
            used = {0, 1, 2}
        elif kind == "incl":
            prem += [B.gor(c, 0, 1, False), B.gnd(c, 0)]
            conc = B.gnd(c, 1, rng.random() < 0.5)
            steps.append(f"Since {B.lit(c, 0)}, the \"or\" premise is already satisfied, so it says nothing about whether {pr} {B.v(1)}." if en else
                         f"{B.lit(c, 0)}已经使“或者”那条前提成立，因此它无法说明{pr}是否{B.v(1)}。")
            used = {0, 1}
        else:
            prem += [B.gnd(c, 0), B.all_(0, 1)]
            conc = B.gnd(c, 2, rng.random() < 0.5)
            steps.append(f"From the premises, {B.lit(c, 0)} and therefore {pr} {B.v(1)}, but no premise links this to whether {pr} {B.v(2)}." if en else
                         f"由前提可知{B.lit(c, 0)}，进而{pr}{B.v(1)}，但没有任何前提把这些和{pr}是否{B.v(2)}联系起来。")
            used = {0, 1, 2}
        steps.append(rng.choice(_UNK_END_EN if en else _UNK_END_ZH))
    # distractors
    free = [i for i in range(npred) if i not in used]
    nd = 0 if diff == "easy" else rng.randint(1, 3)
    for _ in range(nd):
        if len(free) < 2: break
        a, b = rng.sample(free, 2)
        kind = rng.random()
        if kind < 0.35: prem.append(B.all_(a, b, True, rng.random() < 0.7))
        elif kind < 0.6: prem.append(B.gnd(1, a, rng.random() < 0.6))
        elif kind < 0.8: prem.append(B.some(a, b, rng.random() < 0.7))
        else: prem.append(B.gnd(c, a, rng.random() < 0.6))
    lab = _label([f for f, _ in prem], conc[0], npred)
    if lab != target: return None
    texts = [t for _, t in prem]
    rng.shuffle(texts)
    ptxt = ctx_layout(rng, lang, texts, numbered=rng.random() < 0.5)
    ct = conc[1]; c0 = ct.rstrip("。."); c1 = c0
    if en and not any(c0.startswith(x) for x in cn): c1 = c0[0].lower() + c0[1:]
    q = rng.choice(FOL_FRAMES_EN if en else FOL_FRAMES_ZH).format(p=ptxt, c=ct, c0=c0, c1=c1)
    return mk("logic_deduction.folio", lang, q, "tfu", target, steps, diff, meta=dict(pattern=pattern))


# =========================================================================================================================
# logic_deduction.syllogism (yesno)
# =========================================================================================================================
SYL_TERMS = [("painter", "painters", "画家"), ("athlete", "athletes", "运动员"), ("vegetarian", "vegetarians", "素食者"),
             ("chess player", "chess players", "棋手"), ("doctor", "doctors", "医生"), ("early riser", "early risers", "早起的人"),
             ("gardener", "gardeners", "园丁"), ("cyclist", "cyclists", "骑行者"), ("poet", "poets", "诗人"), ("engineer", "engineers", "工程师"),
             ("baker", "bakers", "面包师"), ("pilot", "pilots", "飞行员"), ("student", "students", "学生"), ("swimmer", "swimmers", "游泳者"),
             ("violinist", "violinists", "小提琴手"), ("farmer", "farmers", "农民"), ("tourist", "tourists", "游客"), ("collector", "collectors", "收藏家"),
             ("dancer", "dancers", "舞者"), ("novelist", "novelists", "小说家"), ("sailor", "sailors", "水手"), ("chemist", "chemists", "化学家"),
             ("runner", "runners", "长跑爱好者"), ("singer", "singers", "歌手"), ("teacher", "teachers", "教师"), ("lawyer", "lawyers", "律师"),
             ("carpenter", "carpenters", "木匠"), ("photographer", "photographers", "摄影师"), ("hiker", "hikers", "徒步者"),
             ("beekeeper", "beekeepers", "养蜂人"), ("translator", "translators", "翻译"), ("volunteer", "volunteers", "志愿者"),
             ("night owl", "night owls", "夜猫子"), ("tea lover", "tea lovers", "爱喝茶的人"), ("cat owner", "cat owners", "养猫的人"),
             ("musician", "musicians", "音乐人"), ("climber", "climbers", "攀岩者"), ("knitter", "knitters", "编织爱好者")]
_SYL_FORMS = "AEIO"


def _syl_sent(form, x, y):
    P = lambda i: ("P", i)
    return {"A": ("all", P(x), P(y)), "E": ("all", P(x), ("N", P(y))), "I": ("some", P(x), P(y)),
            "O": ("some", P(x), ("N", P(y)))}[form]


def _syl_text(rng, lang, form, X, Y, sgX, sgY):
    if lang == "en":
        return rng.choice({"A": [f"All {X} are {Y}.", f"Every {sgX} is {a_an(sgY)}."],
                           "E": [f"No {X} are {Y}.", f"No {sgX} is {a_an(sgY)}.", f"None of the {X} are {Y}."],
                           "I": [f"Some {X} are {Y}.", f"At least one {sgX} is {a_an(sgY)}."],
                           "O": [f"Some {X} are not {Y}.", f"Not every {sgX} is {a_an(sgY)}.", f"At least one {sgX} is not {a_an(sgY)}."]}[form])
    return rng.choice({"A": [f"所有{X}都是{Y}。", f"凡是{X}都是{Y}。", f"每个{X}都是{Y}。"],
                       "E": [f"{X}都不是{Y}。", f"没有一个{X}是{Y}。", f"所有{X}都不是{Y}。"],
                       "I": [f"有些{X}是{Y}。", f"至少有一个{X}是{Y}。", f"有的{X}是{Y}。"],
                       "O": [f"有些{X}不是{Y}。", f"并非所有{X}都是{Y}。", f"有的{X}不是{Y}。"]}[form])


def _syl_short(lang, form, X, Y):
    if lang == "en":
        return {"A": f"all {X} are {Y}", "E": f"no {X} are {Y}", "I": f"some {X} are {Y}", "O": f"some {X} are not {Y}"}[form]
    return {"A": f"所有{X}都是{Y}", "E": f"{X}都不是{Y}", "I": f"有些{X}是{Y}", "O": f"有些{X}不是{Y}"}[form]


def _syl_derive(prems, goal):
    """sound forward closure with the classical valid moods (modern semantics). returns derivation list or None"""
    have = {p: None for p in prems}
    for _ in range(4):
        new = {}
        for (f, x, y) in list(have):
            if f in "EI" and (f, y, x) not in have: new[(f, y, x)] = ("conv", (f, x, y))
        for a in list(have):
            for b in list(have):
                fa, x, y = a; fb, y2, z = b
                if fa == "A" and fb == "A" and y == y2 and x != z: new.setdefault(("A", x, z), ("AA", a, b))
                if fa == "A" and fb == "E" and y == y2 and x != z: new.setdefault(("E", x, z), ("AE", a, b))
                if fa == "I" and fb == "A" and y == y2 and x != z: new.setdefault(("I", x, z), ("IA", a, b))
                if fa == "I" and fb == "E" and y == y2 and x != z: new.setdefault(("O", x, z), ("IE", a, b))
                # Baroco: O(x,y), A(z,y) -> O(x,z)
                if fa == "O" and fb == "A" and z == y and a[1] != b[1]: new.setdefault(("O", a[1], b[1]), ("Baroco", a, b))
                # Bocardo: O(y,z), A(y,x) -> O(x,z)
                if fa == "O" and fb == "A" and a[1] == b[1] and b[2] != a[2]: new.setdefault(("O", b[2], a[2]), ("Bocardo", a, b))
        added = False
        for k, v in new.items():
            if k not in have: have[k] = v; added = True
        if goal in have: break
        if not added: break
    if goal not in have: return None
    order = []

    def walk(s):
        if have[s] is None or s in order: return
        for sub in have[s][1:]: walk(sub)
        order.append(s)
    walk(goal)
    return [(s, have[s]) for s in order]


def _syl_step(lang, s, why, T):
    rule, *srcs = why
    sh = lambda st: _syl_short(lang, st[0], T[st[1]], T[st[2]])
    f, x, y = s
    if lang == "en":
        if rule == "conv": return cap(f"{sh(srcs[0])}, so {sh(s)}.")
        if rule in ("AA", "AE"): return cap(f"{sh(srcs[0])} and {sh(srcs[1])}, so {sh(s)}.")
        if rule == "IA": return cap(f"{sh(srcs[0])}, and {sh(srcs[1])}; those {T[x]} are therefore {T[y]}, so {sh(s)}.")
        if rule == "IE": return cap(f"{sh(srcs[0])}, and {sh(srcs[1])}; so {sh(s)}.")
        if rule == "Baroco": return cap(f"{sh(srcs[0])}, while {sh(srcs[1])}; those {T[x]} cannot be {T[y]}, so {sh(s)}.")
        return cap(f"{sh(srcs[0])}, and {sh(srcs[1])}; so {sh(s)}.")
    if rule == "conv": return f"{sh(srcs[0])}，所以{sh(s)}。"
    if rule in ("AA", "AE"): return f"{sh(srcs[0])}，且{sh(srcs[1])}，所以{sh(s)}。"
    if rule == "IA": return f"{sh(srcs[0])}，而{sh(srcs[1])}，这些{T[x]}因此也是{T[y]}，所以{sh(s)}。"
    if rule == "Baroco": return f"{sh(srcs[0])}，而{sh(srcs[1])}，这些{T[x]}不可能是{T[y]}，所以{sh(s)}。"
    return f"{sh(srcs[0])}，而{sh(srcs[1])}，所以{sh(s)}。"


def _syl_counter(prem_s, conc_s, lang, Tsg):
    """smallest set of inhabited types (each term non-empty) making premises true and conclusion false"""
    for size in range(1, 5):
        for combo in itertools.combinations(range(8), size):
            ok = all(any((t >> i) & 1 for t in combo) for i in range(3))
            if not ok: continue
            if _holds_in(prem_s, combo) and not _holds_in([conc_s], combo):
                descs = []
                for t in combo:
                    ins = [Tsg[i] for i in range(3) if (t >> i) & 1]
                    outs = [Tsg[i] for i in range(3) if not (t >> i) & 1]
                    if lang == "en":
                        d = (a_an(" and ".join(ins)) if ins else "something that is none of the three")
                        if ins and outs: d += " (not " + " or ".join(a_an(w) for w in outs) + ")"
                    else:
                        d = "一个" + ("是" + "、".join(ins) if ins else "三者都不是") + ("，但不是" + "或".join(outs) if ins and outs else "") + "的个体"
                    descs.append(d)
                return descs
    return None


def _holds_in(sents, types):
    for s in sents:
        if s[0] == "all":
            f = _cmp(("I", s[1], s[2]))
            if not all(f(t) for t in types): return False
        else:
            f = _cmp(("A", s[1], s[2]))
            if not any(f(t) for t in types): return False
    return True


SYL_FRAMES_EN = [
    "Premise 1: {p1}\nPremise 2: {p2}\nConclusion: {c}\n\nDoes the conclusion necessarily follow from the two premises?",
    "{p1} {p2} Therefore, {c0}.\n\nIs this a valid argument?",
    "Suppose both of these are true: \"{p1s}\" and \"{p2s}\". Must it then be true that {c0}?",
    "Here is an argument.\n- {p1}\n- {p2}\nSo: {c}\nIs the reasoning logically valid?",
    "Given that {p1l} and that {p2l}, is it guaranteed that {c0}?",
    "Argument: {p1} {p2} Hence {c0}.\nDo the premises force the conclusion?",
]
SYL_FRAMES_ZH = [
    "前提一：{p1}\n前提二：{p2}\n结论：{c}\n\n这个结论是否必然由两个前提推出？",
    "{p1}{p2}所以，{c0}。\n\n这个论证有效吗？",
    "假设“{p1s}”和“{p2s}”都成立，那么“{c0}”是否一定成立？",
    "下面是一个论证：\n- {p1}\n- {p2}\n因此：{c}\n这个推理在逻辑上有效吗？",
    "已知{p1s}，又知{p2s}，能否必然得出“{c0}”？",
    "论证：{p1}{p2}由此可知，{c0}。\n前提能保证结论成立吗？",
]


def g_syllogism(rng, lang):
    diff = pick_diff(rng, 0.2, 0.4)
    terms = []
    pool = list(SYL_TERMS)
    while len(terms) < 3:
        if rng.random() < 0.35:
            t = _inv_en(rng) if lang == "en" else _inv_zh(rng)
            t = (t[0], t[1], t[2])
        else:
            t = rng.choice(pool)
        key = t[0] if lang == "en" else t[2]
        if key in [x[0] if lang == "en" else x[2] for x in terms]: continue
        terms.append(t)
    S, M, P = 0, 1, 2
    if lang == "en":
        T = [t[1] for t in terms]; Tsg = [t[0] for t in terms]
    else:
        T = [t[2] for t in terms]; Tsg = T
    p1 = (rng.choice(_SYL_FORMS),) + ((M, P) if rng.random() < 0.6 else (P, M))
    p2 = (rng.choice(_SYL_FORMS),) + ((S, M) if rng.random() < 0.6 else (M, S))
    prems = [p1, p2]
    ps = [_syl_sent(*p) for p in prems]
    cands = []
    for f in _SYL_FORMS:
        for (x, y) in ((S, P), (P, S)):
            cs = _syl_sent(f, x, y)
            modern = _label(ps, cs, 3)
            trad = _label(ps + [("some", ("P", i), ("T",)) for i in range(3)], cs, 3)
            if modern is None or trad is None: continue
            cands.append(((f, x, y), modern == "True", trad == "True"))
    want_valid = rng.random() < 0.7
    pool_c = [c for c in cands if c[1] == c[2] and c[1] == want_valid]
    if not pool_c: return None
    conc, valid, _ = rng.choice(pool_c)
    if valid:
        der = _syl_derive(prems, conc)
        if der is None: return None
        steps = [_syl_step(lang, s, why, T) for s, why in der]
    else:
        cx = _syl_counter(ps, _syl_sent(*conc), lang, Tsg)
        if cx is None: return None
        if lang == "en":
            steps = [f"Counterexample: let the only things be {'; and '.join(cx)}.",
                     "Then both premises hold but the conclusion fails, so it does not follow."]
        else:
            steps = [f"反例：假设世界上只有这样几类个体：{'；'.join(cx)}。", "这时两个前提都成立，但结论不成立，所以结论推不出来。"]
    if rng.random() < 0.5: prems = prems[::-1]
    pt = [_syl_text(rng, lang, f, T[x], T[y], Tsg[x], Tsg[y]) for f, x, y in prems]
    ct = _syl_text(rng, lang, conc[0], T[conc[1]], T[conc[2]], Tsg[conc[1]], Tsg[conc[2]])
    c0 = ct.rstrip("。.")
    if lang == "en": c0 = c0[0].lower() + c0[1:]
    low = lambda s: (s[0].lower() + s[1:]).rstrip(".") if lang == "en" else s
    q = rng.choice(SYL_FRAMES_EN if lang == "en" else SYL_FRAMES_ZH).format(p1=pt[0], p2=pt[1], c=ct, c0=c0, p1l=low(pt[0]), p2l=low(pt[1]), p1s=pt[0].rstrip("。."), p2s=pt[1].rstrip("。."))
    return mk("logic_deduction.syllogism", lang, q, "yesno", bool(valid), steps, diff if valid or diff != "easy" else "medium",
              meta=dict(mood="".join([prems[0][0], prems[1][0], conc[0]])))


# =========================================================================================================================
# kinship.relation (text) / kinship.relation_mc (mc)
#   chain A=N0 -e1-> N1 -e2-> ... -> Nk=B ; edge (type, gender of target, age of target vs source for siblings)
#   types: P parent, C child, S sibling, W spouse. Only compositions whose term is determined are generated.
# =========================================================================================================================
_EN_TERMS = {("P",): ("father", "mother"), ("C",): ("son", "daughter"), ("S",): ("brother", "sister"), ("W",): ("husband", "wife"),
             ("P", "P"): ("grandfather", "grandmother"), ("C", "C"): ("grandson", "granddaughter"),
             ("P", "P", "P"): ("great-grandfather", "great-grandmother"), ("C", "C", "C"): ("great-grandson", "great-granddaughter"),
             ("P", "P", "P", "P"): ("great-great-grandfather", "great-great-grandmother"),
             ("C", "C", "C", "C"): ("great-great-grandson", "great-great-granddaughter"),
             ("P", "S"): ("uncle", "aunt"), ("S", "C"): ("nephew", "niece"), ("P", "S", "C"): ("cousin", "cousin"),
             ("P", "P", "S"): ("great-uncle", "great-aunt"), ("S", "C", "C"): ("grandnephew", "grandniece"),
             ("P", "S", "W"): ("uncle", "aunt"), ("W", "P"): ("father-in-law", "mother-in-law"),
             ("C", "W"): ("son-in-law", "daughter-in-law"), ("S", "W"): ("brother-in-law", "sister-in-law"),
             ("W", "S"): ("brother-in-law", "sister-in-law")}
_EN_ALIAS = {"father": ["dad"], "mother": ["mom", "mum"], "grandfather": ["grandpa", "granddad"], "grandmother": ["grandma", "granny"],
             "great-uncle": ["granduncle", "great uncle", "grand-uncle"], "great-aunt": ["grandaunt", "great aunt", "grand-aunt"],
             "grandnephew": ["great-nephew", "great nephew", "grand-nephew"], "grandniece": ["great-niece", "great niece", "grand-niece"],
             "cousin": ["first cousin"], "great-grandfather": ["great grandfather"], "great-grandmother": ["great grandmother"],
             "great-grandson": ["great grandson"], "great-granddaughter": ["great granddaughter"]}
_EN_GROUPS = [["father", "mother", "son", "daughter", "husband", "wife", "brother", "sister"],
              ["grandfather", "grandmother", "grandson", "granddaughter", "great-grandfather", "great-grandson"],
              ["uncle", "aunt", "nephew", "niece", "cousin", "great-uncle", "great-aunt", "grandnephew", "grandniece"],
              ["father-in-law", "mother-in-law", "son-in-law", "daughter-in-law", "brother-in-law", "sister-in-law"]]
_ZH_GROUPS = [["父亲", "母亲", "儿子", "女儿", "丈夫", "妻子"], ["哥哥", "弟弟", "姐姐", "妹妹"], ["爷爷", "奶奶", "外公", "外婆"],
              ["孙子", "孙女", "外孙", "外孙女"], ["伯父", "叔叔", "姑姑", "舅舅", "姨妈", "伯母", "婶婶", "姑父", "舅妈", "姨父"],
              ["侄子", "侄女", "外甥", "外甥女"], ["岳父", "岳母", "公公", "婆婆"], ["儿媳", "女婿"], ["嫂子", "弟媳", "姐夫", "妹夫"],
              ["堂哥", "堂弟", "堂姐", "堂妹", "表哥", "表弟", "表姐", "表妹"], ["曾祖父", "曾祖母", "曾孙", "曾孙女"]]


def _en_term(seq):
    t = tuple(x[0] for x in seq)
    if t not in _EN_TERMS: return None
    w = _EN_TERMS[t][0 if seq[-1][1] == "m" else 1]
    al = list(_EN_ALIAS.get(w, []))
    if t == ("P", "S", "W"): al.append(w + " by marriage")
    return w, al


def _zh_term(seq, cousin_older=None):
    t = tuple(x[0] for x in seq); g = [x[1] for x in seq]; a = [x[2] for x in seq]
    m = lambda i: g[i] == "m"
    if t == ("P",): return ("父亲", ["爸爸"]) if m(0) else ("母亲", ["妈妈"])
    if t == ("C",): return ("儿子", []) if m(0) else ("女儿", [])
    if t == ("S",): return {("m", "o"): ("哥哥", []), ("m", "y"): ("弟弟", []), ("f", "o"): ("姐姐", []), ("f", "y"): ("妹妹", [])}[(g[0], a[0])]
    if t == ("W",): return ("丈夫", ["老公", "先生"]) if m(0) else ("妻子", ["老婆", "太太"])
    if t == ("P", "P"):
        if m(0): return ("爷爷", ["祖父"]) if m(1) else ("奶奶", ["祖母"])
        return ("外公", ["外祖父", "姥爷"]) if m(1) else ("外婆", ["外祖母", "姥姥"])
    if t == ("C", "C"):
        if m(0): return ("孙子", []) if m(1) else ("孙女", [])
        return ("外孙", []) if m(1) else ("外孙女", [])
    if t == ("P", "S"):
        if m(0):
            if m(1): return ("伯父", ["伯伯", "大伯"]) if a[1] == "o" else ("叔叔", ["叔父"])
            return ("姑姑", ["姑妈", "姑母"])
        if m(1): return ("舅舅", ["舅父"])
        return ("姨妈", ["姨母", "大姨" if a[1] == "o" else "小姨"])
    if t == ("S", "C"):
        if m(0): return ("侄子", []) if m(1) else ("侄女", [])
        return ("外甥", []) if m(1) else ("外甥女", [])
    if t == ("P", "S", "W"):
        if m(0):
            if m(1): return ("伯母", ["伯娘"]) if a[1] == "o" else ("婶婶", ["婶母", "婶子"])
            return ("姑父", ["姑丈"])
        return ("舅妈", ["舅母"]) if m(1) else ("姨父", ["姨丈"])
    if t == ("W", "P"):
        if not m(0): return ("岳父", ["丈人"]) if m(1) else ("岳母", ["丈母娘"])
        return ("公公", []) if m(1) else ("婆婆", [])
    if t == ("C", "W"): return ("儿媳", ["儿媳妇"]) if m(0) else ("女婿", [])
    if t == ("S", "W"):
        if m(0): return ("嫂子", ["嫂嫂"]) if a[0] == "o" else ("弟媳", ["弟妹"])
        return ("姐夫", []) if a[0] == "o" else ("妹夫", [])
    if t == ("P", "S", "C"):
        if cousin_older is None: return None
        pre = "堂" if (m(0) and m(1)) else "表"
        return pre + {(True, True): "哥", (True, False): "弟", (False, True): "姐", (False, False): "妹"}[(m(2), cousin_older)], []
    if t == ("P", "P", "P") and m(0) and m(1): return ("曾祖父", ["太爷爷"]) if m(2) else ("曾祖母", ["太奶奶"])
    if t == ("C", "C", "C") and m(0) and m(1): return ("曾孙", []) if m(2) else ("曾孙女", [])
    return None


def _edge_word(lang, t, g, a, rng=None):
    if lang == "en":
        return {"P": ("father", "mother"), "C": ("son", "daughter"), "S": ("brother", "sister"), "W": ("husband", "wife")}[t][g != "m"]
    if t == "P":
        w = ("父亲", "母亲")[g != "m"]
        if rng is not None and rng.random() < 0.3: w = ("爸爸", "妈妈")[g != "m"]
        return w
    if t == "C": return ("儿子", "女儿")[g != "m"]
    if t == "W": return ("丈夫", "妻子")[g != "m"]
    return {("m", "o"): "哥哥", ("m", "y"): "弟弟", ("f", "o"): "姐姐", ("f", "y"): "妹妹"}[(g, a)]


_KIN_TEMPL = {  # (all common to both langs) en: subject X, pronoun P, relation r, object Y
    "en": [("{Y} is {X}'s {r}.", False), ("{X} went for a walk with {P} {r}, {Y}.", True), ("{X} phoned {P} {r} {Y} last night.", True),
           ("{X} and {P} {r} {Y} cooked dinner together.", True), ("{X} visited {P} {r} {Y} over the weekend.", True),
           ("{X} borrowed a bicycle from {P} {r} {Y}.", True), ("{X} bought a scarf for {P} {r} {Y}.", True),
           ("{Y}, {X}'s {r}, helped {X} move house.", False), ("{X} often plays cards with {P} {r} {Y}.", True),
           ("{X} took {P} {r} {Y} to the cinema.", True), ("At the market, {X} ran into {P} {r} {Y}.", True)],
    "zh": [("{Y}是{X}的{r}。", False), ("{X}和{P}的{r}{Y}一起去散步了。", True), ("昨晚{X}给{P}的{r}{Y}打了电话。", True),
           ("{X}和{P}的{r}{Y}一起做了晚饭。", True), ("周末，{X}去看望了{P}的{r}{Y}。", True), ("{X}向{P}的{r}{Y}借了一辆自行车。", True),
           ("{X}给{P}的{r}{Y}买了一条围巾。", True), ("{X}的{r}{Y}帮{X}搬了家。", False), ("{X}经常和{P}的{r}{Y}一起打牌。", True),
           ("{X}带{P}的{r}{Y}去看了电影。", True), ("在菜市场，{X}碰见了{P}的{r}{Y}。", True)]}
_KIN_SHAPES = {
    "en": [(("P",), 3), (("C",), 3), (("S",), 2), (("W",), 2), (("P", "P"), 3), (("C", "C"), 3), (("P", "S"), 4), (("S", "C"), 4),
           (("W", "P"), 3), (("C", "W"), 3), (("S", "W"), 3), (("W", "S"), 3), (("P", "P", "P"), 2), (("C", "C", "C"), 2),
           (("P", "S", "C"), 4), (("P", "P", "S"), 3), (("S", "C", "C"), 3), (("P", "S", "W"), 4), (("P", "P", "P", "P"), 1),
           (("C", "C", "C", "C"), 1)],
    "zh": [(("P",), 3), (("C",), 3), (("S",), 3), (("W",), 2), (("P", "P"), 5), (("C", "C"), 4), (("P", "S"), 6), (("S", "C"), 5),
           (("W", "P"), 4), (("C", "W"), 3), (("S", "W"), 4), (("P", "P", "P"), 2), (("C", "C", "C"), 1), (("P", "S", "C"), 5),
           (("P", "S", "W"), 5)]}
KIN_FRAMES_EN = ["How is {B} related to {A}?", "What is {B} to {A}?", "{B} is {A}'s what?", "What family relation does {B} have to {A}?",
                 "Complete the sentence: {B} is {A}'s ___.", "Which kinship term describes {B} relative to {A}?",
                 "In terms of family, what is {B} to {A}?"]
KIN_FRAMES_ZH = ["{B}是{A}的什么人？", "按亲属称谓，{B}是{A}的什么亲戚？", "从{A}的角度看，{B}是{A}的什么亲属？", "请问{B}是{A}的哪一位亲属？",
                 "补全句子：{B}是{A}的____。", "对{A}来说，{B}是{PA}的什么亲人？", "{B}和{A}是亲戚，{B}是{A}的什么人？"]


def _kin_build(rng, lang):
    shapes = _KIN_SHAPES[lang]
    shape = rng.choices([s for s, _ in shapes], [w for _, w in shapes])[0]
    k = len(shape)
    for _ in range(20):
        gs = [rng.choice("mf")]
        seq = []
        for t in shape:
            g = ("f" if gs[-1] == "m" else "m") if t == "W" else rng.choice("mf")
            a = rng.choice("oy") if t == "S" else None
            seq.append((t, g, a)); gs.append(g)
        cousin_older = rng.random() < 0.5 if shape == ("P", "S", "C") else None
        ok = True
        for i in range(1, k + 1):
            term = _en_term(seq[:i]) if lang == "en" else _zh_term(seq[:i], cousin_older)
            if term is None: ok = False; break
        if ok: return shape, seq, gs, cousin_older
    return None


def _kin_story(rng, lang, seq, gs):
    k = len(seq)
    names, _ = person_names(rng, lang, k + 1 + 2, gs + [rng.choice("mf"), rng.choice("mf")])
    if names is None: return None
    extra = names[k + 1:]; names = names[:k + 1]
    sents = []  # (subject_idx, object_idx, rel_word, pronoun_required)
    for i, (t, g, a) in enumerate(seq):
        if rng.random() < 0.6:  # forward: object N(i+1) is subject N(i)'s r
            sents.append([i, i + 1, _edge_word(lang, t, g, a, rng)])
        else:  # backward: N(i) is N(i+1)'s inverse relation
            inv = {"P": "C", "C": "P", "S": "S", "W": "W"}[t]
            ia = None if a is None else ("y" if a == "o" else "o")
            sents.append([i + 1, i, _edge_word(lang, inv, gs[i], ia, rng)])
    objects = {s[1] for s in sents}
    out = []
    tmpl = _KIN_TEMPL[lang]
    for subj, obj, r in sents:
        need_p = subj not in objects
        choices = [t for t in tmpl if t[1]] if need_p else tmpl
        t = rng.choice(choices)[0]
        P = pron(lang, gs[subj], "pos")
        out.append(t.format(X=names[subj], Y=names[obj], r=r, P=P))
    return names, extra, out


def _kin_item(rng, lang, mc):
    b = _kin_build(rng, lang)
    if b is None: return None
    shape, seq, gs, cousin_older = b
    st = _kin_story(rng, lang, seq, gs)
    if st is None: return None
    names, extra, story = st
    k = len(seq)
    A, B = names[0], names[-1]
    # distractor relatives (children / siblings of chain members, new people)
    nd = 0 if k == 1 else rng.randint(0, 2)
    for j in range(nd):
        host = rng.randrange(k + 1)
        t = rng.choice("CS")
        g = rng.choice("mf"); a = rng.choice("oy") if t == "S" else None
        r = _edge_word(lang, t, g, a, rng)
        tp = rng.choice([x for x in _KIN_TEMPL[lang] if x[1]])[0]
        # the extra person needs a gender consistent with the relation word; regenerate a fitting name
        nm, _ = person_names(rng, lang, 1, [g])
        if nm is None or nm[0] in names or nm[0] in extra: continue
        story.append(tp.format(X=names[host], Y=nm[0], r=r, P=pron(lang, gs[host], "pos")))
    if lang == "zh" and cousin_older is not None:
        ya = rng.randint(8, 40); d = rng.randint(1, 6)
        yb = ya + d if cousin_older else ya - d
        story.append(rng.choice([f"{A}今年{ya}岁，{B}今年{yb}岁。", f"{B}比{A}{'大' if cousin_older else '小'}{zh_cnt(d)}岁。"]))
    rng.shuffle(story)
    term = _en_term(seq) if lang == "en" else _zh_term(seq, cousin_older)
    gold, aliases = term
    # steps
    steps = []
    for i in range(k):
        t, g, a = seq[i]
        r = _edge_word(lang, t, g, a)
        X, Y = names[i], names[i + 1]
        if i == 0:
            steps.append(f"{Y} is {X}'s {r}." if lang == "en" else f"{Y}是{X}的{r}。")
            continue
        pt = (_en_term(seq[:i + 1]) if lang == "en" else _zh_term(seq[:i + 1], cousin_older))[0]
        prev = (_en_term(seq[:i]) if lang == "en" else _zh_term(seq[:i], cousin_older))[0]
        if lang == "en":
            steps.append(rng.choice([f"{Y} is {X}'s {r}, and {X} is {A}'s {prev}, so {Y} is {A}'s {pt}.",
                                     f"{X}'s {r} is {Y}; the {r} of {A}'s {prev} is {A}'s {pt}."]))
        else:
            extra_age = ""
            if cousin_older is not None and i == k - 1:
                extra_age = f"，且{Y}比{A}{'大' if cousin_older else '小'}"
            steps.append(f"{Y}是{X}的{r}，而{X}是{A}的{prev}{extra_age}，所以{Y}是{A}的{pt}。")
    if k == 1:
        diff = "easy"
    elif k == 2:
        diff = "medium" if rng.random() < 0.85 else "easy"
    else:
        diff = "hard"
    if k >= 3 and len(steps) > 1:
        # first two steps can be merged for brevity
        pass
    frames = KIN_FRAMES_EN if lang == "en" else KIN_FRAMES_ZH
    q_tail = rng.choice(frames).format(A=A, B=B, PA=pron(lang, gs[0]))
    ctx = ctx_layout(rng, lang, story, numbered=False)
    q = ctx + "\n\n" + q_tail
    task = "kinship.relation_mc" if mc else "kinship.relation"
    meta = dict(hops=k, shape="".join(shape))
    if not mc:
        return mk(task, lang, q, "text", gold, steps, diff, aliases=aliases or None, meta=meta)
    groups = _EN_GROUPS if lang == "en" else _ZH_GROUPS
    same = [w for gr in groups if gold in gr for w in gr]
    allw = [w for gr in groups for w in gr]
    bad = {gold} | set(aliases)
    nch = rng.randint(4, 6)
    pool_s = [w for w in same if w not in bad]; rng.shuffle(pool_s)
    pool_a = [w for w in allw if w not in bad and w not in pool_s]; rng.shuffle(pool_a)
    dis = pool_s[:max(1, (nch - 1) // 2 + 1)]
    dis += pool_a[:nch - 1 - len(dis)]
    if len(dis) < 3: return None
    choices = dis + [gold]; rng.shuffle(choices)
    return mk(task, lang, q, "mc", choices.index(gold), steps, diff, choices=choices, meta=meta)


def g_kinship(rng, lang):
    return _kin_item(rng, lang, False)


def g_kinship_mc(rng, lang):
    return _kin_item(rng, lang, True)


# =========================================================================================================================
# puzzle.knights_knaves (json / list / yesno)
# =========================================================================================================================
_KK_VOCAB = {"en": [("knight", "knave", "knights", "knaves", "always tells the truth", "always lies")],
             "zh": [("骑士", "无赖", "骑士", "无赖", "永远说真话", "永远说假话"), ("诚实者", "说谎者", "诚实者", "说谎者", "句句属实", "句句是假话")]}
_KK_INTRO_EN = ["On a remote island every inhabitant is either a {k}, who {kt}, or a {n}, who {nt}.",
                "Each person in this village is a {k} or a {n}: a {k} {kt} and a {n} {nt}.",
                "You meet some islanders. Every islander is either a {k} (who {kt}) or a {n} (who {nt}).",
                "In this puzzle a {k} {kt}, a {n} {nt}, and everyone below is one of the two.",
                "A traveller meets several residents of an island where each resident is a {k}, who {kt}, or a {n}, who {nt}.",
                "Everyone you are about to hear from is either a {k} or a {n}. A {k} {kt}; a {n} {nt}."]
_KK_INTRO_ZH = ["某个岛上的居民要么是{k}（{kt}），要么是{n}（{nt}）。", "这个村子里每个人都是{k}或{n}：{k}{kt}，{n}{nt}。",
                "你遇到了几位岛民。每位岛民不是{k}就是{n}，{k}{kt}，{n}{nt}。", "在这道题里，{k}{kt}，{n}{nt}，下面每个人都是两者之一。",
                "一位旅行者来到一座岛上，岛上每个人要么是{k}，{kt}；要么是{n}，{nt}。", "接下来说话的每个人都是{k}或{n}。{k}{kt}，{n}{nt}。"]


def _kk_stmt(rng, n, s):
    """random statement by speaker s. returns (kind, args, vars) where content(assign)->bool"""
    others = [i for i in range(n) if i != s]
    kinds = ["is", "is", "both", "either", "same", "diff", "count", "imp", "knave_among"]
    if n < 3: kinds = [k for k in kinds if k not in ("both", "count")] + ["is"]
    kd = rng.choice(kinds)
    if kd == "is": return ("is", (rng.choice(others), rng.random() < 0.5))
    if kd == "both":
        j, k = rng.sample(others, 2); return ("both", (j, k, rng.random() < 0.5))
    if kd == "either":
        j, k = rng.sample(range(n), 2) if rng.random() < 0.4 else rng.sample(others, 2) if len(others) >= 2 else (s, others[0])
        return ("either", (j, k, rng.random() < 0.5))
    if kd in ("same", "diff"):
        j = rng.choice(others)
        k = s if rng.random() < 0.5 or len(others) < 2 else rng.choice([o for o in others if o != j])
        return (kd, (j, k))
    if kd == "count": return ("count", (rng.random() < 0.5, rng.randint(0, n)))
    if kd == "knave_among": return ("knave_among", ())
    j, k = rng.sample(others, 2) if len(others) >= 2 else (others[0], s)
    return ("imp", (j, rng.random() < 0.5, k, rng.random() < 0.5))


def _kk_eval(st, a):
    kd, ar = st
    if kd == "is": return a[ar[0]] == ar[1]
    if kd == "both": return a[ar[0]] == ar[2] and a[ar[1]] == ar[2]
    if kd == "either": return a[ar[0]] == ar[2] or a[ar[1]] == ar[2]
    if kd == "same": return a[ar[0]] == a[ar[1]]
    if kd == "diff": return a[ar[0]] != a[ar[1]]
    if kd == "count": return sum(1 for x in a if x == ar[0]) == ar[1]
    if kd == "knave_among": return not all(a)
    j, sj, k, sk = ar
    return (a[j] != sj) or (a[k] == sk)


def _kk_vars(st, n, s):
    kd, ar = st
    if kd in ("count", "knave_among"): return list(range(n))
    if kd == "is": return sorted({s, ar[0]})
    if kd == "imp": return sorted({s, ar[0], ar[2]})
    return sorted({s, ar[0], ar[1]})


def _kk_text(lang, st, s, names, V):
    kd, ar = st
    K, N, KS, NS = V[0], V[1], V[2], V[3]
    en = lang == "en"

    def who(i):
        return ("I" if en else "我") if i == s else names[i]

    def be(i, t):
        if en:
            return f"{'I am' if i == s else names[i] + ' is'} {a_an(K if t else N)}"
        return f"{who(i)}是{K if t else N}"
    if kd == "is": return be(ar[0], ar[1])
    if kd == "both":
        j, k, t = ar
        return f"{names[j]} and {names[k]} are both {KS if t else NS}" if en else f"{names[j]}和{names[k]}都是{K if t else N}"
    if kd == "either":
        j, k, t = ar
        if en: return f"at least one of {who(j) if j != s else 'me'} and {who(k) if k != s else 'me'} is {a_an(K if t else N)}"
        return f"{who(j)}和{who(k)}之中至少有一个是{K if t else N}"
    if kd == "same":
        j, k = ar
        if en: return f"{who(j)} and {who(k)} are the same kind" if k != s else f"{names[j]} and I are the same kind"
        return f"{who(j)}和{who(k)}是同一类人"
    if kd == "diff":
        j, k = ar
        if en: return f"{who(j)} and {who(k)} are different kinds" if k != s else f"{names[j]} and I are of different kinds"
        return f"{who(j)}和{who(k)}不是同一类人"
    if kd == "count":
        t, m = ar
        if en: return f"exactly {m} of us {'is' if m == 1 else 'are'} {KS if (t and m != 1) else (NS if m != 1 else (K if t else N))}"
        return f"我们之中恰好有{zh_cnt(m)}个{K if t else N}"
    if kd == "knave_among":
        return f"at least one of us is {a_an(N)}" if en else f"我们之中至少有一个{N}"
    j, sj, k, sk = ar
    if en:
        return f"if {names[j]} is {a_an(K if sj else N)}, then {names[k] + ' is' if k != s else 'I am'} {a_an(K if sk else N)}"
    return f"如果{names[j]}是{K if sj else N}，那么{who(k)}是{K if sk else N}"


def _kk_propagate(cons, known, n):
    """cons: list of (speaker, stmt, vars). returns (known, trace, conflict_speaker|None). trace: (var, val, speaker)"""
    known = dict(known); trace = []
    changed = True
    while changed:
        changed = False
        for s, st, vs in cons:
            free = [v for v in vs if v not in known]
            ok_vals = []
            for combo in itertools.product((True, False), repeat=len(free)):
                a = [None] * n
                for v, x in known.items(): a[v] = x
                for v, x in zip(free, combo): a[v] = x
                aa = [x if x is not None else True for x in a]  # vars outside the scope are never read
                if a[s] == _kk_eval(st, aa):
                    ok_vals.append(combo)
            if not ok_vals: return known, trace, s
            for idx, v in enumerate(free):
                vals = {c[idx] for c in ok_vals}
                if len(vals) == 1:
                    known[v] = vals.pop(); trace.append((v, known[v], s)); changed = True
            if changed: break
    return known, trace, None


def g_knights(rng, lang, mode=None):
    diff = pick_diff(rng)
    n = 2 if diff == "easy" else (rng.choice([3, 3, 4]) if diff == "medium" else rng.choice([4, 5]))
    V = rng.choice(_KK_VOCAB[lang])
    names = plain_names(rng, lang, n)
    if names is None: return None
    for _ in range(30):
        stmts = [_kk_stmt(rng, n, s) for s in range(n)]
        sols = [a for a in itertools.product((True, False), repeat=n) if all(a[s] == _kk_eval(stmts[s], a) for s in range(n))]
        if len(sols) == 1: break
    else:
        return None
    sol = sols[0]
    cons = [(s, stmts[s], _kk_vars(stmts[s], n, s)) for s in range(n)]
    en = lang == "en"
    tname = lambda v: (a_an(V[0] if v else V[1]) if en else (V[0] if v else V[1]))
    steps = []
    known = {}
    while len(known) < n:
        known2, trace, conf = _kk_propagate(cons, known, n)
        if conf is not None: return None
        if trace:
            for v, val, s in trace:
                if len(steps) >= 12: return None
                if en:
                    steps.append((rng.choice([f"{names[s]}'s statement then forces {names[v]} to be {tname(val)}.",
                                              f"Given what is known, {names[s]}'s claim makes {names[v]} {tname(val)}."]) if known else
                                  f"{names[s]}'s statement on its own forces {names[v]} to be {tname(val)}.") if v != s else
                                 f"{names[s]}'s own statement can only be consistent if {names[s]} is {tname(val)}.")
                else:
                    steps.append(f"由{names[s]}的话可推出{names[v]}是{tname(val)}。" if v != s else f"{names[s]}的话只有在{names[s]}是{tname(val)}时才自洽。")
            known = known2
            continue
        # single assumption case analysis
        best = None
        for v in range(n):
            if v in known: continue
            for val in (True, False):
                kn, tr, cf = _kk_propagate(cons, {**known, v: val}, n)
                if cf is not None and (best is None or len(tr) < len(best[2])):
                    best = (v, val, tr, cf)
        if best is None: return None
        v, val, tr, cf = best
        if len(tr) > 3: return None
        if en:
            chain = "".join(f", then {names[x]} is {tname(y)} (by {names[s]}'s claim)" for x, y, s in tr)
            steps.append(f"Suppose {names[v]} is {tname(val)}{chain}; but then {names[cf]}'s statement cannot be consistent. "
                         f"So {names[v]} is {tname(not val)}.")
        else:
            chain = "".join(f"，则由{names[s]}的话{names[x]}是{tname(y)}" for x, y, s in tr)
            steps.append(f"假设{names[v]}是{tname(val)}{chain}，这样{names[cf]}的话就自相矛盾，所以{names[v]}是{tname(not val)}。")
        known = {**known, v: not val}
    for v in range(n):
        if known[v] != sol[v]: return None
    if len(steps) > 12: return None
    intro = rng.choice(_KK_INTRO_EN if en else _KK_INTRO_ZH).format(k=V[0], n=V[1], kt=V[4], nt=V[5])
    if en:
        lines = [rng.choice([f"{names[s]} says: \"{cap(_kk_text(lang, stmts[s], s, names, V))}.\"",
                             f"{names[s]} claims, \"{cap(_kk_text(lang, stmts[s], s, names, V))}.\"",
                             f"{names[s]}: \"{cap(_kk_text(lang, stmts[s], s, names, V))}.\""]) for s in range(n)]
    else:
        lines = [rng.choice([f"{names[s]}说：“{_kk_text(lang, stmts[s], s, names, V)}。”", f"{names[s]}声称：“{_kk_text(lang, stmts[s], s, names, V)}。”"])
                 for s in range(n)]
    ctx = intro + "\n" + "\n".join(lines)
    mode = mode or rng.choice(["json", "json", "list", "yesno"])
    if mode == "json":
        gold = {names[i]: (V[0] if sol[i] else V[1]) for i in range(n)}
        tail = rng.choice([f"Determine which of them are {V[2]} and which are {V[3]}.", "Identify the type of each speaker.",
                           f"For each of the {n} speakers, say whether they are {a_an(V[0])} or {a_an(V[1])}.", "What is each person?",
                           f"Work out who is {a_an(V[0])} and who is {a_an(V[1])}.", "Classify every speaker."]) if en else \
            rng.choice([f"请判断每个人是{V[0]}还是{V[1]}。", "请确定每位说话者的身份。", f"这{zh_cnt(n)}个人分别是什么身份？",
                        f"谁是{V[0]}，谁是{V[1]}？", "请逐一给出每个人的类型。", "每个人各属于哪一类？"])
        return mk("puzzle.knights_knaves", lang, ctx + "\n\n" + tail, "json", gold, steps, diff, meta=dict(n=n))
    if mode == "list":
        want = rng.random() < 0.5
        grp = [names[i] for i in range(n) if sol[i] == want]
        if not grp: want = not want; grp = [names[i] for i in range(n) if sol[i] == want]
        lbl = (V[2] if want else V[3])
        tail = rng.choice([f"Which of them are {lbl}?", f"Name all the {lbl}.", f"List every speaker who is {a_an(V[0] if want else V[1])}.",
                           f"Who among them are the {lbl}?", f"Give the names of the {lbl}.", f"Which speakers are {lbl}?"]) if en else \
            rng.choice([f"他们之中哪些人是{lbl}？", f"请列出所有的{lbl}。", f"谁是{lbl}？请写出全部名字。", f"哪几位是{lbl}？",
                        f"找出其中所有的{lbl}。", f"说话者里有哪些{lbl}？"])
        return mk("puzzle.knights_knaves", lang, ctx + "\n\n" + tail, "list", grp, steps, diff, list_ordered=False, meta=dict(n=n))
    i = rng.randrange(n)
    askk = rng.random() < 0.5
    gold = sol[i] if askk else (not sol[i])
    w = V[0] if askk else V[1]
    tail = rng.choice([f"Is {names[i]} {a_an(w)}?", f"Can we conclude that {names[i]} is {a_an(w)}?", f"Is it true that {names[i]} is {a_an(w)}?",
                       f"Question: is {names[i]} {a_an(w)}?", f"Must {names[i]} be {a_an(w)}?", f"Is {names[i]} one of the {V[2] if askk else V[3]}?"]) if en else \
        rng.choice([f"{names[i]}是{w}吗？", f"能否断定{names[i]}是{w}？", f"{names[i]}是不是{w}？", f"问：{names[i]}是{w}吗？",
                    f"{names[i]}一定是{w}吗？", f"{names[i]}属于{w}吗？"])
    # steps may contain more than needed; fine (they determine everybody)
    return mk("puzzle.knights_knaves", lang, ctx + "\n\n" + tail, "yesno", bool(gold), steps, diff, meta=dict(n=n))


# =========================================================================================================================
# grid / ordering propagation solver
#   attrs: list of value lists (each a permutation over n positions). domain dom[(a,v)] = bitmask of positions
#   clue: ("pos",a,v,p) ("notpos",a,v,p) ("same",a,v,b,w) ("diff",a,v,b,w) ("left",a,v,b,w) [v at p, w at p+1]
#         ("before",a,v,b,w) [v somewhere left of w] ("next",a,v,b,w) ("gap",a,v,b,w,d) [|pos v - pos w| = d]
# =========================================================================================================================
def _bits(m):
    return [i for i in range(m.bit_length()) if (m >> i) & 1]


def _solve_prop(n, nattr, clues):
    full = (1 << n) - 1
    dom = {(a, v): full for a in range(nattr) for v in range(n)}
    fixed_by = {}  # (a,v) -> reason (clue index or 'elim')
    order = []

    def setd(key, m, why):
        old = dom[key]
        if m == old: return False
        dom[key] = m
        if m and m & (m - 1) == 0 and key not in fixed_by:
            fixed_by[key] = why; order.append(key)
        return True

    def shift_l(m): return (m >> 1)  # positions p such that p+1 in m

    def shift_r(m): return (m << 1) & full
    changed = True; it = 0
    while changed:
        it += 1
        if it > 200: break
        changed = False
        for ci, c in enumerate(clues):
            kd = c[0]
            if kd == "pos": changed |= setd((c[1], c[2]), dom[(c[1], c[2])] & (1 << c[3]), ci)
            elif kd == "notpos": changed |= setd((c[1], c[2]), dom[(c[1], c[2])] & ~(1 << c[3]), ci)
            elif kd == "same":
                k1, k2 = (c[1], c[2]), (c[3], c[4]); m = dom[k1] & dom[k2]
                changed |= setd(k1, m, ci); changed |= setd(k2, m, ci)
            elif kd == "diff":
                k1, k2 = (c[1], c[2]), (c[3], c[4])
                if dom[k1] & (dom[k1] - 1) == 0: changed |= setd(k2, dom[k2] & ~dom[k1], ci)
                if dom[k2] & (dom[k2] - 1) == 0: changed |= setd(k1, dom[k1] & ~dom[k2], ci)
            elif kd == "left":
                k1, k2 = (c[1], c[2]), (c[3], c[4])
                changed |= setd(k1, dom[k1] & shift_l(dom[k2]), ci)
                changed |= setd(k2, dom[k2] & shift_r(dom[k1]), ci)
            elif kd == "next":
                k1, k2 = (c[1], c[2]), (c[3], c[4])
                changed |= setd(k1, dom[k1] & (shift_l(dom[k2]) | shift_r(dom[k2])), ci)
                changed |= setd(k2, dom[k2] & (shift_l(dom[k1]) | shift_r(dom[k1])), ci)
            elif kd == "gap":
                k1, k2, d = (c[1], c[2]), (c[3], c[4]), c[5]
                m1 = 0; m2 = 0
                for p in _bits(dom[k1]):
                    if p + d < n and (dom[k2] >> (p + d)) & 1 or p - d >= 0 and (dom[k2] >> (p - d)) & 1: m1 |= 1 << p
                for p in _bits(dom[k2]):
                    if p + d < n and (dom[k1] >> (p + d)) & 1 or p - d >= 0 and (dom[k1] >> (p - d)) & 1: m2 |= 1 << p
                changed |= setd(k1, dom[k1] & m1, ci); changed |= setd(k2, dom[k2] & m2, ci)
            elif kd == "before":
                k1, k2 = (c[1], c[2]), (c[3], c[4])
                if not dom[k1] or not dom[k2]: return None
                hi2 = dom[k2].bit_length() - 1; lo1 = (dom[k1] & -dom[k1]).bit_length() - 1
                changed |= setd(k1, dom[k1] & ((1 << hi2) - 1), ci)
                changed |= setd(k2, dom[k2] & ~((1 << (lo1 + 1)) - 1) & full, ci)
            for key in ((c[1], c[2]),) + (((c[3], c[4]),) if len(c) > 4 else ()):
                if dom[key] == 0: return None
        # alldiff per attribute
        for a in range(nattr):
            for v in range(n):
                m = dom[(a, v)]
                if m == 0: return None
                if m & (m - 1) == 0:
                    for w in range(n):
                        if w != v and dom[(a, w)] & m:
                            changed |= setd((a, w), dom[(a, w)] & ~m, "elim")
                            if dom[(a, w)] == 0: return None
            for p in range(n):
                holders = [v for v in range(n) if (dom[(a, v)] >> p) & 1]
                if not holders: return None
                if len(holders) == 1 and dom[(a, holders[0])] != (1 << p):
                    changed |= setd((a, holders[0]), 1 << p, "hidden")
    if all(m & (m - 1) == 0 for m in dom.values()):
        return {k: m.bit_length() - 1 for k, m in dom.items()}, order, fixed_by
    return False


def _clue_true(c, pos):
    kd = c[0]
    if kd == "pos": return pos[(c[1], c[2])] == c[3]
    if kd == "notpos": return pos[(c[1], c[2])] != c[3]
    p1, p2 = pos[(c[1], c[2])], pos[(c[3], c[4])]
    if kd == "same": return p1 == p2
    if kd == "diff": return p1 != p2
    if kd == "left": return p2 == p1 + 1
    if kd == "next": return abs(p1 - p2) == 1
    if kd == "gap": return abs(p1 - p2) == c[5]
    if kd == "before": return p1 < p2
    raise ValueError(kd)


def _gen_clues(rng, n, nattr, pos, kinds, max_clues=30):
    """random true clues until propagation solves; then drop redundant clues. pos: (a,v)->position"""
    keys = list(pos)

    def rand_clue():
        for _ in range(50):
            kd = rng.choice(kinds)
            a, v = rng.choice(keys)
            if kd == "pos": return ("pos", a, v, pos[(a, v)])
            if kd == "notpos":
                p = rng.choice([q for q in range(n) if q != pos[(a, v)]]); return ("notpos", a, v, p)
            b, w = rng.choice(keys)
            if (a, v) == (b, w): continue
            if kd in ("same", "diff") and a == b and nattr > 1: continue
            c = (kd, a, v, b, w)
            if kd == "gap":
                d = abs(pos[(a, v)] - pos[(b, w)])
                if d < 2: continue
                c = ("gap", a, v, b, w, d)
            if _clue_true(c, pos): return c
        return None
    clues = []
    res = False
    for _ in range(max_clues):
        c = rand_clue()
        if c is None or c in clues: continue
        clues.append(c)
        res = _solve_prop(n, nattr, clues)
        if res: break
    if not res: return None
    idx = list(range(len(clues))); rng.shuffle(idx)
    keep = list(clues)
    for i in idx:
        trial = [c for c in keep if c is not clues[i]]
        if len(trial) == len(keep): continue
        r2 = _solve_prop(n, nattr, trial)
        if r2: keep = trial
    res = _solve_prop(n, nattr, keep)
    if not res: return None
    sol, order, fixed_by = res
    if sol != pos: return None
    if not all(_clue_true(c, sol) for c in keep): return None
    return keep, order, fixed_by


# =========================================================================================================================
# puzzle.zebra (text / num / table)
# =========================================================================================================================
_ZB = {  # attribute: en (column, values, subj, pred, neg, question), zh (column, values, subj, pred, neg, question)
    "pet": (("Pet", ["ferret", "parrot", "tortoise", "goldfish", "hamster", "rabbit", "iguana", "canary"],
             "the {v} owner", "keeps a {v}", "does not keep a {v}", "What pet does {s} keep?"),
            ("宠物", ["雪貂", "鹦鹉", "乌龟", "金鱼", "仓鼠", "兔子", "蜥蜴", "金丝雀"], "养{v}的人", "养{v}", "不养{v}", "{s}养的是什么宠物？")),
    "drink": (("Drink", ["cocoa", "lemonade", "kefir", "oolong", "cider", "soy milk", "espresso", "mint tea"],
               "the {v} drinker", "drinks {v}", "does not drink {v}", "What does {s} drink?"),
              ("饮料", ["可可", "柠檬水", "酸奶", "乌龙茶", "豆浆", "椰汁", "咖啡", "薄荷茶"], "喝{v}的人", "喝{v}", "不喝{v}", "{s}喝的是什么？")),
    "job": (("Job", ["baker", "nurse", "pilot", "florist", "chemist", "tailor", "plumber", "librarian"],
             "the {v}", "works as a {v}", "is not the {v}", "What is {s}'s job?"),
            ("职业", ["面包师", "护士", "飞行员", "花艺师", "化学家", "裁缝", "水管工", "图书管理员"], "{v}", "是{v}", "不是{v}", "{s}的职业是什么？")),
    "hobby": (("Hobby", ["pottery", "rowing", "origami", "archery", "birdwatching", "fencing", "juggling", "beekeeping"],
               "the person who enjoys {v}", "enjoys {v}", "does not enjoy {v}", "Which hobby does {s} have?"),
              ("爱好", ["陶艺", "划船", "折纸", "射箭", "观鸟", "击剑", "杂耍", "养蜂"], "爱好{v}的人", "爱好{v}", "不爱好{v}", "{s}的爱好是什么？")),
    "door": (("Door", ["teal", "amber", "crimson", "ivory", "lilac", "olive", "navy", "coral"],
              "the person with the {v} door", "has the {v} door", "does not have the {v} door", "What color is {s}'s front door?"),
             ("家门颜色", ["青色", "琥珀色", "深红色", "象牙白", "淡紫色", "橄榄绿", "藏青色", "珊瑚色"], "家门是{v}的人", "家的门是{v}的", "家的门不是{v}的", "{s}家的门是什么颜色？")),
    "music": (("Music", ["jazz", "folk", "opera", "reggae", "techno", "bluegrass", "salsa", "gospel"],
               "the {v} fan", "listens to {v}", "does not listen to {v}", "What music does {s} like?"),
              ("音乐", ["爵士乐", "民谣", "歌剧", "雷鬼", "电子乐", "蓝草音乐", "萨尔萨", "福音音乐"], "喜欢{v}的人", "喜欢{v}", "不喜欢{v}", "{s}喜欢哪种音乐？")),
    "fruit": (("Fruit", ["mangoes", "durians", "pomegranates", "lychees", "blueberries", "figs", "kiwis", "plums"],
               "the person who loves {v}", "loves {v}", "does not love {v}", "Which fruit does {s} love?"),
              ("水果", ["芒果", "榴莲", "石榴", "荔枝", "蓝莓", "无花果", "猕猴桃", "李子"], "爱吃{v}的人", "爱吃{v}", "不爱吃{v}", "{s}爱吃什么水果？")),
    "vehicle": (("Vehicle", ["scooter", "unicycle", "tandem", "moped", "skateboard", "tricycle", "motorbike", "kayak"],
                 "the {v} rider", "rides a {v}", "does not ride a {v}", "What does {s} ride?"),
                ("交通工具", ["滑板车", "独轮车", "双人自行车", "电动车", "滑板", "三轮车", "摩托车", "平衡车"], "骑{v}的人", "骑{v}", "不骑{v}", "{s}骑的是什么？")),
}


def _zb_desc(lang, spec, a, v, subj=True):
    """spec[a] = (kind, column, values, subj, pred, neg, q) ; name attribute has kind 'name'"""
    kd, col, vals, s, p, ng, q = spec[a]
    if kd == "name": return vals[v]
    return s.format(v=vals[v])


def _zb_pred(lang, spec, a, v, neg=False):
    kd, col, vals, s, p, ng, q = spec[a]
    if kd == "name": return (f"is {'not ' if neg else ''}{vals[v]}" if lang == "en" else f"{'不' if neg else ''}是{vals[v]}")
    return (ng if neg else p).format(v=vals[v])


def _place_word(lang, ctx, p, n):
    """phrase for position p (0-based) in context ctx"""
    if lang == "en":
        if ctx == "house": return f"house {p + 1}"
        if ctx == "seat": return f"seat {p + 1} from the left"
        if ctx == "race": return f"{EN_ORD[p]} place"
        if ctx == "height": return f"position {p + 1} from the tallest"
        if ctx == "queue": return f"position {p + 1} in the queue"
        if ctx == "shelf": return f"position {p + 1} from the left"
    else:
        if ctx == "house": return f"{p + 1}号房"
        if ctx == "seat": return f"从左数第{zh_num(p + 1)}个座位"
        if ctx == "race": return f"第{zh_num(p + 1)}名"
        if ctx == "height": return f"从高到矮第{zh_num(p + 1)}位"
        if ctx == "queue": return f"队伍第{zh_num(p + 1)}位"
        if ctx == "shelf": return f"从左数第{zh_num(p + 1)}个位置"


def _zb_clue_text(rng, lang, spec, c, n):
    kd = c[0]
    S1 = _zb_desc(lang, spec, c[1], c[2])
    en = lang == "en"
    if kd in ("pos", "notpos"):
        p = c[3]
        if en:
            where = rng.choice([f"house {p + 1}", f"the {EN_ORD[p]} house"] + (["the leftmost house"] if p == 0 else []) +
                               (["the rightmost house", "the last house"] if p == n - 1 else []))
            return cap(f"{S1} {'lives' if kd == 'pos' else 'does not live'} in {where}.")
        where = rng.choice([f"{p + 1}号房", f"从左数第{zh_num(p + 1)}座房子"] + (["最左边的房子"] if p == 0 else []) + (["最右边的房子"] if p == n - 1 else []))
        return f"{S1}{'住在' if kd == 'pos' else '不住在'}{where}。"
    S2 = _zb_desc(lang, spec, c[3], c[4])
    if kd == "same":
        if spec[c[3]][0] == "name" and spec[c[1]][0] != "name":
            return cap(f"{S2} {_zb_pred(lang, spec, c[1], c[2])}.") if en else f"{S2}{_zb_pred(lang, spec, c[1], c[2])}。"
        return cap(f"{S1} {_zb_pred(lang, spec, c[3], c[4])}.") if en else f"{S1}{_zb_pred(lang, spec, c[3], c[4])}。"
    if kd == "diff":
        return cap(f"{S1} {_zb_pred(lang, spec, c[3], c[4], True)}.") if en else f"{S1}{_zb_pred(lang, spec, c[3], c[4], True)}。"
    if kd == "left":
        if en: return cap(rng.choice([f"{S1} lives directly to the left of {S2}.", f"{S1}'s house is immediately left of the house of {S2}.",
                                      f"{S2} lives right next door to {S1}, on the right side."]))
        return rng.choice([f"{S1}住在{S2}左边紧挨着的房子里。", f"{S2}的房子紧挨在{S1}房子的右边。"])
    if kd == "before":
        if en: return cap(rng.choice([f"{S1} lives somewhere to the left of {S2}.", f"{S2} lives somewhere to the right of {S1}."]))
        return rng.choice([f"{S1}住在{S2}左边的某座房子里（不一定相邻）。", f"{S2}住在{S1}右边的某处（不一定相邻）。"])
    if kd == "next":
        if en: return cap(rng.choice([f"{S1} and {S2} are next-door neighbours.", f"{S1} lives next to {S2}."]))
        return rng.choice([f"{S1}和{S2}是隔壁邻居。", f"{S1}住在{S2}的隔壁。"])
    if kd == "gap":
        if en: return cap(f"There is exactly {'one house' if c[5] == 2 else str(c[5] - 1) + ' houses'} between {S1} and {S2}.")
        return f"{S1}和{S2}之间恰好隔着{zh_cnt(c[5] - 1)}座房子。"
    raise ValueError(kd)


def _trace_steps(rng, lang, order, fixed_by, sol, spec, n, ctx, stop_keys=None, max_steps=11):
    """turn the propagation order into compact steps. spec None -> ordering puzzles (single attribute)"""
    en = lang == "en"
    groups = []
    for key in order:
        why = fixed_by[key]
        if groups and groups[-1][0] == why: groups[-1][1].append(key)
        else: groups.append([why, [key]])
        if stop_keys and all(k in fixed_by and order.index(k) <= order.index(key) for k in stop_keys): break
    def place(key):
        p = sol[key]
        nm = _zb_desc(lang, spec, *key)
        if en: return f"{nm} is in {_place_word(lang, ctx, p, n)}"
        return f"{nm}{'是' if ctx in ('race', 'height') else '在'}{_place_word(lang, ctx, p, n)}"
    # split very large groups, then merge neighbours until at most max_steps remain
    g2 = []
    for why, keys in groups:
        for i in range(0, len(keys), 5): g2.append([why, keys[i:i + 5]])
    while len(g2) > max_steps:
        i = min(range(len(g2) - 1), key=lambda j: len(g2[j][1]) + len(g2[j + 1][1]))
        g2[i:i + 2] = [["then", g2[i][1] + g2[i + 1][1]]]
    steps = []
    for why, keys in g2:
        body = join_en([place(k) for k in keys]) if en else "，".join(place(k) for k in keys)
        if why == "elim":
            steps.append(cap(rng.choice([f"by elimination, {body}.", f"only one option remains, so {body}."])) if en else f"排除其他可能后，{body}。")
        elif why == "hidden":
            steps.append(cap(rng.choice([f"no one else can fill that spot, so {body}.", f"the remaining spot can only be taken one way: {body}."])) if en
                         else f"该位置只剩这一种可能，所以{body}。")
        elif why == "then":
            steps.append(cap(f"combining the clues with the placements so far, {body}.") if en else f"结合各条线索与已确定的位置，{body}。")
        else:
            steps.append(cap(rng.choice([f"clue {why + 1} gives: {body}.", f"from clue {why + 1}, {body}."])) if en else f"由线索{why + 1}可知，{body}。")
    return steps


ZB_INTRO_EN = ["{n} houses stand in a row, numbered 1 to {n} from left to right. Each house has one resident, and the residents all differ in {attrs}.",
               "There are {n} neighbouring houses in a line (house 1 is on the far left). In each lives one person; no two people share {attrs}.",
               "A street has {n} houses numbered 1 to {n}, left to right. Every resident has a different {attrs}.",
               "Picture {n} houses side by side, numbered 1 to {n} starting from the left. Their {n} residents each have a distinct {attrs}.",
               "Logic grid: {n} houses in a row (1 = leftmost). Each of the {n} residents has a unique {attrs}.",
               "Along a quiet lane sit {n} houses, numbered 1 to {n} from left to right. Each is home to one person, and they differ in {attrs}."]
ZB_INTRO_ZH = ["一排有{n}座房子，从左到右依次编号为1到{n}。每座房子里住着一个人，他们的{attrs}各不相同。",
               "{n}座房子并排而立（1号房在最左边），每座住一个人，任何两人的{attrs}都不相同。",
               "一条街上有{n}座房子，从左往右编号1到{n}。每位住户的{attrs}都互不相同。",
               "想象{n}座房子从左到右排成一排，编号1到{n}。{n}位住户各自拥有不同的{attrs}。",
               "逻辑推理题：{n}座房子排成一行（1号在最左边），{n}位住户的{attrs}两两不同。",
               "一条小巷里有{n}座房子，从左到右编号1到{n}，每座住着一个人，他们的{attrs}各不相同。"]


def g_zebra(rng, lang):
    diff = pick_diff(rng, 0.2, 0.4)
    if diff == "easy": n, m = 3, 2
    elif diff == "medium": n, m = rng.choice([(3, 3), (4, 3)])
    else: n, m = rng.choice([(4, 3), (4, 4), (3, 4)])
    en = lang == "en"
    li = 0 if en else 1
    akeys = rng.sample(list(_ZB), m - 1)
    names = plain_names(rng, lang, n)
    if names is None: return None
    spec = [("name", "Name" if en else "姓名", names, "{v}", "is {v}", "is not {v}", "")]
    for ak in akeys:
        col, vals, s, p, ng, q = _ZB[ak][li]
        spec.append((ak, col, rng.sample(vals, n), s, p, ng, q))
    # solution: value v of attribute a sits at pos[(a,v)]
    pos = {}
    for a in range(m):
        perm = list(range(n)); rng.shuffle(perm)
        for v in range(n): pos[(a, v)] = perm[v]
    kinds = ["same", "same", "same", "pos", "left", "next", "before", "diff", "notpos"] + (["gap"] if n >= 4 else [])
    r = _gen_clues(rng, n, m, pos, kinds)
    if r is None: return None
    clues, order, fixed_by = r
    if len(clues) > 14: return None
    texts = [_zb_clue_text(rng, lang, spec, c, n) for c in clues]
    ctx_clues = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
    cols = [spec[a][1] for a in range(1, m)]
    attrs = join_en([c.lower() for c in cols]) if en else join_zh(cols)
    intro = rng.choice(ZB_INTRO_EN if en else ZB_INTRO_ZH).format(n=n, attrs=attrs)
    clue_head = rng.choice(["Clues:", "Hints:", "What we know:"]) if en else rng.choice(["线索：", "已知条件：", "提示："])
    base = f"{intro}\n{clue_head}\n{ctx_clues}"
    mode = rng.choice(["cell", "cell", "cell", "house", "table"])
    inv = {(a, p): v for (a, v), p in pos.items()}
    if mode == "table":
        columns = ["House" if en else "房号"] + [spec[a][1] for a in range(m)]
        rows = [[p + 1] + [spec[a][2][inv[(a, p)]] for a in range(m)] for p in range(n)]
        steps = _trace_steps(rng, lang, order, fixed_by, pos, spec, n, "house")
        tail = rng.choice(["Fill in the whole grid: for every house give each attribute.", "Reconstruct the complete arrangement.",
                           "Give the full solution, house by house.", "Work out who lives where and every resident's attributes.",
                           "Solve the puzzle completely.", "What is the full assignment of residents and attributes to houses?"]) if en else \
            rng.choice(["请填出完整的表格：写出每座房子对应的全部属性。", "请还原完整的排列。", "请逐座房子给出完整解答。",
                        "请推出谁住在哪里以及每位住户的全部属性。", "请完整解出这道题。", "每座房子的住户和属性分别是什么？"])
        return mk("puzzle.zebra", lang, base + "\n\n" + tail, "table", dict(columns=columns, rows=rows), steps, diff, meta=dict(n=n, m=m))
    if mode == "house":
        a = rng.randrange(m); v = rng.randrange(n)
        p = pos[(a, v)]
        steps = _trace_steps(rng, lang, order, fixed_by, pos, spec, n, "house", stop_keys=[(a, v)])
        d = _zb_desc(lang, spec, a, v)
        tail = rng.choice([f"In which house does {d} live?", f"What is the number of the house of {d}?", f"Which house belongs to {d}?"]) if en else \
            rng.choice([f"{d}住在几号房？", f"{d}的房子是几号？", f"哪一号房子属于{d}？"])
        return mk("puzzle.zebra", lang, base + "\n\n" + tail, "num", str(p + 1), steps, diff, meta=dict(n=n, m=m))
    a = rng.randrange(m); b = rng.choice([x for x in range(m) if x != a]); v = rng.randrange(n)
    p = pos[(a, v)]; w = inv[(b, p)]
    gold = spec[b][2][w]
    steps = _trace_steps(rng, lang, order, fixed_by, pos, spec, n, "house", stop_keys=[(a, v), (b, w)])
    if spec[b][0] == "name":
        pr = _zb_pred(lang, spec, a, v)
        tail = rng.choice([f"Who {pr}?", f"What is the name of the person who {pr}?"]) if en else rng.choice([f"谁{pr}？", f"{pr}的是谁？"])
    else:
        q = spec[b][6]
        tail = q.format(s=_zb_desc(lang, spec, a, v))
        if en: tail = cap(tail)
    aliases = None
    if en and spec[b][0] != "name": aliases = [f"the {gold}", f"a {gold}"]
    return mk("puzzle.zebra", lang, base + "\n\n" + tail, "text", gold, steps, diff, aliases=aliases, meta=dict(n=n, m=m))


# =========================================================================================================================
# puzzle.ordering (text / mc / list)
# =========================================================================================================================
_BOOKS = [("red", "红色"), ("blue", "蓝色"), ("green", "绿色"), ("yellow", "黄色"), ("purple", "紫色"), ("orange", "橙色"),
          ("black", "黑色"), ("white", "白色"), ("grey", "灰色"), ("brown", "棕色"), ("pink", "粉色"), ("silver", "银色")]


def _ord_pos_phrase(lang, ctx, p, n, short=False):
    """predicate phrase saying the entity is at position p"""
    en = lang == "en"
    last = p == n - 1
    if ctx in ("seat", "shelf"):
        if en:
            if p == 0 and not short: return "is at the far left"
            if last and not short: return "is at the far right"
            return f"is {EN_ORD[p]} from the left"
        if p == 0 and not short: return "在最左边"
        if last and not short: return "在最右边"
        return f"在从左数第{zh_num(p + 1)}个位置"
    if ctx == "race":
        if en:
            if p == 0 and not short: return "won the race"
            if last and not short: return "finished last"
            return f"finished {EN_ORD[p]}"
        if p == 0 and not short: return "跑了第一名"
        if last and not short: return "跑了最后一名"
        return f"跑了第{zh_num(p + 1)}名"
    if ctx == "height":
        if en:
            if p == 0 and not short: return "is the tallest"
            if last and not short: return "is the shortest"
            return f"is the {EN_ORD[p]} tallest"
        if p == 0 and not short: return "最高"
        if last and not short: return "最矮"
        return f"身高排第{zh_num(p + 1)}（从高到矮）"
    if en:
        if p == 0 and not short: return "is at the front of the queue"
        if last and not short: return "is at the back of the queue"
        return f"is {EN_ORD[p]} in the queue"
    if p == 0 and not short: return "排在队伍最前面"
    if last and not short: return "排在队伍最后面"
    return f"排在队伍第{zh_num(p + 1)}位"


def _ord_clue_text(rng, lang, ctx, c, names, n):
    en = lang == "en"
    kd = c[0]; X = names[c[2]]
    if kd == "pos":
        ph = _ord_pos_phrase(lang, ctx, c[3], n, short=rng.random() < 0.5)
        return f"{X} {ph}." if en else f"{X}{ph}。"
    if kd == "notpos":
        ph = _ord_pos_phrase(lang, ctx, c[3], n, short=rng.random() < 0.5)
        if en:
            neg = ph.replace("is ", "is not ", 1) if ph.startswith("is ") else ("did not " + {"won": "win", "finished": "finish"}[ph.split()[0]] + " " + ph.split(" ", 1)[1])
            return f"{X} {neg}."
        if ph.startswith("在"): return f"{X}不{ph}。"
        if ph.startswith("跑了"): return f"{X}没有{ph}。"
        if ph.startswith("排在"): return f"{X}不{ph}。"
        if ph.startswith("身高"): return f"{X}的身高不是排第{zh_num(c[3] + 1)}。"
        return f"{X}不是{ph}的那个人。"
    Y = names[c[4]]
    V = {"seat": dict(before=("{X} is somewhere to the left of {Y}.", "{X}在{Y}左边的某个位置（不一定相邻）。"),
                      left=("{X} is immediately to the left of {Y}.", "{X}紧挨在{Y}的左边。"),
                      next=("{X} is right next to {Y}.", "{X}和{Y}相邻。"),
                      gap=("There are exactly {k} between {X} and {Y}.", "{X}和{Y}之间恰好隔着{kz}个位置。")),
         "race": dict(before=("{X} finished ahead of {Y}.", "{X}比{Y}先到达终点。"),
                      left=("{X} crossed the line immediately before {Y}.", "{X}紧接在{Y}之前冲过终点。"),
                      next=("{X} and {Y} finished in consecutive places.", "{X}和{Y}的名次相邻。"),
                      gap=("Exactly {k} finished between {X} and {Y}.", "{X}和{Y}之间恰好有{kz}名选手。")),
         "height": dict(before=("{X} is taller than {Y}.", "{X}比{Y}高。"),
                        left=("{X} is taller than {Y}, and nobody's height falls between theirs.", "{X}比{Y}高，并且没有人的身高介于两人之间。"),
                        next=("{X} and {Y} are next to each other in height order.", "按身高排序时，{X}和{Y}紧挨着。"),
                        gap=("Exactly {k} stand between {X} and {Y} in height order.", "按身高排序，{X}和{Y}之间恰好隔着{kz}个人。")),
         "queue": dict(before=("{X} is somewhere ahead of {Y} in the queue.", "{X}排在{Y}前面的某个位置（不一定紧挨着）。"),
                       left=("{X} stands directly in front of {Y}.", "{X}紧挨着站在{Y}的前面。"),
                       next=("{X} and {Y} stand next to each other.", "{X}和{Y}挨着排队。"),
                       gap=("Exactly {k} stand between {X} and {Y}.", "{X}和{Y}之间恰好隔着{kz}个人。"))}
    if ctx == "shelf": ctx2 = "seat"
    else: ctx2 = ctx
    t = V[ctx2][kd][0 if en else 1]
    if kd == "gap":
        g = c[5] - 1
        unit = {"seat": ("position", "positions"), "race": ("runner", "runners"), "height": ("person", "people"), "queue": ("person", "people")}[ctx2]
        k = f"{g} {unit[g != 1]}" if g != 1 else f"one {unit[0]}"
        if ctx == "shelf": k = f"{g} book{'s' if g != 1 else ''}" if g != 1 else "one book"
        return cap(t.format(X=X, Y=Y, k=k, kz=zh_cnt(g)))
    return cap(t.format(X=X, Y=Y))


_ORD_INTRO = {
    "seat": ("{n} friends, {names}, sit side by side on a long bench, each in a different seat.", "{names}这{nz}位朋友并排坐在一条长凳上，每人坐一个位置。"),
    "race": ("{names} ran a race. There were no ties.", "{names}进行了一场赛跑，没有并列名次。"),
    "height": ("{names} all have different heights.", "{names}的身高各不相同。"),
    "queue": ("{names} are waiting in a single queue at a ticket office.", "{names}在售票处排成一队。"),
    "shelf": ("{n} books stand in a row on a shelf: {names}.", "书架上从左到右摆着{nz}本书：{names}。"),
}


def g_ordering(rng, lang):
    diff = pick_diff(rng)
    n = rng.choice([3, 4]) if diff == "easy" else (rng.choice([4, 5]) if diff == "medium" else rng.choice([5, 6, 7]))
    en = lang == "en"
    ctx = rng.choice(["seat", "race", "height", "queue", "shelf"])
    if ctx == "shelf":
        cols = rng.sample(_BOOKS, n)
        names = [f"the {c[0]} book" for c in cols] if en else [f"{c[1]}的书" for c in cols]
        disp = [a_an(f"{c[0]} book") for c in cols] if en else [f"一本{c[1]}的书" for c in cols]
    else:
        names = plain_names(rng, lang, n)
        if names is None: return None
        disp = list(names)
    perm = list(range(n)); rng.shuffle(perm)
    pos = {(0, v): perm[v] for v in range(n)}
    kinds = ["before", "before", "left", "next", "pos", "notpos"] + (["gap"] if n >= 4 else [])
    if diff == "easy": kinds = ["before", "left", "pos"]
    r = _gen_clues(rng, n, 1, pos, kinds, max_clues=40)
    if r is None: return None
    clues, order, fixed_by = r
    if len(clues) > 12: return None
    spec = [("name", "", names, "", "", "", "")]
    texts = [_ord_clue_text(rng, lang, ctx, c, names, n) for c in clues]
    if en and ctx == "shelf":
        texts = [cap(t) for t in texts]
    intro = _ORD_INTRO[ctx][0 if en else 1].format(n=n, nz=zh_num(n), names=join_en(disp) if en else join_zh(disp))
    if ctx == "shelf" and en: intro = cap(intro)
    body = intro + "\n" + "\n".join(f"- {t}" for t in texts) if rng.random() < 0.5 else intro + " " + (" " if en else "").join(texts)
    inv = {p: v for (_, v), p in pos.items()}
    mode = rng.choice(["text", "text", "mc", "list"])
    meta = dict(n=n, ctx=ctx)
    if mode == "list":
        gold = [names[inv[p]] for p in range(n)]
        if en and ctx == "shelf": gold = [g.replace("the ", "", 1) for g in gold]
        steps = _trace_steps(rng, lang, order, fixed_by, pos, spec, n, ctx)
        tq = {"seat": ("List everyone from left to right.", "请从左到右列出所有人。"), "race": ("Give the finishing order, first to last.", "请按名次从第一到最后列出所有人。"),
              "height": ("Order them from tallest to shortest.", "请按从高到矮的顺序排列他们。"), "queue": ("Give the queue from front to back.", "请从队首到队尾列出他们。"),
              "shelf": ("List the book colours from left to right.", "请从左到右列出这些书。")}[ctx][0 if en else 1]
        if en and ctx == "shelf": gold = [g.replace(" book", "") for g in gold]
        if not en and ctx == "shelf": gold = [g.replace("的书", "") for g in gold]
        return mk("puzzle.ordering", lang, body + "\n\n" + tq, "list", gold, steps, diff, list_ordered=True, meta=meta)
    if mode == "text":
        p = rng.randrange(n)
        v = inv[p]
        steps = _trace_steps(rng, lang, order, fixed_by, pos, spec, n, ctx, stop_keys=[(0, v)])
        ph = _ord_pos_phrase(lang, ctx, p, n, short=rng.random() < 0.5)
        if en:
            if ctx == "shelf": tq = rng.choice([f"Which book {ph}?", f"Which book {ph} on the shelf?"])
            else: tq = rng.choice([f"Who {ph}?", f"Which person {ph}?"])
        else:
            if ctx == "shelf": tq = rng.choice([f"哪本书{ph}？", f"{ph}的是哪本书？"])
            elif ctx == "height": tq = f"谁{ph}？"
            else: tq = rng.choice([f"谁{ph}？", f"{ph}的是谁？"])
        gold = names[v]; aliases = None
        if en and ctx == "shelf": aliases = [gold.replace("the ", "", 1), gold.replace("the ", "", 1).replace(" book", "")]
        if not en and ctx == "shelf": aliases = [gold.replace("的书", "")]
        return mk("puzzle.ordering", lang, body + "\n\n" + tq, "text", gold, steps, diff, aliases=aliases, meta=meta)
    # mc: exactly one true statement
    v = rng.randrange(n)
    true_st = (v, pos[(0, v)])
    falses = set()
    for _ in range(40):
        w = rng.randrange(n); p = rng.randrange(n)
        if pos[(0, w)] != p: falses.add((w, p))
        if len(falses) >= 6: break
    k = rng.randint(3, 4)
    fl = rng.sample(sorted(falses), min(k, len(falses)))
    if len(fl) < 3: return None
    sts = [true_st] + fl
    rng.shuffle(sts)

    def st_text(w, p):
        return cap(f"{names[w]} {_ord_pos_phrase(lang, ctx, p, n, short=True)}") if en else f"{names[w]}{_ord_pos_phrase(lang, ctx, p, n, short=True)}"
    choices = [st_text(*s) for s in sts]
    if len(set(choices)) != len(choices): return None
    steps = _trace_steps(rng, lang, order, fixed_by, pos, spec, n, ctx)
    tq = rng.choice(["Which of the following statements is true?", "Exactly one of these statements is correct. Which one?",
                     "Which option must hold?", "Which statement agrees with the clues?", "Pick the true statement.",
                     "Only one option below is consistent with the clues. Which is it?"]) if en else \
        rng.choice(["下列哪一项陈述是正确的？", "以下陈述中只有一项正确，是哪一项？", "哪个选项一定成立？", "哪一项与已知条件相符？",
                    "请选出正确的陈述。", "下面只有一个选项符合条件，是哪一个？"])
    return mk("puzzle.ordering", lang, body + "\n\n" + tq, "mc", sts.index(true_st), steps, diff, choices=choices, meta=meta)


# =========================================================================================================================
# puzzle.truth_chain (yesno)
# =========================================================================================================================
def g_truth_chain(rng, lang):
    diff = pick_diff(rng)
    n = rng.choice([2, 3]) if diff == "easy" else (rng.choice([4, 5]) if diff == "medium" else rng.choice([6, 7]))
    names = plain_names(rng, lang, n)
    if names is None: return None
    en = lang == "en"
    truth = [rng.random() < 0.5]
    facts = []  # (i, kind, refs, claim_val) ; claim says "refs honest(claim_val)"
    for i in range(1, n):
        if i >= 3 and diff == "hard" and rng.random() < 0.3:
            j, k = rng.sample(range(i), 2); cv = rng.random() < 0.5
            claim = (truth[j] == cv) and (truth[k] == cv)
            facts.append((i, "both", (j, k), cv))
        else:
            j = i - 1 if (diff != "hard" or rng.random() < 0.6) else rng.randrange(i)
            cv = rng.random() < 0.5
            claim = truth[j] == cv
            facts.append((i, "one", (j,), cv))
        truth.append(claim)
    hon = lambda b: (("honest" if b else "a liar") if en else ("说真话" if b else "说谎"))

    def base_text():
        X = names[0]
        if en: return rng.choice([f"{X} always tells the truth.", f"{X} is honest.", f"{X} never lies."] if truth[0] else
                                 [f"{X} always lies.", f"{X} is a liar.", f"{X} never tells the truth."])
        return rng.choice([f"{X}总是说真话。", f"{X}是个诚实的人。", f"{X}从不说谎。"] if truth[0] else [f"{X}总是说谎。", f"{X}是个说谎者。", f"{X}从不说真话。"])

    def claim_text(i, kind, refs, cv):
        X = names[i]
        if kind == "one":
            Y = names[refs[0]]
            if en:
                return rng.choice([f"{X} says that {Y} {'tells the truth' if cv else 'lies'}.", f"{X} claims {Y} is {hon(cv)}.",
                                   f"According to {X}, {Y} is {'telling the truth' if cv else 'lying'}.",
                                   f"{X} insists that {Y} {'is honest' if cv else 'is not to be trusted'}."])
            return rng.choice([f"{X}说{Y}{'说的是真话' if cv else '在说谎'}。", f"{X}声称{Y}{hon(cv)}。", f"据{X}说，{Y}{'是个老实人' if cv else '在撒谎'}。",
                               f"{X}坚持认为{Y}{'没有说谎' if cv else '在撒谎'}。"])
        Y, Z = names[refs[0]], names[refs[1]]
        if en: return f"{X} says that {Y} and {Z} are both {'honest' if cv else 'liars'}."
        return f"{X}说{Y}和{Z}都{'说真话' if cv else '在说谎'}。"
    sents = [base_text()] + [claim_text(*f) for f in facts]
    shuffled = diff == "hard" and rng.random() < 0.5
    if shuffled:
        first = sents[0]; rest = sents[1:]; rng.shuffle(rest); sents = rest[:]; sents.insert(rng.randrange(len(sents) + 1), first)
    ctx = (" " if en else "").join(sents)
    steps = []
    w = lambda b: (("honest" if b else "lying") if en else ("说真话" if b else "说谎"))
    for (i, kind, refs, cv) in facts:
        X = names[i]
        if kind == "one":
            Y = names[refs[0]]
            ok = truth[refs[0]] == cv
            if en:
                steps.append(rng.choice([f"{Y} is {w(truth[refs[0]])}, so {X}'s claim is {'true' if ok else 'false'} and {X} is {w(truth[i])}.",
                                         f"{X}'s claim about {Y} is {'correct' if ok else 'wrong'}, so {X} is {w(truth[i])}."]))
            else:
                steps.append(f"{Y}{w(truth[refs[0]])}，所以{X}的说法{'正确' if ok else '错误'}，{X}{w(truth[i])}。")
        else:
            Y, Z = names[refs[0]], names[refs[1]]
            if en:
                steps.append(f"{Y} is {w(truth[refs[0]])} and {Z} is {w(truth[refs[1]])}, so {X}'s claim is {'true' if truth[i] else 'false'}; {X} is {w(truth[i])}.")
            else:
                steps.append(f"{Y}{w(truth[refs[0]])}，{Z}{w(truth[refs[1]])}，所以{X}的说法{'成立' if truth[i] else '不成立'}，{X}{w(truth[i])}。")
    tgt = n - 1 if rng.random() < 0.75 else rng.randrange(1, n)
    steps = steps[:tgt]
    X = names[tgt]
    ask_truth = rng.random() < 0.7
    gold = truth[tgt] if ask_truth else (not truth[tgt])
    if ask_truth:
        tq = rng.choice([f"Does {X} tell the truth?", f"Is {X} telling the truth?", f"Is {X} honest?", f"Can {X} be trusted?",
                         f"Is {X}'s statement true?", f"Is {X} a truth-teller?"]) if en else \
            rng.choice([f"{X}说的是真话吗？", f"{X}诚实吗？", f"{X}的话可信吗？", f"{X}在说真话吗？", f"{X}的说法是真的吗？", f"{X}是说真话的人吗？"])
    else:
        tq = rng.choice([f"Is {X} lying?", f"Is {X} a liar?", f"Is {X}'s statement false?"]) if en else \
            rng.choice([f"{X}在说谎吗？", f"{X}是说谎者吗？", f"{X}的说法是假的吗？"])
    q = ctx + "\n\n" + tq
    return mk("puzzle.truth_chain", lang, q, "yesno", bool(gold), steps, diff, meta=dict(n=n, shuffled=shuffled))


# =========================================================================================================================
# puzzle.free_slot (text)  /  puzzle.timeline (mc)
# =========================================================================================================================
def _hm(m):
    return f"{m // 60}:{m % 60:02d}"


def _ampm(m):
    h = m // 60; mm = m % 60
    suf = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return f"{h12}:{mm:02d} {suf}"


def g_free_slot(rng, lang):
    diff = pick_diff(rng)
    k = 2 if diff == "easy" else (rng.choice([2, 3]) if diff == "medium" else rng.choice([3, 4]))
    names = plain_names(rng, lang, k)
    if names is None: return None
    en = lang == "en"
    gran = 30 if diff != "hard" else rng.choice([15, 30])
    S = rng.choice([8, 9]) * 60; E = rng.choice([17, 18]) * 60
    dur = rng.choice([30, 45, 60, 60, 90, 120]) if gran == 15 else rng.choice([30, 60, 60, 90, 120])
    busy = []
    for i in range(k):
        nb = 1 if diff == "easy" else rng.randint(1, 3)
        iv = []
        for _ in range(nb):
            st = S + gran * rng.randrange((E - S) // gran - 1)
            ln = gran * rng.randint(1, 6)
            en_ = min(E, st + ln)
            iv.append((st, en_))
        iv.sort()
        merged = []
        for a, b in iv:
            if merged and a <= merged[-1][1]: merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else: merged.append((a, b))
        busy.append(merged)
    allb = sorted(x for b in busy for x in b)
    mg = []
    for a, b in allb:
        if mg and a <= mg[-1][1]: mg[-1] = (mg[-1][0], max(mg[-1][1], b))
        else: mg.append((a, b))
    gaps = []; cur = S
    for a, b in mg:
        if a > cur: gaps.append((cur, a))
        cur = max(cur, b)
    if cur < E: gaps.append((cur, E))
    ans = None
    for a, b in gaps:
        if b - a >= dur: ans = a; break
    if ans is None or ans == S and rng.random() < 0.7: return None
    fmt = _hm
    lines = []
    for i in range(k):
        iv = "; ".join(f"{fmt(a)}–{fmt(b)}" for a, b in busy[i]) if en else "、".join(f"{fmt(a)}–{fmt(b)}" for a, b in busy[i])
        lines.append(rng.choice([f"{names[i]} is busy {iv}.", f"{names[i]}: booked {iv}."]) if en else
                     rng.choice([f"{names[i]}在{iv}有事。", f"{names[i]}：{iv}已有安排。"]))
    dadj = (f"{dur}-minute" if dur < 60 or dur % 60 else f"{dur // 60}-hour") if en else ""
    dtxt = (f"{dur} minutes" if dur < 60 or dur % 60 else (f"{dur // 60} hour" + ("s" if dur >= 120 else ""))) if en else \
        (f"{dur}分钟" if dur < 60 or dur % 60 else f"{zh_cnt(dur // 60)}个小时")
    intro = rng.choice([f"{join_en(names)} want to meet for {dtxt} today. Their working day runs from {fmt(S)} to {fmt(E)}, and the meeting must fit inside it.",
                        f"A {dadj} meeting is needed with {join_en(names)}, sometime between {fmt(S)} and {fmt(E)}.",
                        f"Schedule a {dadj} call for {join_en(names)}. Available hours are {fmt(S)} to {fmt(E)}; outside the times below everyone is free."]) if en else \
        rng.choice([f"{join_zh(names)}今天想开一个{dtxt}的会，必须安排在{fmt(S)}到{fmt(E)}之间。", f"需要为{join_zh(names)}安排一次{dtxt}的会议，时间范围是{fmt(S)}至{fmt(E)}。",
                    f"{join_zh(names)}要通一个{dtxt}的电话，可选时段为{fmt(S)}到{fmt(E)}，除下列时间外大家都有空。"])
    tq = rng.choice(["What is the earliest start time that works for everyone?", "When is the earliest the meeting can begin?",
                     "Find the earliest possible start time.", "At what time should the meeting start, if it is to be as early as possible?",
                     "What is the first moment everyone is free for the whole meeting?", "Give the earliest feasible start time."]) if en else \
        rng.choice(["所有人都能参加的最早开始时间是几点？", "会议最早可以几点开始？", "请找出最早可行的开始时间。", "如果要尽早开会，应该几点开始？",
                    "大家整段时间都有空的最早时刻是几点？", "最早几点可以开始？"])
    q = intro + "\n" + "\n".join(lines) + "\n\n" + tq
    mtxt = ", ".join(f"{fmt(a)}–{fmt(b)}" for a, b in mg) if en else "、".join(f"{fmt(a)}–{fmt(b)}" for a, b in mg)
    steps = [f"Combined busy times: {mtxt}." if en else f"合并所有人的忙碌时段：{mtxt}。"]
    short = [(a, b) for a, b in gaps if a < ans]
    if short:
        st = ", ".join(f"{fmt(a)}–{fmt(b)}" for a, b in short) if en else "、".join(f"{fmt(a)}–{fmt(b)}" for a, b in short)
        steps.append(f"Earlier free gaps ({st}) are shorter than {dtxt}." if en else f"更早的空档（{st}）都不足{dtxt}。")
    end = next(b for a, b in gaps if a == ans)
    steps.append(f"The gap from {fmt(ans)} to {fmt(end)} is long enough, so the meeting can start at {fmt(ans)}." if en else
                 f"{fmt(ans)}到{fmt(end)}的空档足够长，所以会议可以在{fmt(ans)}开始。")
    gold = _hm(ans)
    aliases = [f"{ans // 60:02d}:{ans % 60:02d}", _ampm(ans), _ampm(ans).lower()]
    if not en: aliases += [f"{ans // 60}点" + ("" if ans % 60 == 0 else ("半" if ans % 60 == 30 else f"{ans % 60}分"))]
    aliases = [a for a in dict.fromkeys(aliases) if a != gold]
    return mk("puzzle.free_slot", lang, q, "text", gold, steps, diff, aliases=aliases, meta=dict(k=k))


_TL_ACTS = [("at the dentist", "在看牙医"), ("jogging in the park", "在公园慢跑"), ("working at the office", "在办公室上班"),
            ("shopping at the mall", "在商场购物"), ("having lunch with a friend", "和朋友吃午饭"), ("at a yoga class", "在上瑜伽课"),
            ("fixing a bike in the garage", "在车库修自行车"), ("at the hairdresser", "在理发店"), ("waiting at the train station", "在火车站候车"),
            ("helping at the food bank", "在食物银行做志愿者"), ("studying at a café", "在咖啡馆学习"), ("visiting a grandparent", "在探望祖父母"),
            ("at a piano lesson", "在上钢琴课"), ("cleaning the apartment", "在打扫公寓"), ("at the swimming pool", "在游泳馆"),
            ("in a team meeting", "在开团队会议")]
_TL_PLACES = [("the museum", "博物馆"), ("the post office", "邮局"), ("the bakery", "面包店"), ("the library", "图书馆"),
              ("the pharmacy", "药店"), ("the bank", "银行"), ("the art gallery", "美术馆"), ("the bookshop", "书店")]


def _hr(lang, h):
    if lang == "en":
        return f"{h % 12 or 12}{'am' if h < 12 else 'pm'}"
    if h < 12: return f"上午{h}点"
    if h == 12: return "中午12点"
    return f"{'下午' if h < 18 else '晚上'}{h - 12}点"


def g_timeline(rng, lang):
    diff = pick_diff(rng)
    en = lang == "en"
    X = plain_names(rng, lang, 1)[0]
    S = rng.randint(6, 8); E = rng.randint(19, 22)
    cuts = sorted(rng.sample(range(S + 1, E), rng.randint(3, 5) if diff == "easy" else rng.randint(4, 7)))
    segs = list(zip([S] + cuts, cuts + [E]))
    if len(segs) < 4: return None
    fi = rng.randrange(len(segs))
    others = [i for i in range(len(segs)) if abs(i - fi) > 1]
    closed_gap = rng.choice(others) if (others and diff != "easy") else None
    fa, fb = segs[fi]
    if closed_gap is not None:
        ca, cb = segs[closed_gap]
        if closed_gap < fi: op, cl = rng.randint(cb, fa), rng.randint(fb, E)
        else: op, cl = rng.randint(S, fa), rng.randint(fb, ca)
        if not (op <= fa and cl >= fb and (cl <= ca or op >= cb)): return None
    else:
        op, cl = rng.randint(S, fa), rng.randint(fb, E)
    place = rng.choice(_TL_PLACES)
    acts = rng.sample(_TL_ACTS, len(segs))
    lines = []
    for i, (a, b) in enumerate(segs):
        if i == fi or i == closed_gap: continue
        act = acts[i][0 if en else 1]
        lines.append(rng.choice([f"- {_hr(lang, a)} to {_hr(lang, b)}: {act}", f"- From {_hr(lang, a)} until {_hr(lang, b)}, {X} was {act}."]) if en else
                     rng.choice([f"- {_hr(lang, a)}到{_hr(lang, b)}：{act}", f"- 从{_hr(lang, a)}到{_hr(lang, b)}，{X}{act}。"]))
    P = place[0 if en else 1]
    head = rng.choice([f"Here is a record of {X}'s day, from {_hr(lang, S)} until {_hr(lang, E)}, when {X} went to bed.",
                       f"{X}'s day ran from {_hr(lang, S)} to {_hr(lang, E)}. Every accounted-for hour is listed below.",
                       f"A log of where {X} was today ({_hr(lang, S)}–{_hr(lang, E)}):"]) if en else \
        rng.choice([f"下面是{X}今天的行程记录，从{_hr(lang, S)}一直到{_hr(lang, E)}睡觉。", f"{X}的一天从{_hr(lang, S)}开始，到{_hr(lang, E)}结束，已知去向的时段如下。",
                    f"{X}今天（{_hr(lang, S)}至{_hr(lang, E)}）的去向记录："])
    open_t = (f"{cap(P)} is open from {_hr(lang, op)} to {_hr(lang, cl)}. Later that day {X} said they had stopped by {P}."
              if en else f"{P}的营业时间是{_hr(lang, op)}到{_hr(lang, cl)}。当天晚些时候，{X}说自己去过一趟{P}。")
    tq = rng.choice([f"During which window could {X} have visited {P}?", f"When could the visit to {P} have happened?",
                     f"Which time window fits {X}'s trip to {P}?", f"At what time could {X} have been at {P}?",
                     f"Which period is the only possible time for the {P.replace('the ', '')} visit?", f"When did {X} most likely go to {P}?"]) if en else \
        rng.choice([f"{X}可能在哪个时间段去了{P}？", f"去{P}这件事可能发生在什么时候？", f"哪个时间段符合{X}去{P}的情况？", f"{X}可能在什么时间去了{P}？",
                    f"唯一可能去{P}的时间段是哪一个？", f"{X}最可能在什么时候去了{P}？"])
    win = lambda a, b: (f"{_hr(lang, a)} to {_hr(lang, b)}" if en else f"{_hr(lang, a)}到{_hr(lang, b)}")
    correct = win(fa, fb)
    wrong = []
    if closed_gap is not None: wrong.append(win(*segs[closed_gap]))
    busy_idx = [i for i in range(len(segs)) if i not in (fi, closed_gap)]
    rng.shuffle(busy_idx)
    for i in busy_idx[:4 - len(wrong) - 1]:
        wrong.append(win(*segs[i]))
    choices = list(dict.fromkeys([correct] + wrong))
    if len(choices) < 3: return None
    rng.shuffle(choices)
    q = head + "\n" + "\n".join(lines) + "\n" + open_t + "\n\n" + tq
    steps = []
    if en:
        steps.append(f"The log leaves {X} unaccounted for only {win(fa, fb)}" + (f" and {win(*segs[closed_gap])}." if closed_gap is not None else "."))
        if closed_gap is not None:
            steps.append(f"{cap(P)} is closed during {win(*segs[closed_gap])}, so the visit fits only {win(fa, fb)}.")
    else:
        steps.append(f"记录中{X}去向不明的时段只有{win(fa, fb)}" + (f"和{win(*segs[closed_gap])}。" if closed_gap is not None else "。"))
        if closed_gap is not None:
            steps.append(f"{P}在{win(*segs[closed_gap])}不营业，所以只能是{win(fa, fb)}。")
    return mk("puzzle.timeline", lang, q, "mc", choices.index(correct), steps, diff, choices=choices, meta=dict(segs=len(segs)))


# =========================================================================================================================
# algorithmic.*
# =========================================================================================================================
def _bool_tree(rng, d):
    if d == 0 or rng.random() < 0.2:
        return ("lit", rng.random() < 0.5)
    r = rng.random()
    if r < 0.25: return ("not", _bool_tree(rng, d - 1))
    return (rng.choice(["and", "or"]), _bool_tree(rng, d - 1), _bool_tree(rng, d - 1))


def _bool_render(t, W, V=None):
    if t[0] == "lit": return W[t[1]] if V is None else V[id(t)]
    if t[0] == "not":
        x = _bool_render(t[1], W, V)
        return f"{W['not']} ({x})" if t[1][0] in ("and", "or") else f"{W['not']} {x}"
    a, b = _bool_render(t[1], W, V), _bool_render(t[2], W, V)
    if t[1][0] in ("and", "or"): a = f"({a})"
    if t[2][0] in ("and", "or"): b = f"({b})"
    return f"{a} {W[t[0]]} {b}"


def _bool_ops(t):
    return 0 if t[0] == "lit" else 1 + sum(_bool_ops(c) for c in t[1:])


def _bool_reduce(t):
    """reduce one innermost operator; returns (new_tree, reduced_subtree, value)"""
    if t[0] == "lit": return t, None, None
    kids = t[1:]
    if all(k[0] == "lit" for k in kids):
        v = (not kids[0][1]) if t[0] == "not" else ((kids[0][1] and kids[1][1]) if t[0] == "and" else (kids[0][1] or kids[1][1]))
        return ("lit", v), t, v
    for i, k in enumerate(kids):
        if k[0] != "lit":
            nk, sub, v = _bool_reduce(k)
            new = list(t); new[i + 1] = nk
            return tuple(new), sub, v
    return t, None, None


def g_boolean(rng, lang):
    diff = pick_diff(rng)
    d = 2 if diff == "easy" else (3 if diff == "medium" else 4)
    for _ in range(40):
        t = _bool_tree(rng, d)
        no = _bool_ops(t)
        if (diff == "easy" and 2 <= no <= 3) or (diff == "medium" and 4 <= no <= 6) or (diff == "hard" and 7 <= no <= 10): break
    else:
        return None
    en = lang == "en"
    if en or rng.random() < 0.4:
        W = {True: "True", False: "False", "not": "not", "and": "and", "or": "or"}
    else:
        W = {True: "真", False: "假", "not": "非", "and": "且", "or": "或"}
    steps = []
    defs = ""
    if diff != "hard" or rng.random() < 0.5:  # variable version: leaves become named variables
        pool = list("pqrsabcxyz") if (en or rng.random() < 0.5) else list("甲乙丙丁戊")
        nv = rng.randint(2, 4)
        names = rng.sample(pool, nv)
        vals = [True, False] + [rng.random() < 0.5 for _ in range(nv - 2)]
        rng.shuffle(vals)
        by = {True: [n for n, v in zip(names, vals) if v], False: [n for n, v in zip(names, vals) if not v]}
        V = {}

        def walk(x):
            if x[0] == "lit": V[id(x)] = rng.choice(by[x[1]])
            else:
                for c in x[1:]: walk(c)
        walk(t)
        e = _bool_render(t, W, V)
        sep = ", " if en else "，"
        defs = sep.join(f"{n} = {W[v]}" for n, v in zip(names, vals))
        subst = _bool_render(t, W)
        steps.append(f"Substituting the values gives {subst}." if en and len(subst) <= 70 else
                     ("Substitute the values of the variables." if en else (f"代入各变量的值，得到 {subst}。" if len(subst) <= 60 else "先代入各变量的值。")))
    else:
        e = _bool_render(t, W)
    cur = t
    while cur[0] != "lit":
        cur, sub, v = _bool_reduce(cur)
        s_sub = _bool_render(sub, W)
        if cur[0] == "lit":
            steps.append(f"{s_sub} = {W[v]}." if en else f"{s_sub} = {W[v]}。")
        else:
            rem = _bool_render(cur, W)
            if len(rem) > 60: steps.append(f"{s_sub} = {W[v]}." if en else f"{s_sub} = {W[v]}。")
            else: steps.append(f"{s_sub} = {W[v]}, leaving {rem}." if en else f"{s_sub} = {W[v]}，剩下 {rem}。")
    gold = cur[1]
    tq = rng.choice([f"Evaluate the Boolean expression: {e}", f"What is the value of {e}?", f"Compute the truth value of {e}.",
                     f"Simplify {e} to a single truth value.", f"Work out the result of this logical expression: {e}",
                     f"Here is a Boolean expression: {e}\nWhat does it evaluate to?", f"Is the expression {e} true or false?",
                     f"Determine the truth value: {e}", f"Reduce {e} step by step to a single Boolean value.", f"Find the result of {e}."]) if en else \
        rng.choice([f"计算布尔表达式的值：{e}", f"{e} 的值是什么？", f"求下列逻辑表达式的真值：{e}", f"把 {e} 化简为一个真值。",
                    f"下面这个逻辑表达式的结果是什么？\n{e}", f"判断表达式 {e} 的结果。", f"表达式 {e} 为真还是为假？", f"请求出逻辑式 {e} 的值。",
                    f"逐步化简 {e}，最后得到什么？", f"布尔表达式 {e} 的计算结果是什么？"])
    if not en and W[True] == "真": tq += "（真=True，假=False，且=and，或=or，非=not）" if rng.random() < 0.3 else ""
    if defs:
        tq = (rng.choice([f"Let {defs}.", f"Suppose {defs}.", f"Given {defs}:"]) if en else rng.choice([f"设 {defs}。", f"已知 {defs}。", f"令 {defs}。"])) + "\n" + tq
    return mk("algorithmic.boolean", lang, tq, "tf", bool(gold), steps, diff, meta=dict(ops=_bool_ops(t)))


_BR = {"(": ")", "[": "]", "{": "}", "<": ">"}


def g_brackets(rng, lang):
    diff = pick_diff(rng)
    L = rng.randint(7, 9) if diff == "easy" else (rng.randint(10, 14) if diff == "medium" else rng.randint(15, 22))
    seq = []; st = []
    opens = list(_BR)
    total_open = 0
    # random walk: generate a prefix with L symbols ending with non-empty stack
    for i in range(L):
        if st and (rng.random() < 0.45 or total_open >= 12):
            seq.append(_BR[st.pop()])
        else:
            o = rng.choice(opens); seq.append(o); st.append(o); total_open += 1
    if not st:
        o = rng.choice(opens); seq.append(o); st.append(o)
    if len(st) > 12: return None
    en = lang == "en"
    gold = " ".join(_BR[o] for o in reversed(st))
    # steps: stack snapshots
    steps = []; s2 = []
    chunk = max(3, len(seq) // 5 + 1)
    for i, ch in enumerate(seq):
        if ch in _BR: s2.append(ch)
        else: s2.pop()
        if (i + 1) % chunk == 0 and i + 1 < len(seq):
            stk = " ".join(s2) if s2 else ("empty" if en else "空")
            steps.append(f"After {i + 1} symbols the open brackets are: {stk}." if en else f"读完前{i + 1}个符号后，未闭合的括号为：{stk}。")
    steps.append(f"At the end the unclosed brackets are {' '.join(st)}; close them from the innermost out." if en else
                 f"最后未闭合的括号是 {' '.join(st)}，从最内层开始依次闭合。")
    pre = " ".join(seq)
    tq = rng.choice([f"Here is the start of a bracket sequence: {pre}\nWhich closing brackets must be appended, in order, to make it balanced?",
                     f"Complete this sequence so that every bracket is matched: {pre}",
                     f"The sequence {pre} is unfinished. Give the closing symbols that finish it correctly.",
                     f"What is the shortest string of closing brackets that balances {pre} ?",
                     f"Balance the brackets: {pre}\nWrite only the missing closers in order.",
                     f"Brackets opened so far: {pre}\nWhat closers are needed, from first to last?"]) if en else \
        rng.choice([f"下面是一个括号序列的开头：{pre}\n需要按顺序补上哪些右括号才能使它配对完整？", f"补全这个序列，使所有括号都正确配对：{pre}",
                    f"序列 {pre} 还没有写完，请给出使它正确闭合的右括号。", f"要让 {pre} 括号平衡，最少需要依次添加哪些右括号？",
                    f"括号平衡：{pre}\n请按顺序写出缺少的右括号。", f"目前写出的括号是：{pre}\n还需要哪些右括号（从先到后）？"])
    return mk("algorithmic.brackets", lang, tq, "text", gold, steps, diff, aliases=[gold.replace(" ", "")], meta=dict(len=len(seq)))


_WORDS = ("anchor apple arrow autumn badge bakery bamboo banner barrel basket beacon blanket bottle bracket breeze bridge bucket button "
          "cabin cactus camera candle canvas carpet castle cattle cellar cherry chimney circus cliff clock cobalt comet copper cotton "
          "cradle crayon crystal cushion dagger daisy dancer desert diamond dolphin donkey dragon drawer engine falcon feather fence "
          "fiddle forest fossil fountain garden garlic ginger glacier goblet granite gravel guitar hammer harbor harvest helmet hermit "
          "honey hornet island ivory jacket jasmine jelly jungle kettle kitten ladder lantern lemon lettuce lizard locket magnet mango "
          "marble meadow mirror monkey mosaic muffin napkin needle nickel noodle oasis ocean olive orbit orchard otter oyster paddle "
          "palace panther parrot pebble pencil pepper pillow pirate planet pocket potato puzzle quartz quiver rabbit radish raven "
          "ribbon river rocket saddle salmon sandal satin scarf shadow shovel silver sketch slipper spider sponge statue stone summer "
          "sunset tablet teapot thimble thunder ticket tiger timber tomato tunnel turtle umbrella valley velvet violin wagon walnut "
          "whisper willow window winter wizard yogurt zebra zipper beetle beaver bison blossom bramble breadth briar bronze buffalo "
          "candy canyon caramel carrot cedar chalk charm cinder clover cobra cocoa coral cricket crow cupboard dune ember emerald fable "
          "ferry flannel flint galaxy gazelle gecko glove gopher grape harp hazel heron igloo iris jade jigsaw kayak kiwi lagoon lava "
          "lilac linen lotus lynx maple mesa mint moose moth nectar nutmeg oak opal owl panda pansy peach pearl pecan pigeon pine plum "
          "poppy prairie prism quail quilt raisin reef rose ruby sage seal sequoia shell sloth sparrow spruce squid swan tulip tundra "
          "vapor vine walrus wheat yarn yak").split()


def g_word_sort(rng, lang):
    diff = pick_diff(rng)
    n = rng.randint(4, 5) if diff == "easy" else (rng.randint(6, 9) if diff == "medium" else rng.randint(10, 14))
    words = rng.sample(_WORDS, n)
    if diff == "hard" and rng.random() < 0.6:  # force shared prefixes
        base = rng.choice(words)[:2]
        extra = [w for w in _WORDS if w.startswith(base) and w not in words]
        rng.shuffle(extra)
        words = words[:n - min(3, len(extra))] + extra[:3]
    srt = sorted(words)
    en = lang == "en"
    groups = collections.OrderedDict()
    for w in srt: groups.setdefault(w[0], []).append(w)
    chunks, cur = [], []
    for k, v in groups.items():
        cur.append(f"{k}: {', '.join(v)}")
        if sum(len(c) for c in cur) > (55 if en else 40): chunks.append(cur); cur = []
    if cur: chunks.append(cur)
    steps = []
    for ci, ch in enumerate(chunks):
        g_txt = "; ".join(ch)
        if en: steps.append(f"Group by first letter in alphabetical order: {g_txt}." if ci == 0 else f"Continuing: {g_txt}.")
        else: steps.append(f"按首字母的字母表顺序分组：{g_txt}。" if ci == 0 else f"接下来：{g_txt}。")
    expl = 0
    for k, v in groups.items():
        if len(v) < 2 or expl >= 3: continue
        pairs = []
        for a, b in zip(v, v[1:]):
            i = next(j for j in range(min(len(a), len(b)) + 1) if j >= min(len(a), len(b)) or a[j] != b[j])
            if i >= min(len(a), len(b)):
                pairs.append(f"{a} < {b} ({a} is a prefix)" if en else f"{a} < {b}（{a}是前缀）")
            else:
                pairs.append(f"{a} < {b} ('{a[i]}' before '{b[i]}')" if en else f"{a} < {b}（第{i + 1}个字母{a[i]}在{b[i]}之前）")
        for i in range(0, len(pairs), 3 if en else 2):
            if len(steps) >= 11: break
            steps.append((f"Within '{k}': " if en else f"首字母为{k}的组内：") + ", ".join(pairs[i:i + (3 if en else 2)]) + ("." if en else "。"))
        expl += 1
    lst = " ".join(words)
    tq = rng.choice([f"Sort these words alphabetically: {lst}", f"Put the following words in dictionary order: {', '.join(words)}",
                     f"Arrange in alphabetical order:\n{lst}", f"List these words from A to Z: {', '.join(words)}",
                     f"Alphabetize the list: {lst}", f"Here are {n} words: {lst}. Order them alphabetically."]) if en else \
        rng.choice([f"将下列英文单词按字母表顺序排列：{lst}", f"请把这些单词按字典顺序排序：{', '.join(words)}", f"按字母顺序排列：\n{lst}",
                    f"把以下单词从A到Z排列：{', '.join(words)}", f"对这组英文单词按字母顺序排序：{lst}", f"这里有{n}个英文单词：{lst}。请按字母表顺序排列。"])
    return mk("algorithmic.word_sort", lang, tq, "list", srt, steps, diff, list_ordered=True, meta=dict(n=n))


_COUNT_CATS = {
    "fruit": (("fruits", "水果", "个"), [("apple", "apples", "苹果", "个"), ("banana", "bananas", "香蕉", "根"), ("pear", "pears", "梨", "个"),
                                       ("plum", "plums", "李子", "个"), ("peach", "peaches", "桃子", "个"), ("orange", "oranges", "橙子", "个"),
                                       ("mango", "mangoes", "芒果", "个"), ("lemon", "lemons", "柠檬", "个"), ("kiwi", "kiwis", "猕猴桃", "个"),
                                       ("watermelon", "watermelons", "西瓜", "个"), ("strawberry", "strawberries", "草莓", "颗")]),
    "veg": (("vegetables", "蔬菜", "个"), [("carrot", "carrots", "胡萝卜", "根"), ("potato", "potatoes", "土豆", "个"), ("onion", "onions", "洋葱", "个"),
                                         ("cabbage", "cabbages", "卷心菜", "棵"), ("cucumber", "cucumbers", "黄瓜", "根"), ("tomato", "tomatoes", "西红柿", "个"),
                                         ("eggplant", "eggplants", "茄子", "根"), ("pepper", "peppers", "青椒", "个"), ("radish", "radishes", "萝卜", "根")]),
    "instr": (("musical instruments", "乐器", "件"), [("violin", "violins", "小提琴", "把"), ("guitar", "guitars", "吉他", "把"), ("flute", "flutes", "长笛", "支"),
                                                     ("drum", "drums", "鼓", "面"), ("trumpet", "trumpets", "小号", "把"), ("piano", "pianos", "钢琴", "架"),
                                                     ("cello", "cellos", "大提琴", "把"), ("harmonica", "harmonicas", "口琴", "支"), ("clarinet", "clarinets", "单簧管", "支")]),
    "animal": (("animals", "动物", "只"), [("dog", "dogs", "狗", "只"), ("cat", "cats", "猫", "只"), ("rabbit", "rabbits", "兔子", "只"),
                                         ("goat", "goats", "山羊", "只"), ("duck", "ducks", "鸭子", "只"), ("horse", "horses", "马", "匹"),
                                         ("cow", "cows", "奶牛", "头"), ("pig", "pigs", "猪", "头"), ("frog", "frogs", "青蛙", "只"), ("snake", "snakes", "蛇", "条")]),
    "furn": (("pieces of furniture", "家具", "件"), [("chair", "chairs", "椅子", "把"), ("table", "tables", "桌子", "张"), ("bed", "beds", "床", "张"),
                                                    ("sofa", "sofas", "沙发", "张"), ("bookshelf", "bookshelves", "书架", "个"), ("wardrobe", "wardrobes", "衣柜", "个"),
                                                    ("stool", "stools", "凳子", "个"), ("desk", "desks", "书桌", "张")]),
    "tool": (("tools", "工具", "件"), [("hammer", "hammers", "锤子", "把"), ("screwdriver", "screwdrivers", "螺丝刀", "把"), ("wrench", "wrenches", "扳手", "把"),
                                      ("saw", "saws", "锯子", "把"), ("drill", "drills", "电钻", "把"), ("shovel", "shovels", "铁锹", "把"), ("tape measure", "tape measures", "卷尺", "个")]),
}
_EN_NUMW = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def _qty(lang, it, k):
    if lang == "en":
        return a_an(it[0]) if k == 1 else f"{_EN_NUMW[k]} {it[1]}"
    return f"{'两' if k == 2 else zh_num(k)}{it[3]}{it[2]}"


def g_counting(rng, lang):
    diff = pick_diff(rng)
    en = lang == "en"
    tgt = rng.choice(list(_COUNT_CATS))
    ncat_items = 2 if diff == "easy" else rng.randint(3, 5)
    items_t = rng.sample(_COUNT_CATS[tgt][1], min(ncat_items, len(_COUNT_CATS[tgt][1])))
    others = [c for c in _COUNT_CATS if c != tgt]
    dis = []
    for c in rng.sample(others, rng.randint(1, 3) if diff != "easy" else 1):
        dis += rng.sample(_COUNT_CATS[c][1], rng.randint(1, 2))
    ent = [(it, rng.randint(1, 4 if diff == "easy" else 5), True) for it in items_t] + [(it, rng.randint(1, 5), False) for it in dis]
    rng.shuffle(ent)
    later = None
    if diff == "hard" and rng.random() < 0.5:
        it0 = rng.choice([e for e in ent if e[2]])
        later = (it0[0], rng.randint(1, 3))
    who = rng.choice(["I", "my neighbour"] if en else ["我", "邻居"])
    lst = join_en([_qty(lang, it, k) for it, k, _ in ent]) if en else join_zh([_qty(lang, it, k) for it, k, _ in ent], "，还有")
    if en:
        name = plain_names(rng, lang, 1)[0]
        intro = rng.choice([f"{name} has {lst}.", f"In {name}'s storeroom there are {lst}.", f"At a yard sale, {name} picked up {lst}.",
                            f"{name}'s list of belongings: {lst}.", f"On the farm next door you can find {lst}.", f"{name} counted {lst}."])
        if later: intro += f" Later, {name} got {'one more ' + later[0][0] if later[1] == 1 else _EN_NUMW[later[1]] + ' more ' + later[0][1]}."
    else:
        name = plain_names(rng, lang, 1)[0]
        intro = rng.choice([f"{name}有{lst}。", f"{name}的储藏室里有{lst}。", f"{name}在旧货市场买了{lst}。", f"{name}列出了自己的物品：{lst}。",
                            f"隔壁农场里有{lst}。", f"{name}清点了一下，共有{lst}。"])
        if later: intro += f"后来{name}又得到了{_qty(lang, later[0], later[1])}。"
    cat_en, cat_zh, unit = _COUNT_CATS[tgt][0]
    tq = rng.choice([f"How many {cat_en} are there in total?", f"Count the {cat_en}.", f"How many {cat_en} are mentioned altogether?",
                     f"What is the total number of {cat_en}?", f"Altogether, how many {cat_en} does this include?", f"How many of the items are {cat_en}?"]) if en else \
        rng.choice([f"一共有多少{unit}{cat_zh}？", f"其中{cat_zh}共有几{unit}？", f"数一数，{cat_zh}一共有多少{unit}？", f"{cat_zh}的总数是多少？",
                    f"这里面属于{cat_zh}的有多少{unit}？", f"请问{cat_zh}合计多少{unit}？"])
    rel = [(it, k) for it, k, t in ent if t]
    if later: rel.append((later[0], later[1]))
    total = sum(k for _, k in rel)
    nonrel = [it for it, k, t in ent if not t]
    if en:
        parts = " + ".join(f"{k} ({it[1] if k > 1 else it[0]})" for it, k in rel)
        steps = [f"The {cat_en} are: " + ", ".join(f"{k} {it[1] if k > 1 else it[0]}" for it, k in rel) +
                 f"; the {join_en([x[1] for x in nonrel])} do not count.", f"{parts} = {total}."]
    else:
        steps = [f"属于{cat_zh}的有：" + "、".join(f"{it[2]}{k}{it[3]}" for it, k in rel) + f"；{join_zh([x[2] for x in nonrel])}不算。",
                 " + ".join(str(k) for _, k in rel) + f" = {total}。"]
    if diff == "easy": steps = steps[1:]
    return mk("algorithmic.counting", lang, intro + "\n" + tq, "num", str(total), steps, diff, meta=dict(cat=tgt))


_SWAP_ITEMS = [(("mug", ["red", "blue", "green", "yellow", "white", "black", "orange"]), ("杯子", ["红", "蓝", "绿", "黄", "白", "黑", "橙"])),
               (("hat", ["straw", "wool", "felt", "denim", "leather", "silk", "canvas"]), ("帽子", ["草", "毛线", "毡", "牛仔", "皮", "丝绸", "帆布"])),
               (("book", ["novel", "cookbook", "atlas", "comic", "dictionary", "poetry book", "biography"]), ("书", ["小说", "菜谱", "地图册", "漫画", "词典", "诗集", "传记"])),
               (("gift", ["scarf", "puzzle", "candle", "kite", "yo-yo", "notebook", "teapot"]), ("礼物", ["围巾", "拼图", "蜡烛", "风筝", "悠悠球", "笔记本", "茶壶"]))]


def g_swaps(rng, lang):
    diff = pick_diff(rng)
    n = 3 if diff == "easy" else rng.choice([3, 4, 5])
    ns = rng.randint(1, 2) if diff == "easy" else (rng.randint(3, 5) if diff == "medium" else rng.randint(6, 9))
    names = plain_names(rng, lang, n)
    if names is None: return None
    en = lang == "en"
    (kind_en, vals_en), (kind_zh, vals_zh) = rng.choice(_SWAP_ITEMS)
    idx = rng.sample(range(len(vals_en)), n)
    if en:
        items = [f"{vals_en[i]} {kind_en}" if kind_en in ("mug", "hat") else vals_en[i] for i in idx]
    else:
        items = [f"{vals_zh[i]}色{kind_zh}" if kind_zh == "杯子" else (f"{vals_zh[i]}帽" if kind_zh == "帽子" else vals_zh[i]) for i in idx]
    hold = list(range(n))  # hold[person] = item index
    sw = []
    states = []
    for _ in range(ns):
        a, b = rng.sample(range(n), 2)
        hold[a], hold[b] = hold[b], hold[a]
        sw.append((a, b)); states.append(list(hold))
    group = {"mug": "roommates", "hat": "hikers", "book": "classmates", "gift": "cousins"}[kind_en]
    group_zh = {"杯子": "室友", "帽子": "驴友", "书": "同学", "礼物": "表兄妹"}[kind_zh]
    if en:
        own = "; ".join(f"{names[i]} has the {items[i]}" for i in range(n))
        intro = rng.choice([f"{n} {group}, {join_en(names)}, each start with one item: {own}.",
                            f"At the start, {own}.", f"{join_en(names)} are {group}. Initially {own}."])
        ords = ["First", "Then", "Next", "After that", "Then", "Next", "After that", "Then", "Finally"]
        moves = []
        for k, (a, b) in enumerate(sw):
            w = ords[k] if k < len(sw) - 1 or k == 0 else "Finally"
            moves.append(rng.choice([f"{w}, {names[a]} and {names[b]} trade items.", f"{w}, {names[a]} swaps with {names[b]}.",
                                     f"{w}, {names[a]} and {names[b]} exchange what they are holding."]))
    else:
        own = "，".join(f"{names[i]}拿着{items[i]}" for i in range(n))
        intro = rng.choice([f"{join_zh(names)}是{group_zh}，一开始每人有一样东西：{own}。", f"开始时，{own}。", f"{zh_num(n)}位{group_zh}{join_zh(names)}起初各有一件物品：{own}。"])
        ords = ["首先", "接着", "然后", "之后", "接着", "然后", "之后", "接着", "最后"]
        moves = []
        for k, (a, b) in enumerate(sw):
            w = ords[k] if k < len(sw) - 1 or k == 0 else "最后"
            moves.append(rng.choice([f"{w}，{names[a]}和{names[b]}交换了手里的东西。", f"{w}，{names[a]}与{names[b]}互换物品。"]))
    steps = []
    for k, st in enumerate(states):
        desc = ", ".join(f"{names[i][:12]}={items[st[i]]}" for i in range(n)) if en else "，".join(f"{names[i]}：{items[st[i]]}" for i in range(n))
        steps.append(f"After swap {k + 1}: {desc}." if en else f"第{zh_num(k + 1)}次交换后：{desc}。")
    final = states[-1]
    mode = rng.random()
    if mode < 0.5:
        p = rng.randrange(n)
        gold = items[final[p]]
        tq = rng.choice([f"What does {names[p]} have at the end?", f"Which item ends up with {names[p]}?", f"After all the trades, what is {names[p]} holding?"]) if en else \
            rng.choice([f"最后{names[p]}手里拿的是什么？", f"所有交换结束后，{names[p]}拿着哪样东西？", f"{names[p]}最终得到的是什么？"])
        aliases = [f"the {gold}"] if en else None
        it = mk("algorithmic.swaps", lang, intro + " " + " ".join(moves) + "\n" + tq if en else intro + "".join(moves) + "\n" + tq,
                "text", gold, steps, diff, aliases=aliases, meta=dict(n=n, swaps=ns))
        if rng.random() < 0.4:
            ch = list(items); rng.shuffle(ch)
            it.update(atype="mc", choices=ch, gold=ch.index(gold)); it.pop("aliases", None)
        return it
    j = rng.randrange(n)
    owner = final.index(j)
    tq = rng.choice([f"Who has the {items[j]} at the end?", f"Who ends up holding the {items[j]}?", f"After the last trade, who owns the {items[j]}?"]) if en else \
        rng.choice([f"最后谁拿着{items[j]}？", f"{items[j]}最终在谁手里？", f"交换全部结束后，{items[j]}归谁？"])
    q = intro + " " + " ".join(moves) + "\n" + tq if en else intro + "".join(moves) + "\n" + tq
    return mk("algorithmic.swaps", lang, q, "text", names[owner], steps, diff, meta=dict(n=n, swaps=ns))


_DIRS = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # N E S W


def g_navigation(rng, lang):
    diff = pick_diff(rng)
    nm = rng.randint(2, 3) if diff == "easy" else (rng.randint(4, 6) if diff == "medium" else rng.randint(7, 9))
    en = lang == "en"
    DN = ["north", "east", "south", "west"] if en else ["北", "东", "南", "西"]
    h0 = rng.randrange(4)
    instr = []  # (turn, steps) turn in {None,'L','R','U'}
    for i in range(nm):
        turn = None if i == 0 and rng.random() < 0.6 else rng.choice(["L", "R", "L", "R", "U", None])
        instr.append((turn, rng.randint(1, 9)))
    mode = rng.choice(["pos", "pos", "back", "dist"])
    x = y = 0; h = h0

    def apply(turn, h):
        return {None: h, "L": (h + 3) % 4, "R": (h + 1) % 4, "U": (h + 2) % 4}[turn]
    for t, k in instr:
        h = apply(t, h); x += _DIRS[h][0] * k; y += _DIRS[h][1] * k
    if mode == "back" and rng.random() < 0.5 and len(instr) < 10:
        # append moves that return to the start
        for axis in (0, 1):
            d = -x if axis == 0 else -y
            if d == 0: continue
            want = (1 if d > 0 else 3) if axis == 0 else (0 if d > 0 else 2)
            diffh = (want - h) % 4
            t = {0: None, 1: "R", 2: "U", 3: "L"}[diffh]
            instr.append((t, abs(d))); h = want
            x += _DIRS[h][0] * abs(d) if axis == 0 else 0; y += _DIRS[h][1] * abs(d) if axis == 1 else 0
    # recompute with steps
    x = y = 0; h = h0
    steps = []
    for t, k in instr:
        h = apply(t, h); x += _DIRS[h][0] * k; y += _DIRS[h][1] * k
        if en:
            tw = {None: "", "L": "turn left, ", "R": "turn right, ", "U": "turn around, "}[t]
            steps.append(cap(f"{tw}facing {DN[h]}, {k} step{'s' if k > 1 else ''} → ({x}, {y})."))
        else:
            tw = {None: "", "L": "左转，", "R": "右转，", "U": "向后转，"}[t]
            steps.append(f"{tw}面朝{DN[h]}走{k}步 → ({x}, {y})。")
    if len(steps) > 12: return None
    if en:
        def it(t, k):
            mv = rng.choice([f"walk {k} step{'s' if k > 1 else ''} forward", f"take {k} pace{'s' if k > 1 else ''} ahead", f"move forward {k}"])
            tt = {None: "", "L": rng.choice(["turn left and ", "turn 90 degrees to the left, then "]), "R": rng.choice(["turn right and ", "turn 90 degrees to the right, then "]),
                  "U": rng.choice(["turn around and ", "do an about-face, then "])}[t]
            return cap(tt + mv) + "."
        body = " ".join(it(t, k) for t, k in instr)
        intro = rng.choice([f"A robot stands at (0, 0) on a grid, facing {DN[h0]}. North is +y and east is +x. It follows these commands: ",
                            f"You start at the origin (0, 0) facing {DN[h0]}; x grows to the east and y grows to the north. ",
                            f"On a square grid, a walker begins at (0, 0) looking {DN[h0]} (east = +x, north = +y). Instructions: "])
    else:
        def it(t, k):
            mv = rng.choice([f"向前走{k}步", f"往前走{k}步", f"前进{k}步"])
            tt = {None: "", "L": rng.choice(["左转后", "向左转90度，然后"]), "R": rng.choice(["右转后", "向右转90度，然后"]), "U": rng.choice(["向后转，然后", "掉头后"])}[t]
            return tt + mv + "。"
        body = "".join(it(t, k) for t, k in instr)
        intro = rng.choice([f"一个机器人站在网格的(0, 0)处，面朝{DN[h0]}。向东为x轴正方向，向北为y轴正方向。它依次执行：",
                            f"你从原点(0, 0)出发，面朝{DN[h0]}；x向东增大，y向北增大。", f"在方格地图上，一个人从(0, 0)出发，面向{DN[h0]}（东为+x，北为+y）。指令如下："])
    meta = dict(moves=len(instr))
    if mode == "pos":
        tq = rng.choice(["Where does it end up? Give the coordinates.", "What are the final coordinates?", "At which point (x, y) does the walk end?"]) if en else \
            rng.choice(["最后停在哪个坐标？", "最终位置的坐标是多少？", "走完后位于哪一点(x, y)？"])
        gold = f"({x}, {y})"
        return mk("algorithmic.navigation", lang, intro + body + "\n" + tq, "text", gold, steps, diff, aliases=[f"({x},{y})", f"{x}, {y}", f"x={x}, y={y}"], meta=meta)
    if mode == "dist":
        d = abs(x) + abs(y)
        steps.append(f"Distance from the start along the grid: |{x}| + |{y}| = {d}." if en else f"与起点的网格距离：|{x}| + |{y}| = {d}。")
        if len(steps) > 12: steps = steps[-12:]
        tq = rng.choice(["How many grid steps (moving only along grid lines) is the final position from the start?",
                         "What is the Manhattan distance between the start and the end point?", "How far from the origin, in grid steps (|x| + |y|), does it finish?"]) if en else \
            rng.choice(["终点距离起点的曼哈顿距离是多少？", "终点与原点之间的网格距离（|x|+|y|）是多少？", "走完后离起点有多少格（只沿格线走）？"])
        return mk("algorithmic.navigation", lang, intro + body + "\n" + tq, "num", str(d), steps, diff, meta=meta)
    back = x == 0 and y == 0
    tq = rng.choice(["Does it end up back at the starting point?", "Is the final position the same as the start?", "After the last instruction, is it at (0, 0) again?"]) if en else \
        rng.choice(["最后会回到起点吗？", "终点和起点是同一个位置吗？", "执行完所有指令后是否又回到了(0, 0)？"])
    return mk("algorithmic.navigation", lang, intro + body + "\n" + tq, "yesno", back, steps, diff, meta=meta)


_MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
_WD_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_WD_ZH = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


def _dfmt(lang, d, year=True):
    if lang == "en": return f"{_MONTHS_EN[d.month - 1]} {d.day}, {d.year}" if year else f"{_MONTHS_EN[d.month - 1]} {d.day}"
    return f"{d.year}年{d.month}月{d.day}日" if year else f"{d.month}月{d.day}日"


def _date_aliases(lang, d):
    al = [d.isoformat(), f"{d.year}/{d.month}/{d.day}"]
    if lang == "en": al += [f"{d.day} {_MONTHS_EN[d.month - 1]} {d.year}", f"{_MONTHS_EN[d.month - 1]} {d.day} {d.year}", f"{d.month:02d}/{d.day:02d}/{d.year}"]
    else: al += [f"{d.year}年{d.month:02d}月{d.day:02d}日"]
    return al


def _dim(y, m):
    return (datetime.date(y + (m == 12), m % 12 + 1, 1) - datetime.date(y, m, 1)).days


def _walk_forward(lang, d, n):
    steps = []; cur = d; rem = n
    while True:
        left = _dim(cur.year, cur.month) - cur.day
        if rem <= left:
            end = cur + datetime.timedelta(days=rem)
            steps.append(f"{_dfmt(lang, cur, False)} + {rem} days = {_dfmt(lang, end, False)}." if lang == "en" else f"{_dfmt(lang, cur, False)}再加{rem}天是{_dfmt(lang, end, False)}。")
            return steps, end
        nxt = cur + datetime.timedelta(days=left + 1)
        rem -= left + 1
        steps.append(f"{left + 1} days take {_dfmt(lang, cur, False)} to {_dfmt(lang, nxt, False)}; {rem} days remain." if lang == "en" else
                     f"从{_dfmt(lang, cur, False)}过{left + 1}天到{_dfmt(lang, nxt, False)}，还剩{rem}天。")
        cur = nxt
        if len(steps) > 10: return None, None


def _walk_back(lang, d, n):
    steps = []; cur = d; rem = n
    while True:
        if rem < cur.day:
            end = cur - datetime.timedelta(days=rem)
            steps.append(f"{_dfmt(lang, cur, False)} − {rem} days = {_dfmt(lang, end, False)}." if lang == "en" else f"{_dfmt(lang, cur, False)}往前{rem}天是{_dfmt(lang, end, False)}。")
            return steps, end
        k = cur.day
        nxt = cur - datetime.timedelta(days=k)
        rem -= k
        steps.append(f"Going back {k} days from {_dfmt(lang, cur, False)} reaches {_dfmt(lang, nxt, False)}; {rem} days remain." if lang == "en" else
                     f"从{_dfmt(lang, cur, False)}往前{k}天到{_dfmt(lang, nxt, False)}，还剩{rem}天。")
        cur = nxt
        if rem == 0:
            return steps, cur
        if len(steps) > 10: return None, None


def g_dates(rng, lang):
    diff = pick_diff(rng)
    en = lang == "en"
    d0 = datetime.date(rng.randint(1990, 2040), rng.randint(1, 12), 1) + datetime.timedelta(days=rng.randint(0, 27))
    mode = rng.choice(["add", "sub", "weeks", "months", "weekday", "weekday2", "between", "clock"])
    T = "algorithmic.dates"
    if mode in ("add", "sub", "weeks"):
        n = rng.randint(2, 12) if diff == "easy" else (rng.randint(13, 60) if diff == "medium" else rng.randint(61, 150))
        if mode == "weeks":
            w = max(1, n // 7); n = w * 7
        if mode == "sub":
            steps, end = _walk_back(lang, d0, n)
        else:
            steps, end = _walk_forward(lang, d0, n)
        if steps is None or end != (d0 + datetime.timedelta(days=n) if mode != "sub" else d0 - datetime.timedelta(days=n)): return None
        if mode == "weeks":
            steps.insert(0, f"{w} weeks = {n} days." if en else f"{zh_cnt(w)}周 = {n}天。")
            tq = rng.choice([f"What date is {w} week{'s' if w > 1 else ''} after {_dfmt(lang, d0)}?", f"If today is {_dfmt(lang, d0)}, what is the date {w} week{'s' if w > 1 else ''} from today?",
                             f"Starting from {_dfmt(lang, d0)}, which date comes exactly {w} week{'s' if w > 1 else ''} later?"]) if en else \
                rng.choice([f"{_dfmt(lang, d0)}之后{zh_cnt(w)}周是哪一天？", f"如果今天是{_dfmt(lang, d0)}，{zh_cnt(w)}周后是几月几日？", f"从{_dfmt(lang, d0)}起，再过{zh_cnt(w)}个星期是哪天？"])
        elif mode == "add":
            tq = rng.choice([f"What date is {n} days after {_dfmt(lang, d0)}?", f"If today is {_dfmt(lang, d0)}, what will the date be in {n} days?",
                             f"A project starts on {_dfmt(lang, d0)} and ends {n} days later. On what date does it end?"]) if en else \
                rng.choice([f"{_dfmt(lang, d0)}之后第{n}天是哪一天？", f"如果今天是{_dfmt(lang, d0)}，{n}天后是几月几日？", f"一个项目从{_dfmt(lang, d0)}开始，{n}天后结束。结束日期是哪天？"])
        else:
            tq = rng.choice([f"What date was it {n} days before {_dfmt(lang, d0)}?", f"If today is {_dfmt(lang, d0)}, what was the date {n} days ago?",
                             f"A parcel arrived on {_dfmt(lang, d0)}, {n} days after it was posted. When was it posted?"]) if en else \
                rng.choice([f"{_dfmt(lang, d0)}之前{n}天是哪一天？", f"如果今天是{_dfmt(lang, d0)}，{n}天前是几月几日？", f"一个包裹在{_dfmt(lang, d0)}送达，寄出后过了{n}天。它是哪天寄出的？"])
        return mk(T, lang, tq, "text", _dfmt(lang, end), steps, diff, aliases=_date_aliases(lang, end), meta=dict(mode=mode))
    if mode == "months":
        k = rng.randint(1, 3) if diff == "easy" else rng.randint(4, 30)
        mi = d0.month - 1 + k
        end = datetime.date(d0.year + mi // 12, mi % 12 + 1, d0.day)
        yrs, mo = divmod(k, 12)
        if en:
            steps = [f"{k} months = {yrs} year{'s' if yrs != 1 else ''} and {mo} month{'s' if mo != 1 else ''}." if yrs else f"Move forward {k} month{'s' if k > 1 else ''}.",
                     f"{_MONTHS_EN[d0.month - 1]} {d0.year} + {k} months = {_MONTHS_EN[end.month - 1]} {end.year}; the day stays {d0.day}."]
            tq = rng.choice([f"What date is {k} month{'s' if k > 1 else ''} after {_dfmt(lang, d0)}?", f"A subscription starts on {_dfmt(lang, d0)} and lasts {k} month{'s' if k > 1 else ''}. On what date does it end?",
                             f"Add {k} calendar month{'s' if k > 1 else ''} to {_dfmt(lang, d0)}."])
        else:
            steps = [f"{k}个月 = {yrs}年{mo}个月。" if yrs else f"向后推{k}个月。", f"{d0.year}年{d0.month}月加{k}个月是{end.year}年{end.month}月，日期仍为{d0.day}日。"]
            tq = rng.choice([f"{_dfmt(lang, d0)}之后{k}个月是哪一天？", f"一项订阅从{_dfmt(lang, d0)}开始，为期{k}个月，到哪天结束？", f"把{_dfmt(lang, d0)}往后推{k}个月是哪天？"])
        if not yrs: steps = steps[1:]
        return mk(T, lang, tq, "text", _dfmt(lang, end), steps, diff, aliases=_date_aliases(lang, end), meta=dict(mode=mode))
    if mode == "weekday":
        n = rng.randint(1, 13) if diff == "easy" else rng.randint(14, 400)
        fwd = rng.random() < 0.7
        end = d0 + datetime.timedelta(days=n if fwd else -n)
        w0, w1 = d0.weekday(), end.weekday()
        WD = _WD_EN if en else _WD_ZH
        q_, r_ = divmod(n, 7)
        if en:
            steps = [f"{n} = {q_} × 7 + {r_}, so only {r_} day{'s' if r_ != 1 else ''} of shift matter{'s' if r_ == 1 else ''}.",
                     f"{r_} day{'s' if r_ != 1 else ''} {'after' if fwd else 'before'} {WD[w0]} is {WD[w1]}."]
            tq = rng.choice([f"{_dfmt(lang, d0)} is a {WD[w0]}. What day of the week is it {n} days {'later' if fwd else 'earlier'}?",
                             f"Given that {_dfmt(lang, d0)} falls on a {WD[w0]}, which weekday is {n} days {'after' if fwd else 'before'} it?",
                             f"If {_dfmt(lang, d0)} was a {WD[w0]}, on what day of the week does the date {n} days {'later' if fwd else 'earlier'} fall?"])
        else:
            steps = [f"{n} = {q_} × 7 + {r_}，只需看余下的{r_}天。", f"{WD[w0]}{'往后' if fwd else '往前'}{r_}天是{WD[w1]}。"]
            tq = rng.choice([f"{_dfmt(lang, d0)}是{WD[w0]}。{n}天{'后' if fwd else '前'}是星期几？", f"已知{_dfmt(lang, d0)}是{WD[w0]}，那么{n}天{'之后' if fwd else '之前'}是星期几？",
                             f"如果{_dfmt(lang, d0)}是{WD[w0]}，再{'过' if fwd else '往前推'}{n}天是星期几？"])
        if r_ == 0: steps = [steps[0].split(",")[0].split("，")[0] + (", a whole number of weeks, so the weekday is unchanged." if en else "，正好是整周，星期不变。")]
        al = [] if en else [w.replace("星期", "周") for w in [WD[w1]]] + [WD[w1].replace("星期日", "星期天")] + [WD[w1].replace("星期", "礼拜")]
        al = [a for a in dict.fromkeys(al) if a != WD[w1]]
        return mk(T, lang, tq, "text", WD[w1], steps, diff, aliases=al or None, meta=dict(mode=mode))
    if mode in ("weekday2", "between"):
        span = rng.randint(3, 25) if diff == "easy" else rng.randint(26, 120)
        d1 = d0 + datetime.timedelta(days=span)
        if d1.year != d0.year and diff != "hard": return None
        parts = []
        cur = d0
        while (cur.year, cur.month) != (d1.year, d1.month):
            left = _dim(cur.year, cur.month) - cur.day + 1
            parts.append((cur, left)); cur = cur + datetime.timedelta(days=left)
        last = (d1 - cur).days
        if len(parts) > 6: return None
        if en:
            seg = [f"{_dfmt(lang, c, False)} → {_dfmt(lang, c + datetime.timedelta(days=left), False)}: {left}" if c.day > 1 else f"all of {_MONTHS_EN[c.month - 1]}: {left}"
                   for c, left in parts]
            steps = ([f"Count in pieces: " + "; ".join(seg) + f"; {_MONTHS_EN[d1.month - 1]} 1 → {_dfmt(lang, d1, False)}: {last}."] if parts else []) + \
                    [f"Total: {' + '.join(str(l) for _, l in parts) + (' + ' if parts else '')}{last} = {span} days." if parts else f"{d1.day} − {d0.day} = {span} days."]
        else:
            seg = [f"{c.month}月{c.day}日到{(c + datetime.timedelta(days=left)).month}月1日共{left}天" if c.day > 1 else f"{c.month}月整月{left}天" for c, left in parts]
            steps = ([f"分段计算：" + "；".join(seg) + f"；{d1.month}月1日到{d1.month}月{d1.day}日{last}天。"] if parts else []) + \
                    [f"合计：{' + '.join(str(l) for _, l in parts) + (' + ' if parts else '')}{last} = {span}天。" if parts else f"{d1.day} − {d0.day} = {span}天。"]
        if mode == "between":
            tq = rng.choice([f"How many days are there from {_dfmt(lang, d0)} to {_dfmt(lang, d1)}? (Count the days between, not including the start date.)",
                             f"How many days pass between {_dfmt(lang, d0)} and {_dfmt(lang, d1)}?", f"A countdown starts on {_dfmt(lang, d0)} and ends on {_dfmt(lang, d1)}. How many days long is it?"]) if en else \
                rng.choice([f"从{_dfmt(lang, d0)}到{_dfmt(lang, d1)}相隔多少天？", f"{_dfmt(lang, d0)}与{_dfmt(lang, d1)}之间相差几天？", f"倒计时从{_dfmt(lang, d0)}开始，到{_dfmt(lang, d1)}结束，一共多少天？"])
            return mk(T, lang, tq, "num", str(span), steps, diff, unit="days" if en else "天", meta=dict(mode=mode))
        WD = _WD_EN if en else _WD_ZH
        q_, r_ = divmod(span, 7)
        steps.append(f"{span} = {q_} × 7 + {r_}; {r_} day{'s' if r_ != 1 else ''} after {WD[d0.weekday()]} is {WD[d1.weekday()]}." if en else
                     f"{span} = {q_} × 7 + {r_}，{WD[d0.weekday()]}往后{r_}天是{WD[d1.weekday()]}。")
        tq = rng.choice([f"{_dfmt(lang, d0)} was a {WD[d0.weekday()]}. What day of the week was {_dfmt(lang, d1)}?",
                         f"Given that {_dfmt(lang, d0)} is a {WD[d0.weekday()]}, on which weekday does {_dfmt(lang, d1)} fall?"]) if en else \
            rng.choice([f"{_dfmt(lang, d0)}是{WD[d0.weekday()]}，那么{_dfmt(lang, d1)}是星期几？", f"已知{_dfmt(lang, d0)}为{WD[d0.weekday()]}，{_dfmt(lang, d1)}是星期几？"])
        al = None if en else [a for a in dict.fromkeys([WD[d1.weekday()].replace("星期", "周"), WD[d1.weekday()].replace("星期日", "星期天")]) if a != WD[d1.weekday()]]
        return mk(T, lang, tq, "text", WD[d1.weekday()], steps, diff, aliases=al or None, meta=dict(mode=mode))
    # clock arithmetic (same day)
    st = rng.randint(5 * 60, 14 * 60)
    du = rng.randint(10, 59) if diff == "easy" else rng.randint(61, 8 * 60)
    end = st + du
    if end >= 24 * 60: return None
    hh, mm = divmod(du, 60)
    if en:
        dtxt = (f"{hh} hour{'s' if hh != 1 else ''} " if hh else "") + (f"{mm} minute{'s' if mm != 1 else ''}" if mm else "")
        steps = ([f"{_hm(st)} + {hh} h = {_hm(st + hh * 60)}."] if hh else []) + ([f"{_hm(st + hh * 60)} + {mm} min = {_hm(end)}."] if mm else [])
        tq = rng.choice([f"A train leaves at {_hm(st)} and the journey takes {dtxt.strip()}. At what time does it arrive?",
                         f"A workshop starts at {_hm(st)} and runs for {dtxt.strip()}. When does it finish?", f"What time is it {dtxt.strip()} after {_hm(st)}?"])
    else:
        dtxt = (f"{hh}小时" if hh else "") + (f"{mm}分钟" if mm else "")
        steps = ([f"{_hm(st)}加{hh}小时是{_hm(st + hh * 60)}。"] if hh else []) + ([f"{_hm(st + hh * 60)}再加{mm}分钟是{_hm(end)}。"] if mm else [])
        tq = rng.choice([f"一列火车{_hm(st)}出发，行程{dtxt}，几点到达？", f"一个讲座{_hm(st)}开始，持续{dtxt}，几点结束？", f"{_hm(st)}之后{dtxt}是几点？"])
    al = [f"{end // 60:02d}:{end % 60:02d}", _ampm(end), _ampm(end).lower()]
    al = [a for a in dict.fromkeys(al) if a != _hm(end)]
    return mk(T, lang, tq, "text", _hm(end), steps, diff, aliases=al, meta=dict(mode="clock"))


def _ar_tree(rng, d):
    if d == 0 or rng.random() < 0.25:
        return ("n", rng.randint(-9, 20))
    op = rng.choice("+-*+-")
    return (op, _ar_tree(rng, d - 1), _ar_tree(rng, d - 1))


def _ar_val(t):
    if t[0] == "n": return t[1]
    a, b = _ar_val(t[1]), _ar_val(t[2])
    return a + b if t[0] == "+" else (a - b if t[0] == "-" else a * b)


def _ar_render(t, S, top=True):
    if t[0] == "n": return f"({t[1]})" if t[1] < 0 and not top else str(t[1])
    s = f"{_ar_render(t[1], S, False)} {S[t[0]]} {_ar_render(t[2], S, False)}"
    return s if top else f"({s})"


def _ar_reduce(t):
    if t[0] == "n": return t, None
    if t[1][0] == "n" and t[2][0] == "n": return ("n", _ar_val(t)), t
    for i in (1, 2):
        if t[i][0] != "n":
            nk, sub = _ar_reduce(t[i]); new = list(t); new[i] = nk
            return tuple(new), sub


def g_arith(rng, lang):
    diff = pick_diff(rng)
    d = 2 if diff != "hard" else 3
    for _ in range(40):
        t = _ar_tree(rng, d)
        v = _ar_val(t)
        n_ops = _ar_count(t)
        if abs(v) > 5000: continue
        if (diff == "easy" and n_ops == 2) or (diff == "medium" and 3 <= n_ops <= 4) or (diff == "hard" and 5 <= n_ops <= 9): break
    else:
        return None
    S = rng.choice([{"+": "+", "-": "-", "*": "*"}, {"+": "+", "-": "−", "*": "×"}])
    e = _ar_render(t, S)
    steps = []; cur = t
    while cur[0] != "n":
        cur, sub = _ar_reduce(cur)
        steps.append(f"{_ar_render(sub, S)} = {_ar_val(sub)}" + ("." if lang == "en" else "。"))
    en = lang == "en"
    tq = rng.choice([f"Compute {e}.", f"What is the value of {e}?", f"Evaluate: {e}", f"Calculate the result of {e}.", f"Work out {e}.",
                     f"Find the value of the expression {e}."]) if en else \
        rng.choice([f"请计算下面算式的值：{e}", f"算式 {e} 等于多少？", f"求表达式 {e} 的值是多少。", f"算一算 {e} 的结果是多少。",
                    f"请计算这个式子：{e}", f"表达式 {e} 的值是多少？"])

    return mk("algorithmic.arithmetic", lang, tq, "num", str(v), steps, diff, meta=dict(ops=_ar_count(t)))


def _ar_count(t):
    return 0 if t[0] == "n" else 1 + _ar_count(t[1]) + _ar_count(t[2])


def _seq_fits(xs):
    """dict family -> predicted next term for every family that fits xs"""
    out = {}
    L = len(xs)
    d1 = [b - a for a, b in zip(xs, xs[1:])]
    d2 = [b - a for a, b in zip(d1, d1[1:])]
    d3 = [b - a for a, b in zip(d2, d2[1:])]
    if len(set(d1)) == 1: out["arith"] = xs[-1] + d1[0]
    if len(d2) >= 2 and len(set(d2)) == 1: out["quad"] = xs[-1] + d1[-1] + d2[0]
    if len(d3) >= 2 and len(set(d3)) == 1: out["cubic"] = xs[-1] + d1[-1] + d2[-1] + d3[0]
    if all(x != 0 for x in xs[:-1]) and all(b % a == 0 for a, b in zip(xs, xs[1:])):
        rs = {b // a for a, b in zip(xs, xs[1:])}
        if len(rs) == 1: out["geom"] = xs[-1] * rs.pop()
    if L >= 4 and all(xs[i] == xs[i - 1] + xs[i - 2] for i in range(2, L)): out["fib"] = xs[-1] + xs[-2]
    if L >= 5 and len(set(d1[0::2])) == 1 and len(set(d1[1::2])) == 1:
        out["alt"] = xs[-1] + (d1[0] if (L - 1) % 2 == 0 else d1[1])
    if L >= 6:
        ev, od = xs[0::2], xs[1::2]
        de, do = {b - a for a, b in zip(ev, ev[1:])}, {b - a for a, b in zip(od, od[1:])}
        if len(de) == 1 and len(do) == 1:
            out["inter"] = (ev[-1] + de.pop()) if L % 2 == 0 else (od[-1] + do.pop())
    if L >= 4 and xs[1] != xs[0]:
        # x_{n+1} = r x_n + c with integer r, c
        den = xs[1] - xs[0]; num = xs[2] - xs[1]
        if num % den == 0:
            r = num // den; c = xs[1] - r * xs[0]
            if all(xs[i + 1] == r * xs[i] + c for i in range(L - 1)): out["linrec"] = r * xs[-1] + c
    return out


def _pm(x, d):
    return f"{x} + {d}" if d >= 0 else f"{x} − {-d}"


def g_sequence(rng, lang):
    diff = pick_diff(rng)
    fam = "arith" if diff == "easy" else rng.choices(["quad", "alt", "inter", "fib", "linrec", "arith", "geom", "cubic"],
                                                    [.26, .2, .2, .13, .13, .06, .015, .005])[0]
    en = lang == "en"
    L = rng.randint(5, 8)
    if fam == "arith":
        a, d = rng.randint(-200, 500), rng.choice([x for x in range(-60, 61) if x])
        xs = [a + d * i for i in range(L)]
    elif fam == "geom":
        a, r = rng.randint(1, 60), rng.choice([2, 3, -2, -3, 4, 5]); L = min(L, 6)
        xs = [a * r ** i for i in range(L)]
    elif fam == "quad":
        a, b, c = rng.choice([1, 2, 3, 4, -1, -2, -3]), rng.randint(-15, 15), rng.randint(-50, 50)
        n0 = rng.randint(0, 3)
        xs = [a * i * i + b * i + c for i in range(n0, n0 + L)]
    elif fam == "cubic":
        L = 6; c = rng.randint(-200, 300)
        xs = [i ** 3 + c for i in range(1, L + 1)]
    elif fam == "fib":
        x0, x1 = rng.randint(-50, 80), rng.randint(-50, 80)
        xs = [x0, x1]
        while len(xs) < L: xs.append(xs[-1] + xs[-2])
    elif fam == "alt":
        a, p, q = rng.randint(-50, 100), rng.randint(-15, 20), rng.randint(-15, 20)
        if p == q: return None
        xs = [a]
        for i in range(L - 1): xs.append(xs[-1] + (p if i % 2 == 0 else q))
    elif fam == "linrec":
        r, c, x = rng.choice([2, 3, -2, 4]), rng.randint(-30, 30), rng.randint(1, 60)
        L = min(L, 6)
        xs = [x]
        while len(xs) < L: xs.append(r * xs[-1] + c)
    else:
        L = rng.choice([6, 7])
        a, da, b, db = rng.randint(1, 30), rng.randint(-6, 9), rng.randint(1, 30), rng.randint(-6, 9)
        if da == db: return None
        xs = [(a + da * (i // 2)) if i % 2 == 0 else (b + db * (i // 2)) for i in range(L)]
    fits = _seq_fits(xs)
    if fam not in fits or len(set(fits.values())) != 1: return None
    nxt = fits[fam]
    if abs(nxt) > 100000: return None
    d1 = [b - a for a, b in zip(xs, xs[1:])]
    fmt = lambda v: ", ".join(map(str, v))
    if fam == "arith":
        steps = [f"Each term changes by {d1[0]}." if en else f"每一项都比前一项{'增加' if d1[0] > 0 else '减少'}{abs(d1[0])}。",
                 f"{_pm(xs[-1], d1[0])} = {nxt}." if en else f"{_pm(xs[-1], d1[0])} = {nxt}。"]
    elif fam == "geom":
        r = xs[1] // xs[0]
        steps = [f"Each term is the previous one times {r}." if en else f"每一项都是前一项的{r}倍。", f"{xs[-1]} × {r} = {nxt}." if en else f"{xs[-1]} × {r} = {nxt}。"]
    elif fam == "quad":
        d2 = d1[1] - d1[0]
        steps = [f"Differences: {fmt(d1)}; they change by {d2} each time." if en else f"相邻差为{fmt(d1)}，差每次变化{d2}。",
                 f"Next difference {d1[-1] + d2}, so {_pm(xs[-1], d1[-1] + d2)} = {nxt}." if en else f"下一个差是{d1[-1] + d2}，所以{_pm(xs[-1], d1[-1] + d2)} = {nxt}。"]
    elif fam == "cubic":
        c = xs[0] - 1
        steps = [f"The terms are n³ + {c} for n = 1, 2, 3, ..." if en else f"各项为n³ + {c}（n = 1, 2, 3, …）。",
                 f"For n = {L + 1}: {L + 1}³ + {c} = {nxt}." if en else f"n = {L + 1}时：{L + 1}³ + {c} = {nxt}。"]
        if c < 0: steps = [s.replace(f"+ {c}", f"− {-c}") for s in steps]
    elif fam == "fib":
        steps = [f"Each term is the sum of the two before it (e.g. {xs[2]} = {xs[0]} + {xs[1]})." if en else f"每一项等于前两项之和（如{xs[2]} = {xs[0]} + {xs[1]}）。",
                 f"{xs[-2]} + {xs[-1]} = {nxt}." if en else f"{xs[-2]} + {xs[-1]} = {nxt}。"]
    elif fam == "alt":
        p, q = d1[0], d1[1]; nd = p if (L - 1) % 2 == 0 else q
        steps = [f"The differences alternate: {p}, {q}, {p}, {q}, ..." if en else f"相邻差交替为{p}、{q}、{p}、{q}……",
                 f"Next comes {nd}: {_pm(xs[-1], nd)} = {nxt}." if en else f"下一个差是{nd}：{_pm(xs[-1], nd)} = {nxt}。"]
    elif fam == "linrec":
        r = (xs[2] - xs[1]) // (xs[1] - xs[0]); c = xs[1] - r * xs[0]
        cs = f"+ {c}" if c >= 0 else f"− {-c}"
        steps = [f"Each term is {r} times the previous one {cs} (e.g. {xs[1]} = {r}×{xs[0]} {cs})." if en else f"每一项等于前一项乘{r}再{'加' if c >= 0 else '减'}{abs(c)}（如{xs[1]} = {r}×{xs[0]} {cs}）。",
                 f"{r} × {xs[-1]} {cs} = {nxt}." if en else f"{r} × {xs[-1]} {cs} = {nxt}。"]
    else:
        ev, od = xs[0::2], xs[1::2]
        steps = [f"Odd positions: {fmt(ev)} (step {ev[1] - ev[0]}); even positions: {fmt(od)} (step {od[1] - od[0]})." if en else
                 f"奇数位：{fmt(ev)}（公差{ev[1] - ev[0]}）；偶数位：{fmt(od)}（公差{od[1] - od[0]}）。",
                 (f"The next term is in the {'even' if L % 2 == 1 else 'odd'} positions: {nxt}." if en else f"下一项属于{'偶数位' if L % 2 == 1 else '奇数位'}：{nxt}。")]
    s = fmt(xs)
    tq = rng.choice([f"What number comes next: {s}, ...?", f"Find the next term of the sequence {s}.", f"Continue the pattern: {s}, ?",
                     f"Which number should follow in {s}?", f"The sequence {s} follows a simple rule. What is the next number?",
                     f"Give the next value in this sequence: {s}", f"Look at the numbers {s}. Which number comes after them?",
                     f"Predict the following term: {s}, __", f"What should replace the question mark? {s}, ?", f"Extend the list {s} by one more term."]) if en else \
        rng.choice([f"下一个数是什么：{s}，……？", f"求数列 {s} 的下一项。", f"按规律填数：{s}，？", f"数列 {s} 后面应该接哪个数？",
                    f"数列 {s} 遵循一个简单规律，下一个数是多少？", f"写出这个数列的下一项：{s}", f"观察这组数：{s}。接下来是哪个数？",
                    f"按照规律，{s} 之后应填什么数？", f"问号处应填几？{s}，？", f"找规律，写出 {s} 的下一个数。"])
    return mk("algorithmic.sequence", lang, tq, "num", str(nxt), steps, diff, meta=dict(family=fam))


_SET_WORDS = [("apple", "苹果"), ("pear", "梨"), ("grape", "葡萄"), ("cherry", "樱桃"), ("lemon", "柠檬"), ("mango", "芒果"), ("melon", "甜瓜"),
              ("peach", "桃子"), ("plum", "李子"), ("kiwi", "猕猴桃"), ("lime", "青柠"), ("fig", "无花果"), ("date", "椰枣"), ("guava", "番石榴")]


def g_sets(rng, lang):
    diff = pick_diff(rng)
    en = lang == "en"
    words = rng.random() < 0.4
    if words:
        U = [w[0 if en else 1] for w in rng.sample(_SET_WORDS, 10)]
    else:
        U = rng.sample(range(1, 40), 12)
    k = rng.randint(3, 5) if diff == "easy" else rng.randint(4, 7)
    A = rng.sample(U, k); B = rng.sample(U, rng.randint(3, 7))
    C = rng.sample(U, rng.randint(3, 6)) if diff == "hard" else None
    ops = ["union", "inter", "diff", "sym"]
    op = rng.choice(ops)
    sA, sB = set(A), set(B)
    if C is None:
        res = {"union": sA | sB, "inter": sA & sB, "diff": sA - sB, "sym": sA ^ sB}[op]
    else:
        op2 = rng.choice(["inter", "diff"])
        mid = sA | sB
        res = (mid & set(C)) if op2 == "inter" else (mid - set(C))
    appear = list(dict.fromkeys(A + B + (C or [])))
    srt = lambda s: sorted(s) if not words else [x for x in appear if x in s]
    fmtl = lambda xs: "{" + ", ".join(map(str, xs)) + "}"
    count_mode = rng.random() < 0.3 or not res
    name = {"union": ("A ∪ B", "the union of A and B", "A与B的并集"), "inter": ("A ∩ B", "the intersection of A and B", "A与B的交集"),
            "diff": ("A − B", "the elements of A that are not in B", "属于A但不属于B的元素"), "sym": ("A △ B", "the elements in exactly one of A and B", "恰好属于A、B之一的元素")}
    if C is None:
        nm = name[op]
        expl = {"union": ("Combine both lists without repeats", "把两个集合合并并去掉重复元素"),
                "inter": ("Keep the elements that appear in both", "保留两个集合共有的元素"),
                "diff": ("Remove from A everything that is also in B", "从A中去掉同时属于B的元素"),
                "sym": ("Keep elements in A or B but not in both", "保留只属于其中一个集合的元素")}[op]
        steps = [f"{expl[0]}: {fmtl(srt(res))}." if en else f"{expl[1]}：{fmtl(srt(res))}。"]
        if op == "sym":
            steps.insert(0, f"Common elements to exclude: {fmtl(srt(sA & sB))}." if en else f"需要排除的共同元素：{fmtl(srt(sA & sB))}。")
        expr_en, expr_zh = nm[0], nm[0]
    else:
        mid = sA | sB
        steps = [f"A ∪ B = {fmtl(srt(mid))}." if en else f"A ∪ B = {fmtl(srt(mid))}。",
                 (f"Intersect with C: {fmtl(srt(res))}." if op2 == "inter" else f"Remove the elements of C: {fmtl(srt(res))}.") if en else
                 (f"再与C取交集：{fmtl(srt(res))}。" if op2 == "inter" else f"再去掉C中的元素：{fmtl(srt(res))}。")]
        expr_en = expr_zh = "(A ∪ B) ∩ C" if op2 == "inter" else "(A ∪ B) − C"
    defs = f"A = {fmtl(A)}\nB = {fmtl(B)}" + (f"\nC = {fmtl(C)}" if C else "")
    if count_mode:
        steps.append(f"That is {len(res)} element{'s' if len(res) != 1 else ''}." if en else f"共{len(res)}个元素。")
        tq = rng.choice([f"How many elements does {expr_en} have?", f"What is the size of {expr_en}?", f"Count the elements of {expr_en}."]) if en else \
            rng.choice([f"集合{expr_zh}有多少个元素？", f"{expr_zh}的元素个数是多少？", f"数一数集合{expr_zh}中有几个元素。"])
        return mk("algorithmic.sets", lang, defs + "\n" + tq, "num", str(len(res)), steps, diff, meta=dict(op=op if C is None else "3set"))
    tq = rng.choice([f"List the elements of {expr_en}.", f"What is {expr_en}?", f"Write out the set {expr_en}.", f"Which elements belong to {expr_en}?",
                     f"Compute {expr_en}.", f"Give all members of {expr_en}."]) if en else \
        rng.choice([f"写出{expr_zh}的所有元素。", f"集合{expr_zh}由哪些元素组成？", f"求集合{expr_zh}的全部元素。", f"哪些元素属于集合{expr_zh}？",
                    f"请计算集合{expr_zh}。", f"列出集合{expr_zh}中的元素。"])
    gold = [str(x) for x in srt(res)]
    return mk("algorithmic.sets", lang, defs + "\n" + tq, "list", gold, steps, diff, list_ordered=False, meta=dict(op=op if C is None else "3set"))


# =========================================================================================================================
# registry
# =========================================================================================================================
_L2 = ("en", "zh")
GENERATORS = {
    "logic_deduction.rules_open": dict(fn=g_rules_open, langs=_L2, weight=1.4),
    "logic_deduction.rules_closed": dict(fn=g_rules_closed, langs=_L2, weight=0.8),
    "logic_deduction.ontology": dict(fn=g_ontology, langs=_L2, weight=1.0),
    "logic_deduction.folio": dict(fn=g_folio, langs=_L2, weight=1.4),
    "logic_deduction.syllogism": dict(fn=g_syllogism, langs=_L2, weight=0.7),
    "kinship.relation": dict(fn=g_kinship, langs=_L2, weight=1.2),
    "kinship.relation_mc": dict(fn=g_kinship_mc, langs=_L2, weight=0.6),
    "puzzle.knights_knaves": dict(fn=g_knights, langs=_L2, weight=1.2),
    "puzzle.zebra": dict(fn=g_zebra, langs=_L2, weight=1.2),
    "puzzle.ordering": dict(fn=g_ordering, langs=_L2, weight=1.0),
    "puzzle.truth_chain": dict(fn=g_truth_chain, langs=_L2, weight=0.6),
    "puzzle.free_slot": dict(fn=g_free_slot, langs=_L2, weight=0.5),
    "puzzle.timeline": dict(fn=g_timeline, langs=_L2, weight=0.5),
    "algorithmic.boolean": dict(fn=g_boolean, langs=_L2, weight=0.5),
    "algorithmic.brackets": dict(fn=g_brackets, langs=_L2, weight=0.5),
    "algorithmic.word_sort": dict(fn=g_word_sort, langs=_L2, weight=0.5),
    "algorithmic.counting": dict(fn=g_counting, langs=_L2, weight=0.5),
    "algorithmic.swaps": dict(fn=g_swaps, langs=_L2, weight=0.6),
    "algorithmic.navigation": dict(fn=g_navigation, langs=_L2, weight=0.6),
    "algorithmic.dates": dict(fn=g_dates, langs=_L2, weight=0.7),
    "algorithmic.arithmetic": dict(fn=g_arith, langs=_L2, weight=0.5),
    "algorithmic.sequence": dict(fn=g_sequence, langs=_L2, weight=0.5),
    "algorithmic.sets": dict(fn=g_sets, langs=_L2, weight=0.4),
}


def generate(rng, task, lang, max_tries=50):
    fn = GENERATORS[task]["fn"]
    for _ in range(max_tries):
        it = fn(rng, lang)
        if it is not None: return it
    return None


# =========================================================================================================================
# self-test
# =========================================================================================================================
def _step_len_bad(it):
    bad = 0
    for s in it["steps"]:
        if it["lang"] == "en" and len(s.split()) > 45: bad += 1
        if it["lang"] == "zh" and len(s) > 90: bad += 1
    return bad


def _qkey(it):
    return it["question"] + "||" + json.dumps(it.get("choices"), ensure_ascii=False)


def _main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--examples", type=int, default=2)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    tasks = [t for t in GENERATORS if a.only in t]
    rows = []
    shown = []
    tot_items = 0; tot_time = 0.0; tot_w = 0.0; w_time = 0.0
    for t in tasks:
        for lang in GENERATORS[t]["langs"]:
            rng = random.Random(f"{a.seed}-{t}-{lang}")
            items, rej, bad = [], 0, collections.Counter()
            t0 = time.time()
            tries = 0
            while len(items) < a.n and tries < a.n * 30:
                tries += 1
                try:
                    it = GENERATORS[t]["fn"](rng, lang)
                except Exception as e:  # noqa
                    bad["exception:" + type(e).__name__ + ":" + str(e)[:60]] += 1
                    continue
                if it is None:
                    rej += 1; continue
                v = fmt_item.validate(it)
                if v: bad[v] += 1; continue
                items.append(it)
            dt = time.time() - t0
            keys = collections.Counter(_qkey(it) for it in items)
            dup = sum(c - 1 for c in keys.values())
            longst = sum(_step_len_bad(it) for it in items)
            nst = sum(len(it["steps"]) for it in items)
            diffs = collections.Counter(it["difficulty"] for it in items)
            golds = collections.Counter(str(it["gold"]) for it in items if it["atype"] in ("tf", "tfu", "yesno", "mc"))
            rows.append((t, lang, len(items), 100.0 * rej / max(1, tries), sum(bad.values()), 100.0 * dup / max(1, len(items)),
                         len(items) / max(dt, 1e-9), longst, nst / max(1, len(items)), 100.0 * diffs["easy"] / max(1, len(items)),
                         dict(golds.most_common(4)), dict(bad.most_common(3))))
            tot_items += len(items); tot_time += dt
            w = GENERATORS[t]["weight"]; tot_w += w; w_time += w * dt / max(1, len(items))
            r2 = random.Random(a.seed)
            shown.append((t, lang, r2.sample(items, min(a.examples, len(items)))))
    print(f"{'task':32s} {'lang':4s} {'n':>5s} {'rej%':>6s} {'inval':>5s} {'dup%':>6s} {'it/s':>7s} {'longst':>6s} {'st/it':>5s} {'easy%':>5s}  gold-dist / errors")
    for r in rows:
        print(f"{r[0]:32s} {r[1]:4s} {r[2]:5d} {r[3]:6.1f} {r[4]:5d} {r[5]:6.2f} {r[6]:7.0f} {r[7]:6d} {r[8]:5.1f} {r[9]:5.1f}  {r[10]} {r[11] or ''}")
    print(f"\nall: {tot_items} items in {tot_time:.1f}s = {tot_items / max(tot_time, 1e-9):.0f} items/s (uniform); "
          f"weighted mix ~ {tot_w / max(w_time, 1e-12):.0f} items/s on one core")
    if a.quiet: return
    for t, lang, exs in shown:
        for it in exs:
            print("\n" + "=" * 100)
            print(f"[{t} | {lang} | {it['atype']} | {it['difficulty']}]")
            print(it["question"])
            if it.get("choices"): print("CHOICES:", it["choices"])
            for i, s in enumerate(it["steps"]): print(f"  step{i + 1}: {s}")
            print("GOLD:", json.dumps(it["gold"], ensure_ascii=False), "| aliases:", it.get("aliases"))


if __name__ == "__main__":
    _main()
