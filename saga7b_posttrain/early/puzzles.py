"""Programmatic logic puzzles with exact answers (en + zh): siblings, sun/shadow directions, orderings, weekday arithmetic,
age equations, counting. make(n) -> [{'q', 'gold', 'kind', 'lang'}]"""
import random
DIR = ['north', 'east', 'south', 'west']; DZ = {'north': '北', 'east': '东', 'south': '南', 'west': '西'}
WD = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']; WZ = ['星期一', '星期二', '星期三', '星期四', '星期五', '星期六', '星期日']
NM = ['David', 'Liam', 'Omar', 'Kenji', 'Mateo', 'Arjun']; NF = ['Anna', 'Mia', 'Sofia', 'Leila', 'Yuki', 'Priya']
ZM = ['小明', '李雷', '王强', '张伟']; ZF = ['小红', '韩梅梅', '李娜', '王芳']
def siblings(R, zh):
    s, b = R.randint(1, 5), R.randint(1, 4)
    if R.random() < 0.5:
        n = R.choice(ZM if zh else NM)
        q = f"{n}有{s}个姐妹，每个姐妹都有{b}个兄弟。{n}有几个兄弟？" if zh else f"{n} has {s} sisters. Each of his sisters has {b} brother{'s' if b > 1 else ''}. How many brothers does {n} have?"
        return q, str(b - 1)
    n = R.choice(ZF if zh else NF)
    q = f"{n}有{b}个兄弟和{s}个姐妹。{n}的一个兄弟有几个姐妹？" if zh else f"{n} has {b} brothers and {s} sisters. How many sisters does one of {n}'s brothers have?"
    return q, str(s + 1)
def shadow(R, zh):
    morning = R.random() < 0.5; sun = 'east' if morning else 'west'; sh = 'west' if morning else 'east'
    rel = R.choice(['right', 'left', 'behind', 'in front of'])
    off = {'right': 1, 'left': 3, 'behind': 2, 'in front of': 0}[rel]
    face = DIR[(DIR.index(sh) - off) % 4]
    if R.random() < 0.5:
        t = ('早上太阳刚升起后' if morning else '傍晚太阳快落山时') if zh else ('One morning just after sunrise' if morning else 'One evening just before sunset')
        rz = {'right': '右边', 'left': '左边', 'behind': '身后', 'in front of': '正前方'}[rel]
        q = f"{t}，一个人站着，他的影子正好落在他的{rz}。他面朝哪个方向？（东/南/西/北）" if zh else f"{t}, a person is standing and their shadow falls {dict(right='exactly to their right', left='exactly to their left', behind='directly behind them')[rel] if rel != 'in front of' else 'directly in front of them'}. Which direction are they facing (north, east, south, west)?"
        return q, (DZ[face] if zh else face)
    t = ('早上太阳刚升起后' if morning else '傍晚太阳快落山时') if zh else ('One morning just after sunrise' if morning else 'One evening just before sunset')
    q = f"{t}，一根旗杆的影子指向哪个方向？（东/南/西/北）" if zh else f"{t}, in which direction does the shadow of a flagpole point (north, east, south, west)?"
    return q, (DZ[sh] if zh else sh)
def order(R, zh):
    ppl = R.sample(ZM + ZF if zh else NM + NF, 4); R.shuffle(ppl); facts = [(ppl[i], ppl[i + 1]) for i in range(3)]; R.shuffle(facts)
    tall = R.random() < 0.5
    if zh: s = '；'.join(f"{a}比{b}{'高' if tall else '矮'}" for a, b in facts); q = f"{s}。谁最{'矮' if tall else '高'}？"
    else: s = ' '.join(f"{a} is {'taller' if tall else 'shorter'} than {b}." for a, b in facts); q = f"{s} Who is the {'shortest' if tall else 'tallest'}?"
    return q, ppl[-1]
def weekday(R, zh):
    d, n = R.randrange(7), R.randint(10, 400); ans = (d + n) % 7
    return (f"今天是{WZ[d]}，{n}天后是星期几？" if zh else f"Today is {WD[d]}. What day of the week will it be in {n} days?"), (WZ[ans] if zh else WD[ans])
def ages(R, zh):
    b = R.randint(4, 20); k = R.randint(2, 4); y = R.randint(2, 10); a = k * (b + y) - y
    if a <= b: return ages(R, zh)
    q = f"现在哥哥{a}岁，妹妹{b}岁。多少年后哥哥的年龄正好是妹妹的{k}倍？" if zh else f"An older brother is {a} and his sister is {b}. In how many years will the brother be exactly {k} times as old as his sister?"
    return q, str(y)
def legs(R, zh):
    c, d = R.randint(2, 20), R.randint(2, 20); heads, lg = c + d, 2 * c + 4 * d
    q = f"笼子里有鸡和兔子，共{heads}个头，{lg}条腿。兔子有几只？" if zh else f"A farm has chickens and rabbits: {heads} heads and {lg} legs in total. How many rabbits are there?"
    return q, str(d)
GEN = [siblings, shadow, order, weekday, ages, legs]
def make(n, seed=13):
    R = random.Random(seed); out = []
    for i in range(n):
        g = GEN[i % len(GEN)]; zh = R.random() < 0.5; q, a = g(R, zh)
        out.append(dict(q=q, gold=a, kind=g.__name__, lang='zh' if zh else 'en'))
    return out
if __name__ == '__main__':
    for x in make(12): print(x)


# ---- deterministic step-by-step solutions (no teacher needed) ----
import re as _re
def solve(p):
    q, g, k, zh = p['q'], p['gold'], p['kind'], p['lang'] == 'zh'
    nums = [int(x) for x in _re.findall(r'\d+', q)]
    if k == 'siblings':
        if '姐妹，每个' in q or 'sisters. Each' in q:
            s, b = nums[0], nums[1]
            return (f"每个姐妹的{b}个兄弟里，已经包括了题目里的这个人自己。所以除了他自己，他还有 {b} - 1 = {g} 个兄弟。\n所以答案是{g}。" if zh else
                    f"Each sister's {b} brother(s) include the person himself. So apart from himself he has {b} - 1 = {g} brother(s).\nSo the answer is {g}.")
        b, s = nums[0], nums[1]
        return (f"她的兄弟和她是同一家人。兄弟的姐妹包括她自己和她的{s}个姐妹，一共 {s} + 1 = {g} 个。\n所以答案是{g}。" if zh else
                f"Her brother belongs to the same family. His sisters are her {s} sister(s) plus her, so {s} + 1 = {g}.\nSo the answer is {g}.")
    if k == 'shadow':
        morning = ('早上' in q) or ('morning' in q)
        sun, sh = (('东', '西') if morning else ('西', '东')) if zh else (('east', 'west') if morning else ('west', 'east'))
        if '旗杆' in q or 'flagpole' in q:
            return (f"{'早上' if morning else '傍晚'}太阳在{sun}边，影子总是指向背对太阳的方向，所以影子指向{sh}。\n所以答案是{g}。" if zh else
                    f"In the {'morning' if morning else 'evening'} the sun is in the {sun}. A shadow points away from the sun, so it points {sh}.\nSo the answer is {g}.")
        return (f"{'早上' if morning else '傍晚'}太阳在{sun}边，影子指向{sh}边。已知影子在他的那个方向上，反推他的朝向：他面朝{g}时，{sh}边正好在那个位置。\n所以答案是{g}。" if zh else
                f"In the {'morning' if morning else 'evening'} the sun is in the {sun}, so shadows point {sh}. The shadow is on the stated side of the person, so we turn until {sh} is on that side: that happens when facing {g}.\nSo the answer is {g}.")
    if k == 'order':
        pairs = _re.findall(r'(\S+?)比(\S+?)(高|矮)', q) if zh else _re.findall(r'(\w+) is (taller|shorter) than (\w+)', q)
        if zh: rel = pairs[0][2]; pairs = [(a, b) for a, b, _ in pairs]
        else: rel = pairs[0][1]; pairs = [(a, c) for a, _, c in pairs]
        nxt = dict(pairs); start = [a for a, _ in pairs if a not in nxt.values()][0]; chain = [start]
        while chain[-1] in nxt: chain.append(nxt[chain[-1]])
        sep = ' > ' if rel in ('高', 'taller') else ' < '
        return (f"把条件串起来：{sep.join(chain)}（按身高）。所以最{'矮' if rel == '高' else '高'}的是{g}。" if zh else
                f"Chaining the comparisons by height: {sep.join(chain)}. So the {'shortest' if rel == 'taller' else 'tallest'} is {g}.")
    if k == 'weekday':
        n = nums[-1]; r = n % 7
        return (f"一周7天，{n} ÷ 7 余 {r}，所以等于往后数 {r} 天，得到{g}。\n所以答案是{g}。" if zh else
                f"A week has 7 days. {n} mod 7 = {r}, so count {r} day(s) forward: {g}.\nSo the answer is {g}.")
    if k == 'ages':
        a, b, kk = nums[0], nums[1], nums[2]
        return (f"设 x 年后：{a} + x = {kk} × ({b} + x)。展开得 {a} + x = {kk*b} + {kk}x，所以 {a - kk*b} = {kk-1}x，x = {g}。\n所以答案是{g}。" if zh else
                f"Let x be the years: {a} + x = {kk}({b} + x) -> {a} + x = {kk*b} + {kk}x -> {a - kk*b} = {kk-1}x -> x = {g}.\nSo the answer is {g}.")
    if k == 'legs':
        h, l = nums[0], nums[1]
        return (f"假设全是鸡，有 {2*h} 条腿；实际多了 {l} - {2*h} = {l-2*h} 条。每只兔子比鸡多2条腿，所以兔子有 {l-2*h} ÷ 2 = {g} 只。\n所以答案是{g}。" if zh else
                f"If all {h} were chickens there would be {2*h} legs; there are {l - 2*h} extra. Each rabbit adds 2 legs, so rabbits = {l-2*h} / 2 = {g}.\nSo the answer is {g}.")


# ---- multi-step word problems (3-6 operations), exact integer answers, step-by-step solutions (en/zh) ----
ITEMS = [('apples', '个苹果', 'boxes', '箱'), ('books', '本书', 'shelves', '个书架'), ('cookies', '块饼干', 'trays', '个烤盘'), ('pencils', '支铅笔', 'packs', '盒'), ('eggs', '个鸡蛋', 'cartons', '盒')]
def multistep(R, zh):
    it, itz, cont, contz = R.choice(ITEMS); per = R.randint(4, 24); k = R.randint(3, 12); total = per * k
    steps_en, steps_zh, val = [f"{k} {cont} × {per} = {total} {it}"], [f"{k}{contz} × {per} = {total}{itz}"], total
    ops_en, ops_zh = [], []
    for _ in range(R.randint(2, 5)):
        op = R.choice(['give', 'buy', 'eat', 'double'] if val < 200 else ['give', 'eat'])
        if op == 'give' and val > 4: x = R.randint(1, val // 3); val -= x; ops_en.append(f"gives away {x}"); ops_zh.append(f"送出{x}{itz}"); steps_en.append(f"{val + x} - {x} = {val}"); steps_zh.append(f"{val + x} - {x} = {val}")
        elif op == 'buy': x = R.randint(2, 30); val += x; ops_en.append(f"buys {x} more"); ops_zh.append(f"又买了{x}{itz}"); steps_en.append(f"{val - x} + {x} = {val}"); steps_zh.append(f"{val - x} + {x} = {val}")
        elif op == 'eat' and val > 6: x = R.randint(1, val // 4); val -= x; ops_en.append(f"uses {x}"); ops_zh.append(f"用掉{x}{itz}"); steps_en.append(f"{val + x} - {x} = {val}"); steps_zh.append(f"{val + x} - {x} = {val}")
        elif op == 'double': val *= 2; ops_en.append("doubles what is left"); ops_zh.append("把剩下的数量翻倍"); steps_en.append(f"{val // 2} × 2 = {val}"); steps_zh.append(f"{val // 2} × 2 = {val}")
    share = R.choice([1, 2, 3, 4, 5]); 
    while val % share: share -= 1
    fin = val // share; n = R.choice(NM + NF) if not zh else R.choice(ZM + ZF)
    if zh:
        q = f"{n}有{k}{contz}，每{contz[-1]}{per}{itz}。接着，{n}" + "，".join(ops_zh) + (f"。最后把剩下的平均分给{share}个人，每人分到多少？" if share > 1 else "。最后还剩多少？")
        sol = "一步一步算：\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps_zh)) + (f"\n{len(steps_zh)+1}. {val} ÷ {share} = {fin}" if share > 1 else "") + f"\n所以答案是{fin}。"
    else:
        q = f"{n} has {k} {cont} with {per} {it} in each. Then {n} " + ", then ".join(ops_en) + (f". Finally the rest is shared equally among {share} people. How many does each person get?" if share > 1 else ". How many are left at the end?")
        sol = "Step by step:\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps_en)) + (f"\n{len(steps_en)+1}. {val} ÷ {share} = {fin}" if share > 1 else "") + f"\nSo the answer is {fin}."
    return q, str(fin), sol
def make_multistep(n, seed=99):
    R = random.Random(seed); out = []
    for i in range(n):
        zh = R.random() < 0.5; q, a, s = multistep(R, zh); out.append(dict(q=q, gold=a, kind='multistep', lang='zh' if zh else 'en', sol=s))
    return out
