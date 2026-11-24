"""Relational / perspective / pragmatic-logic puzzles with exact gold answers and deterministic step-by-step solutions (en + zh).
make2(n, seed) -> [{'q','gold','acc' (accepted answers),'cot','kind','lang'}]; kinds with cot=None (seating, knights) need a verified teacher CoT."""
import random, itertools
DIR = ['north', 'east', 'south', 'west']; DZ = dict(north='北', east='东', south='南', west='西')
WD = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']; WZ = ['星期一', '星期二', '星期三', '星期四', '星期五', '星期六', '星期日']
NM = ['David', 'Liam', 'Omar', 'Kenji', 'Mateo', 'Arjun', 'Noah', 'Felix']; NF = ['Anna', 'Mia', 'Sofia', 'Leila', 'Yuki', 'Priya', 'Emma', 'Chloe']
ZN = ['小明', '李雷', '王强', '张伟', '小红', '韩梅梅', '李娜', '王芳', '刘洋', '陈静']
ORD = lambda k: f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"
END = lambda zh, a: (f"\n所以答案是：{a}。" if str(a) in ('是', '否') else f"\n所以答案是{a}。") if zh else f"\nSo the answer is {a}."
ZF = ['小红', '韩梅梅', '李娜', '王芳', '陈静']

def race(R, zh):
    if R.random() < 0.35:
        k = R.randint(2, 6)
        q = f"跑步比赛中，你超过了第{k}名。你现在是第几名？" if zh else f"In a race, you overtake the runner in {ORD(k)} place. What place are you in now?"
        cot = (f"超过第{k}名，意味着你取代了他的位置，而他退到你身后。你前面的人没有变，所以你现在是第{k}名，不是第{k-1}名。" if zh else
               f"Passing the {ORD(k)}-place runner means you take their position and they drop behind you. Nobody ahead of them changed, so you are now {ORD(k)}, not {ORD(k-1)}.")
        return q, str(k), [str(k), ORD(k), f'第{k}'], cot + END(zh, f'第{k}名' if zh else ORD(k))
    p = R.randint(3, 9); steps, cur, lines = [], p, []
    for _ in range(R.randint(2, 3)):
        if R.random() < 0.5 and cur > 1:
            m = R.randint(1, min(2, cur - 1)); cur -= m
            steps.append((f"你超过了{m}个人" if zh else f"you pass {m} runner{'s' if m > 1 else ''}", m, -1))
        else:
            m = R.randint(1, 2); cur += m
            steps.append((f"有{m}个人超过了你" if zh else f"{m} runner{'s' if m > 1 else ''} pass{'es' if m == 1 else ''} you", m, +1))
    cur = p
    for s, m, d in steps:
        nxt = cur - m if d < 0 else cur + m
        lines.append((f"{s}：{cur} {'-' if d < 0 else '+'} {m} = 第{nxt}名" if zh else f"{s}: {cur} {'-' if d < 0 else '+'} {m} = {ORD(nxt)}")); cur = nxt
    seq = ('，然后'.join(s for s, _, _ in steps)) if zh else ', then '.join(s for s, _, _ in steps)
    q = f"一场跑步比赛中，你一开始是第{p}名。{seq}。你现在是第几名？" if zh else f"In a race you start in {ORD(p)} place. First {seq}. What place are you in now?"
    cot = ("从第%d名开始，逐步跟踪：\n" % p if zh else f"Start at {ORD(p)} and track each change:\n") + '\n'.join(lines)
    return q, str(cur), [str(cur), ORD(cur), f'第{cur}'], cot + END(zh, f'第{cur}名' if zh else ORD(cur))

def turns(R, zh):
    f0 = R.randrange(4); cur = f0; seq, lines = [], []
    for _ in range(R.randint(2, 4)):
        t = R.choice(['left', 'right', 'around', 'right', 'left'])
        d = dict(left=-1, right=1, around=2)[t]; nxt = (cur + d) % 4
        seq.append(dict(left='向左转', right='向右转', around='向后转')[t] if zh else dict(left='turn left', right='turn right', around='turn around')[t])
        lines.append((f"{seq[-1]}：{DZ[DIR[cur]]} → {DZ[DIR[nxt]]}" if zh else f"{seq[-1]}: {DIR[cur]} -> {DIR[nxt]}")); cur = nxt
    a = DZ[DIR[cur]] if zh else DIR[cur]
    q = (f"你面朝{DZ[DIR[f0]]}站着，然后依次{'、'.join(seq)}。现在你面朝哪个方向？" if zh else f"You are facing {DIR[f0]}. You {', then '.join(seq)}. Which direction are you facing now?")
    cot = ("按顺序（顺时针依次是北、东、南、西；右转是顺时针90度，左转是逆时针90度）：\n" if zh else "Clockwise the order is north, east, south, west; a right turn moves one step clockwise, a left turn one step counterclockwise:\n") + '\n'.join(lines)
    return q, a, [a], cot + END(zh, a)

def facing(R, zh):
    if R.random() < 0.5:
        side = R.choice(['left', 'right']); other = 'right' if side == 'left' else 'left'
        a, b = R.sample(ZN if zh else NM + NF, 2)
        q = (f"{a}和{b}面对面站着。{a}举起了{'左' if side == 'left' else '右'}手。从{b}的角度看，这只手在{b}的左边还是右边？" if zh else
             f"{a} and {b} stand face to face. {a} raises their {side} hand. From {b}'s point of view, is that hand on {b}'s left or right?")
        ans = ('右边' if side == 'left' else '左边') if zh else other
        cot = (f"两个人面对面时，方向是相反的：{a}的{'左' if side == 'left' else '右'}手正对着{b}的{'右' if side == 'left' else '左'}边。" if zh else
               f"When two people face each other their left and right are mirrored: {a}'s {side} hand is across from {b}'s {other} side.")
        return q, ans, [ans, ans.rstrip('边')] if zh else [ans], cot + END(zh, ans)
    f = R.randrange(4); side = R.choice(['left', 'right']); d = DIR[(f + (-1 if side == 'left' else 1)) % 4]
    q = (f"一个人面朝{DZ[DIR[f]]}站着，他伸出{'左' if side == 'left' else '右'}手指向身体{'左' if side == 'left' else '右'}侧。他的手指向哪个方向？" if zh else
         f"A person stands facing {DIR[f]} and points straight out to their {side}. Which direction are they pointing?")
    a = DZ[d] if zh else d
    cot = (f"面朝{DZ[DIR[f]]}时，右手边是顺时针方向的下一个方位，左手边是逆时针方向的下一个方位。所以{'左' if side == 'left' else '右'}边是{a}。" if zh else
           f"Facing {DIR[f]}, your right is the next direction clockwise and your left is the next counterclockwise. So the {side} is {a}.")
    return q, a, [a], cot + END(zh, a)

KIN_EN = [(['mother', 'brother'], ['uncle']), (['father', 'sister'], ['aunt']), (['mother', 'sister'], ['aunt']), (['father', 'brother'], ['uncle']),
          (['father', 'father'], ['grandfather', 'grandpa']), (['mother', 'mother'], ['grandmother', 'grandma']), (['brother', 'son'], ['nephew']), (['sister', 'daughter'], ['niece']),
          (['mother', 'brother', 'son'], ['cousin']), (['father', 'sister', 'daughter'], ['cousin']), (['son', 'son'], ['grandson']), (['daughter', 'daughter'], ['granddaughter']),
          (['husband', 'mother'], ['mother-in-law']), (['wife', 'father'], ['father-in-law']), (['sister', 'husband'], ['brother-in-law']), (['mother', 'mother', 'mother'], ['great-grandmother']),
          (['father', 'brother', 'wife'], ['aunt']), (['uncle', 'son'], ['cousin']), (['aunt', 'daughter'], ['cousin']), (['brother', 'daughter'], ['niece'])]
STEP_EN = {('mother', 'brother'): 'uncle', ('father', 'brother'): 'uncle', ('father', 'sister'): 'aunt', ('mother', 'sister'): 'aunt', ('uncle', 'son'): 'cousin', ('aunt', 'daughter'): 'cousin',
           ('mother', 'mother'): 'grandmother', ('grandmother', 'mother'): 'great-grandmother', ('uncle', 'wife'): 'aunt'}
KIN_ZH = [('妈妈的兄弟', ['舅舅', '舅']), ('爸爸的哥哥', ['伯伯', '伯父', '大伯']), ('爸爸的弟弟', ['叔叔', '叔']), ('爸爸的姐妹', ['姑姑', '姑妈', '姑']), ('妈妈的姐妹', ['姨', '阿姨', '姨妈', '小姨']),
          ('妈妈的爸爸', ['外公', '姥爷', '外祖父']), ('爸爸的妈妈', ['奶奶', '祖母']), ('爸爸的爸爸', ['爷爷', '祖父']), ('妈妈的妈妈', ['外婆', '姥姥', '外祖母']),
          ('舅舅的儿子', ['表哥或表弟', '表哥', '表弟', '表兄弟']), ('叔叔的女儿', ['堂姐或堂妹', '堂姐', '堂妹', '堂姐妹']), ('姑姑的儿子', ['表哥或表弟', '表哥', '表弟', '表兄弟']), ('哥哥的儿子', ['侄子', '侄儿']), ('姐姐的儿子', ['外甥']),
          ('妻子的妈妈', ['岳母', '丈母娘']), ('丈夫的妈妈', ['婆婆']), ('姐姐的丈夫', ['姐夫']), ('哥哥的妻子', ['嫂子', '嫂嫂']), ('爸爸的哥哥的儿子', ['堂哥或堂弟', '堂哥', '堂弟', '堂兄弟']), ('妈妈的兄弟的女儿', ['表姐或表妹', '表姐', '表妹', '表姐妹'])]
def kin(R, zh):
    if zh:
        path, acc = R.choice(KIN_ZH); n = R.choice(ZN)
        q = f"{n}的{path}，是{n}的什么亲戚？"
        parts = path.split('的'); cot = f"逐层看：{'，'.join(parts)}。"
        if len(parts) == 3: cot += f"先看“{parts[0]}的{parts[1]}”，再看他的{parts[2]}。"
        if path.startswith('妈妈') and len(parts) > 1 and ('兄弟' in path or '姐妹' in path): cot += "妈妈那边的平辈亲戚的孩子，称“表”。" if len(parts) == 3 else ""
        if path.startswith('爸爸的哥哥的') or path.startswith('叔叔的'): cot += "爸爸兄弟的孩子，称“堂”。"
        if '或' in acc[0]: cot += "具体是哥/弟还是姐/妹，要看年龄大小，题目没说，所以两种都可能。"
        cot += f"所以是{acc[0]}。"
        return q, acc[0], acc, cot + END(zh, acc[0])
    path, acc = R.choice(KIN_EN); n = R.choice(NM + NF)
    q = f"Who is {n}'s {''.join(p + chr(39) + 's ' for p in path[:-1])}{path[-1]} to {n}? Give the relationship word."
    cot, cur = [], path[0]
    for p in path[1:]:
        nxt = STEP_EN.get((cur, p)) or (acc[0] if p == path[-1] else None)
        cot.append(f"{n}'s {cur}'s {p} = {n}'s {nxt}"); cur = nxt
    return q, acc[0], acc, 'Work outward one step at a time:\n' + '\n'.join(cot) + END(zh, acc[0])

OBJ_EN = [('marble', 'basket', 'box'), ('keys', 'drawer', 'cupboard'), ('chocolate', 'blue cup', 'green jar'), ('ring', 'red bag', 'jewelry box')]
OBJ_ZH = [('弹珠', '篮子', '盒子'), ('钥匙', '抽屉', '柜子'), ('巧克力', '蓝杯子', '绿罐子'), ('戒指', '红包包', '首饰盒')]
def objtrack(R, zh):
    o, c1, c2 = R.choice(OBJ_ZH if zh else OBJ_EN); a, b = R.sample(ZN if zh else NF + NM, 2)
    saw = R.random() < 0.3; askreal = R.random() < 0.3
    if zh:
        q = f"{a}把{o}放进{c1}，然后{'在一旁看着' if saw else '离开了房间'}。{b}把{o}从{c1}拿出来放进了{c2}。{'之后' + a + '回来了。' if not saw else ''}" + (f"{o}现在实际在哪里？" if askreal else f"{a}想拿{o}时，会先去哪里找？")
    else:
        q = f"{a} puts the {o} in the {c1} and then {'stays and watches' if saw else 'leaves the room'}. {b} moves the {o} from the {c1} to the {c2}.{' Then ' + a + ' comes back.' if not saw else ''} " + (f"Where is the {o} now?" if askreal else f"Where will {a} look for the {o} first?")
    if askreal:
        ans = c2; cot = f"问的是物品的实际位置。{b}已经把它移到了{c2}。" if zh else f"The question asks where the {o} actually is. {b} moved it to the {c2}."
    elif saw:
        ans = c2; cot = f"{a}一直看着{b}移动{o}，所以知道它在{c2}。" if zh else f"{a} watched {b} move it, so {a} knows it is in the {c2}."
    else:
        ans = c1; cot = (f"{a}离开时{o}还在{c1}里，没有看到{b}移动它。人会根据自己知道的信息去找，所以{a}会先去{c1}找，尽管它实际在{c2}。" if zh else
                         f"{a} left while the {o} was in the {c1} and did not see it being moved. People search based on what they believe, so {a} looks in the {c1} first, even though it is really in the {c2}.")
    return q, ans, [ans], cot + END(zh, ans)

SYL = [("All {A} are {B}. All {B} are {C}. Must all {A} be {C}?", 'yes', "Every {A} is a {B}, and every {B} is a {C}, so every {A} is a {C}.",
        "所有{A}都是{B}，所有{B}都是{C}。所有{A}一定都是{C}吗？", '是', "每个{A}都是{B}，每个{B}都是{C}，所以每个{A}都是{C}。"),
       ("All {A} are {B}. Some {B} are {C}. Must some {A} be {C}?", 'no', "The {B} that are {C} might all be ones that are not {A}. Nothing forces any {A} to be {C}.",
        "所有{A}都是{B}，有些{B}是{C}。一定有{A}是{C}吗？", '否', "是{C}的那些{B}，可能全都不是{A}。条件并不能保证有{A}是{C}。"),
       ("No {A} are {B}. All {C} are {A}. Can any {C} be {B}?", 'no', "Every {C} is an {A}, and no {A} is a {B}, so no {C} can be a {B}.",
        "没有{A}是{B}，所有{C}都是{A}。有没有可能某个{C}是{B}？", '否', "每个{C}都是{A}，而{A}都不是{B}，所以{C}不可能是{B}。"),
       ("Some {A} are {B}. All {B} are {C}. Must some {A} be {C}?", 'yes', "Take an {A} that is a {B}; since every {B} is a {C}, that {A} is also a {C}.",
        "有些{A}是{B}，所有{B}都是{C}。一定有{A}是{C}吗？", '是', "取一个是{B}的{A}，因为所有{B}都是{C}，所以这个{A}也是{C}。"),
       ("All {A} are {B}. Are all {B} necessarily {A}?", 'no', "'All {A} are {B}' does not reverse: there can be {B} that are not {A}.",
        "所有{A}都是{B}。是否所有{B}都一定是{A}？", '否', "“所有{A}都是{B}”不能反过来推，可能存在不是{A}的{B}。"),
       ("All {A} are {B}. No {C} are {B}. Can any {A} be {C}?", 'no', "Every {A} is a {B}, but no {C} is a {B}, so an {A} can never be a {C}.",
        "所有{A}都是{B}，没有{C}是{B}。有没有{A}可能是{C}？", '否', "{A}都是{B}，而{C}都不是{B}，所以{A}不可能是{C}。"),
       ("Some {A} are not {B}. All {C} are {B}. Must some {A} not be {C}?", 'yes', "An {A} that is not a {B} cannot be a {C}, because every {C} is a {B}.",
        "有些{A}不是{B}，所有{C}都是{B}。一定有{A}不是{C}吗？", '是', "那些不是{B}的{A}不可能是{C}，因为所有{C}都是{B}。"),
       ("If it rains, the ground gets wet. The ground is wet. Must it have rained?", 'no', "Wet ground has other possible causes (sprinklers, spills); this is affirming the consequent.",
        "如果下雨，地面就会湿。现在地面湿了。一定下过雨吗？", '否', "地面湿还有别的可能（洒水、泼水），由结果反推原因是不成立的。"),
       ("If it rains, the ground gets wet. The ground is dry. Did it rain?", 'no', "If it had rained the ground would be wet; it is dry, so it did not rain (modus tollens).",
        "如果下雨，地面就会湿。现在地面是干的。下过雨吗？", '否', "如果下过雨地面就会湿，现在是干的，所以没下雨。")]
NOUN_EN = ['bloops', 'razzies', 'lazzies', 'zorbs', 'cats', 'mammals', 'pilots', 'teachers', 'squares', 'rectangles', 'roses', 'flowers']
NOUN_ZH = ['布卢', '拉齐', '佐布', '猫', '哺乳动物', '飞行员', '老师', '正方形', '矩形', '玫瑰', '花']
def syllogism(R, zh):
    en, ga, ca, z, gz, cz = R.choice(SYL); A, B, C = R.sample(NOUN_ZH if zh else NOUN_EN, 3)
    if zh: q = z.format(A=A, B=B, C=C) + "（回答是或否）"; ans = gz; cot = cz.format(A=A, B=B, C=C)
    else: q = en.format(A=A, B=B, C=C) + " Answer yes or no, judging only from the statements."; ans = ga; cot = ca.format(A=A, B=B, C=C)
    return q, ans, [ans], cot + END(zh, ans)

WORDS = ['strawberry', 'banana', 'committee', 'bookkeeper', 'mississippi', 'necessary', 'parallel', 'raspberry', 'occurrence', 'assessment', 'balloon', 'programming', 'excellence', 'cappuccino', 'possession', 'referee']
def letters(R, zh):
    w = R.choice(WORDS); ch = R.choice(sorted(set(w))); n = w.count(ch)
    pos = [str(i + 1) for i, c in enumerate(w) if c == ch]
    q = f"单词“{w}”里有几个字母“{ch}”？" if zh else f"How many times does the letter '{ch}' appear in the word '{w}'?"
    sp = '-'.join(w)
    cot = (f"逐个字母拼写：{sp}。字母“{ch}”出现在第{'、'.join(pos)}个位置，共{n}次。" if zh else f"Spell it out: {sp}. '{ch}' is at position(s) {', '.join(pos)}, so {n} time(s).")
    return q, str(n), [str(n)], cot + END(zh, n)

def clock(R, zh):
    h, m = R.randint(0, 23), R.choice(range(0, 60, 5)); dh, dm = R.randint(0, 9), R.choice(range(5, 60, 5))
    tot = h * 60 + m + dh * 60 + dm; nh, nm, nd = (tot // 60) % 24, tot % 60, tot // 1440
    st, en = f"{h:02d}:{m:02d}", f"{nh:02d}:{nm:02d}"
    q = (f"一个会议从{st}开始，持续{dh}小时{dm}分钟。几点结束？（用24小时制）" if zh else f"A meeting starts at {st} and lasts {(str(dh) + (' hour ' if dh == 1 else ' hours ')) if dh else ''}{dm} minutes. When does it end (24-hour time)?")
    cot = (f"{st} 加 {dh} 小时是 {(h + dh) % 24:02d}:{m:02d}，再加 {dm} 分钟：{m} + {dm} = {m + dm} 分钟" + (f"，满60进1小时" if m + dm >= 60 else '') + f"，得到 {en}" + ("（已到第二天）" if nd else '') + "。" if zh else
           f"{st} plus {dh} h is {(h + dh) % 24:02d}:{m:02d}; adding {dm} min gives {m} + {dm} = {m + dm} min" + (" (carry one hour)" if m + dm >= 60 else '') + f", so {en}" + (" the next day" if nd else '') + ".")
    return q, en, [en, en.lstrip('0') if not en.startswith('00') else en], cot + END(zh, en)

OFF_EN = {-3: 'three days ago', -2: 'the day before yesterday', -1: 'yesterday', 0: 'today', 1: 'tomorrow', 2: 'the day after tomorrow', 3: 'three days from now'}
OFF_ZH = {-3: '大前天', -2: '前天', -1: '昨天', 0: '今天', 1: '明天', 2: '后天', 3: '大后天'}
def calendar(R, zh):
    g, t = R.sample(list(OFF_EN), 2); d = R.randrange(7); ans = (d + t - g) % 7
    O = OFF_ZH if zh else OFF_EN; W = WZ if zh else WD
    q = f"如果{O[g]}是{W[d]}，那么{O[t]}是星期几？" if zh else f"If {O[g]} was {W[d]}, what day of the week is {O[t]}?"
    if not zh: q = f"If {O[g]} {'was' if g < 0 else 'is'} {W[d]}, what day of the week {'was' if t < 0 else 'is'} {O[t]}?"
    cot = (f"{O[g]}相对今天是{g:+d}天，{O[t]}是{t:+d}天，两者相差 {t - g:+d} 天。从{W[d]}数 {t - g:+d} 天，得到{W[ans]}。" if zh else
           f"{O[g].capitalize()} is {g:+d} days from today and {O[t]} is {t:+d}, a difference of {t - g:+d} days. Counting {t - g:+d} from {W[d]} gives {W[ans]}.")
    return q, W[ans], [W[ans]], cot + END(zh, W[ans])

def rel_arith(R, zh):
    ppl = R.sample(ZN if zh else NM + NF, 3); base = R.randint(5, 20); d1, d2 = R.randint(1, 6), R.randint(1, 6); s1, s2 = R.choice([1, -1]), R.choice([1, -1])
    v2 = base + s2 * d2; v1 = v2 + s1 * d1
    if v2 <= 0 or v1 <= 0: return rel_arith(R, zh)
    if zh:
        q = f"{ppl[0]}的书比{ppl[1]}{'多' if s1 > 0 else '少'}{d1}本，{ppl[1]}的书比{ppl[2]}{'多' if s2 > 0 else '少'}{d2}本，{ppl[2]}有{base}本。{ppl[0]}有几本书？"
        cot = f"先算{ppl[1]}：{base} {'+' if s2 > 0 else '-'} {d2} = {v2} 本。再算{ppl[0]}：{v2} {'+' if s1 > 0 else '-'} {d1} = {v1} 本。"
    else:
        q = f"{ppl[0]} has {d1} {'more' if s1 > 0 else 'fewer'} books than {ppl[1]}. {ppl[1]} has {d2} {'more' if s2 > 0 else 'fewer'} books than {ppl[2]}. {ppl[2]} has {base} books. How many books does {ppl[0]} have?"
        cot = f"First {ppl[1]}: {base} {'+' if s2 > 0 else '-'} {d2} = {v2}. Then {ppl[0]}: {v2} {'+' if s1 > 0 else '-'} {d1} = {v1}."
    return q, str(v1), [str(v1)], cot + END(zh, v1)

EV_EN = ['made breakfast', 'went for a run', 'answered emails', 'called her sister', 'watered the plants', 'read the news']
EV_ZH = ['做早饭', '去跑步', '回复邮件', '给姐姐打电话', '给花浇水', '看新闻']
def temporal(R, zh):
    ev = R.sample(EV_ZH if zh else EV_EN, 4); n = R.choice(ZF if zh else NF)
    pairs = [(ev[i], ev[i + 1]) for i in range(3)]; R.shuffle(pairs); sents = []
    for a, b in pairs:
        if R.random() < 0.5: sents.append(f"她在{b}之前{a}" if zh else f"She {a} before she {b}.")
        else: sents.append(f"她{a}之后{b}" if zh else f"After she {a}, she {b}.")
    askfirst = R.random() < 0.5
    q = (f"{n}早上做了四件事。" + '；'.join(sents) + f"。她{'最先' if askfirst else '最后'}做的是哪件事？" if zh else
         f"This morning {n} did four things. " + ' '.join(sents) + f" What did she do {'first' if askfirst else 'last'}?")
    ans = ev[0] if askfirst else ev[-1]
    cot = ("把先后关系串成一条线：" + ' → '.join(ev) + "。" if zh else "Chain the before/after facts into one timeline: " + ' -> '.join(ev) + ".")
    return q, ans, [ans], cot + END(zh, ans)

def seating(R, zh):
    n = R.choice([4, 5]); ppl = R.sample(ZN if zh else NM + NF, n); sol = ppl[:]; R.shuffle(sol)
    def clues_pool():
        p = {x: i for i, x in enumerate(sol)}; C = []
        for x in ppl:
            C.append((('end', x), (f"{x}坐在最左边" if zh else f"{x} sits at the far left") if p[x] == 0 else (f"{x}坐在最右边" if zh else f"{x} sits at the far right") if p[x] == n - 1 else (f"{x}不坐在两端" if zh else f"{x} is not at either end")))
        for x, y in itertools.permutations(ppl, 2):
            if p[y] == p[x] + 1: C.append((('adj', x, y), f"{y}紧挨着坐在{x}的右边" if zh else f"{y} sits immediately to the right of {x}"))
            if p[x] < p[y] - 1: C.append((('lt', x, y), f"{x}坐在{y}左边的某个位置（不相邻）" if zh else f"{x} sits somewhere to the left of {y}, but not next to them"))
        return C
    def ok(perm, c):
        p = {x: i for i, x in enumerate(perm)}; k = c[0]
        if k == 'end': x = c[1]; return (p[x] == 0) if sol.index(x) == 0 else (p[x] == n - 1) if sol.index(x) == n - 1 else (0 < p[x] < n - 1)
        if k == 'adj': return p[c[2]] == p[c[1]] + 1
        return p[c[1]] < p[c[2]] - 1
    pool = clues_pool(); R.shuffle(pool); used = []
    for c in pool:
        used.append(c); sols = [pm for pm in itertools.permutations(ppl) if all(ok(pm, u[0]) for u in used)]
        if len(sols) == 1: break
    k = R.randrange(n); ans = sol[k]
    q = (f"{n}个人从左到右坐成一排（位置1到{n}）。" + '；'.join(t for _, t in used) + f"。谁坐在位置{k + 1}？" if zh else
         f"{n} people sit in a row, seats 1 to {n} from left to right. " + '. '.join(t for _, t in used) + f". Who sits in seat {k + 1}?")
    return q, ans, [ans], None

def knights(R, zh):
    P = R.sample(ZN if zh else NM + NF, 3)
    while True:
        truth = [R.random() < 0.5 for _ in P]; S = []
        for i in range(3):
            j = R.choice([x for x in range(3) if x != i]); f = R.choice(['liar', 'same', 'atleast', 'knight'])
            val = {'liar': not truth[j], 'knight': truth[j], 'same': truth[i] == truth[j], 'atleast': not all(truth)}[f]
            if val != truth[i]: f = {'liar': 'knight', 'knight': 'liar', 'same': 'diff', 'atleast': 'atleast'}[f]
            if f == 'atleast' and (not all(truth)) != truth[i]: f = 'knight' if truth[j] == truth[i] else 'liar'
            S.append((i, j, f))
        def cons(T):
            for i, j, f in S:
                v = {'liar': not T[j], 'knight': T[j], 'same': T[i] == T[j], 'diff': T[i] != T[j], 'atleast': not all(T)}[f]
                if v != T[i]: return False
            return True
        sols = [T for T in itertools.product([True, False], repeat=3) if cons(T)]
        if len(sols) == 1 and list(sols[0]) == truth: break
    if zh:
        txt = {'liar': '{j}是说谎者', 'knight': '{j}是诚实者', 'same': '我和{j}是同一类人', 'diff': '我和{j}不是同一类人', 'atleast': '我们三个里至少有一个说谎者'}
        q = "岛上的人要么是诚实者（只说真话），要么是说谎者（只说假话）。" + '；'.join(f"{P[i]}说：“{txt[f].format(j=P[j])}”" for i, j, f in S) + "。谁是诚实者？（列出所有诚实者，可能一个都没有）"
        ans = '、'.join(p for p, t in zip(P, truth) if t) or '没有'
    else:
        txt = {'liar': '{j} is a liar', 'knight': '{j} is a truth-teller', 'same': '{j} and I are the same type', 'diff': '{j} and I are different types', 'atleast': 'at least one of us three is a liar'}
        q = "On an island, truth-tellers always tell the truth and liars always lie. " + ' '.join(f'{P[i]} says: "{txt[f].format(j=P[j])}."' for i, j, f in S) + " Who are the truth-tellers? (List all of them; it could be none.)"
        ans = ', '.join(p for p, t in zip(P, truth) if t) or 'none'
    return q, ans, [ans], None

GEN2 = [race, turns, facing, kin, objtrack, syllogism, letters, clock, calendar, rel_arith, temporal, seating, knights]
def make2(n, seed=21):
    R = random.Random(seed); out = []
    for i in range(n):
        g = GEN2[i % len(GEN2)]; zh = R.random() < 0.5; q, a, acc, cot = g(R, zh)
        out.append(dict(q=q, gold=a, acc=acc, cot=cot, kind=g.__name__, lang='zh' if zh else 'en'))
    return out
if __name__ == '__main__':
    for x in make2(26, seed=5): print(x['kind'], x['lang'], '|', x['q'], '|', x['gold'], '|', (x['cot'] or '')[:160].replace('\n', ' / ')); print()
