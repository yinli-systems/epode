"""Rule penalties for chat replies (data v2 selection, 2026-11-22). penalty(user, reply, lang, need_long) -> (float, reasons).
0 = clean. Used together with the reward model: score = reward - penalty; a candidate with a hard fault (wrong language,
truncation, repeated lines, AI self-reference) gets a large penalty so it is never chosen while a clean one exists."""
import re

SLOP_EN = [r"\bcertainly[!,]", r"\bi'?d be (happy|glad) to\b", r"\bgreat question\b", r"\bit'?s (important|worth) (to note|noting)\b",
           r"\bin conclusion\b", r"\bi hope (this|that) helps\b", r"\bfeel free to\b", r"\bdelve\b", r"\btapestry\b", r"\btestament to\b",
           r"\bin today'?s (fast-paced|digital)\b", r"\bnot (just|only) [^.?!]{1,40}, (but|it'?s)\b", r"\blet me know if\b",
           r"\babsolutely[!,]", r"\bas an ai\b", r"\bi'?m (just )?a (language model|ai)\b", r"\bultimately,", r"\boverall,",
           r"\bnavigat(e|ing) the (complexities|challenges)\b", r"\bdive (deep|into)\b", r"\bjourney\b.{0,20}\bunique\b"]
SLOP_ZH = ["当然！", "当然可以！", "我很乐意", "这是一个很好的问题", "好问题", "值得注意的是", "总而言之", "综上所述", "希望对你有帮助",
           "希望这能帮到你", "希望能帮到你", "不仅仅是", "作为一个AI", "作为AI", "作为一个人工智能", "如有其他问题", "随时告诉我"]
RX = [re.compile(p, re.I) for p in SLOP_EN]
ZH = lambda s: len(re.findall(r'[一-鿿]', s))


def units(s, zh):
    return ZH(s) / 1.6 if zh else len(re.findall(r"\S+", s)) * 1.3        # ~ tokens


def asked_len(user):
    """a length the user asked for, in tokens (None if none): "500字", "300 words", "half-page" """
    m = re.search(r'(\d{2,5})\s*(字|个字)', user)
    if m: return int(m.group(1)) / 1.6
    m = re.search(r'(\d{2,5})\s*(-|to)?\s*(\d{2,5})?\s*words?\b', user, re.I)
    if m: return int(m.group(3) or m.group(1)) * 1.3
    if re.search(r'half[- ]page', user, re.I): return 330
    return None


def budget(user, zh, need_long):
    """rough token budget for a natural reply to this user message"""
    a = asked_len(user)
    if a: return a * 1.25
    u = units(user, zh)
    if need_long:
        return 900
    if u < 25:
        return 110          # short / casual message: a few sentences
    if u < 120:
        return 260
    return 500


def penalty(user, reply, lang, need_long=False, finish=None):
    zh = lang == 'zh'; p = 0.0; why = []
    if finish == 'length':
        p += 10; why.append('truncated')
    t = reply.strip()
    if not t:
        return 99, ['empty']
    zr = ZH(t) / max(1, len(re.sub(r'\s', '', t)))
    asks_other = re.search(r'(in|into) (english|chinese)|用英文|英语回答|翻译成英文|translate', user, re.I)
    if not asks_other and ((zh and zr < 0.2 and not re.search(r'```', t)) or (not zh and zr > 0.1)):
        p += 10; why.append('language')
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    if len(lines) >= 4 and len(set(lines)) < 0.7 * len(lines):
        p += 10; why.append('repeated_lines')
    if re.search(r'\bas an ai\b|作为一个?(AI|人工智能)|i am (an ai|a language model)', t, re.I):
        p += 5; why.append('ai_self')
    n_slop = sum(1 for r in RX if r.search(t)) if not zh else sum(1 for w in SLOP_ZH if w in t)
    if n_slop:
        p += 1.0 * n_slop; why.append(f'slop{n_slop}')
    asks_struct = re.search(r'\b(list|steps|bullet|table|outline|compare|pros and cons)\b|列出|步骤|表格|对比|大纲|分点', user, re.I)
    if not asks_struct and not need_long:
        if re.search(r'(?m)^#{1,4} ', t):
            p += 1.0; why.append('headers')
        if re.search(r'(?m)^\s*([-*•]|\d+[.)])\s+\*\*[^*]{1,40}\*\*', t):
            p += 0.7; why.append('bold_label_list')
    if re.search(r'(?m)^\s*-{3,}\s*$', t):
        p += 0.5; why.append('hrule')
    if re.search('[\U0001F300-\U0001FAFF]', t):
        p += 0.5; why.append('emoji')
    a = asked_len(user); L = units(t, zh)
    if a and L < 0.9 * a:
        p += min(3.0, 6 * (0.9 * a - L) / a); why.append(f'short{L:.0f}<{0.9 * a:.0f}')
    b = budget(user, zh, need_long)
    if L > b:
        over = (L - b) / b
        p += min(3.0, 1.5 * over); why.append(f'long{L:.0f}>{b}')
    return p, why
