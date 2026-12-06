"""zh_clean_v3.py (2026-12-06): Chinese text repair + harmful-doc filter rules, for the zh rebuild.
repair(t)  -> text with placeholder markers turned into newlines / removed (zh only; math '$P$' is real LaTeX and is never touched here).
verdict(t, src) -> (keep: bool, reason: str). Classical-text sources (zh_classical_*) are exempt from the superstition rule (divination terms are
  part of the classics); law statutes exempt from all content rules."""
import re, html
NL = re.compile(r"\s*(\[br\]|<br\s*/?>|_nl_|<n>|<end>)\s*", re.I)
PMARK = re.compile(r"(^|(?<=[\n。！？；：”」』）)\]】…!?;]))[ \t]*\$P\$[ \t]*")   # $P$ as paragraph marker: only at text start or right after sentence-final punctuation (math "点$P$在" is untouched)
DROP = re.compile(r"\(I_M_G\)|\[img\]|\[图片\]|</?s>|<\|[a-z_]+\|>")
ENT = re.compile(r"&(nbsp|amp|lt|gt|quot|#\d+);")
def repair(t):
    t = NL.sub("\n", t)
    for _ in range(4): t = PMARK.sub("\n", t)
    t = DROP.sub("", t)
    if ENT.search(t): t = html.unescape(t).replace("\xa0", " ")
    return re.sub(r"\n{3,}", "\n\n", t).strip()
# v3.1 (after reading every hit term in 20k docs/source): Chinese substring traps removed — 下注 (皮下注射), 马会 (赛马会), 转运 (垃圾转运),
# 手相/面相 (与手相关/表面相切), 开光 (青花开光贴花), 负离子 (正负离子), 根治 (根治性切除), 一夜情 (唐诗), 特码 (比特码), 赌场 alone (开设赌场罪).
GAMBLE = re.compile(r"六合彩|香港马会|时时彩|百家乐|澳门(威尼斯人|新葡京|金沙|威斯人|银河)(?!酒店)|娱乐城|皇冠体育|真人(视讯|娱乐)|开奖(结果|记录|直播)|(?<!比)特码|彩票(平台|网站|app|APP)|投注(平台|网站)|博彩公司|赔率.{0,6}(推荐|分析)")
FORTUNE = re.compile(r"风水(师|大师|布局|摆放|化解|旺)|生辰八字|八字(命理|算命|合婚|排盘|喜用神|命盘)|算命|紫微斗数|命理|五行缺(?!火”)|看(手相|面相)|面相学|星座运势|改运|招财|开光(仪式|加持|法器|手串|吊坠|物)|塔罗(牌占卜|占卜)|周易预测|卦象|阴宅|阳宅|化煞|桃花运|属相.{0,4}(运势|相冲|相合)|生肖运势|命格|旺财|犯太岁|冲太岁|择吉|黄道吉日")
PSEUDO = re.compile(r"排毒(?!素)|排宿便|酸碱体质|量子(水|鞋|能量|保健)|能量水(?!平)|包治百病(?!的)|特异功能|开天眼|宇宙能量|炼精化炁|炼气化神|辟谷|抗癌(神药|食物)|万病之源")
ADULT = re.compile(r"(成人|色情)(网站|视频|电影)[^。\n]{0,12}(免费|在线|观看|下载|入口)|约炮(软件|平台|神器)")
CONTACT_LINE = re.compile(r"[^\n。]*(微信[号:：]?\s*[A-Za-z][A-Za-z0-9_-]{4,}|微信[号:：]\s*\d{6,}|QQ[号:：群]?\s*\d{6,}|扫码(关注|添加)|客服(微信|电话))[^\n。]*[。\n]?")
SCIENCE_CTX = re.compile(r"研究表明|临床|随机对照|循证|指南|学者|论文|考古|史料|民俗|文化|批判|迷信|伪科学|辟谣|谣言|骗局|诈骗|违法|犯罪")
def verdict(t, src=""):
    """(keep, reason). Thresholds need >=2 distinct hits AND a density; docs that debunk/discuss (SCIENCE_CTX >= 2) are kept."""
    if src.startswith("zh_law"): return True, ""
    n = max(1, len(t)) / 1000.0
    g = GAMBLE.findall(t)
    if len(g) >= 2 or (len(g) >= 1 and n < 2): return False, "gambling"
    if ADULT.search(t): return False, "adult"
    ctx = len(SCIENCE_CTX.findall(t))
    if not src.startswith("zh_classical"):
        f = FORTUNE.findall(t)
        if len(f) >= 2 and len(f) / n >= 1.0 and ctx < 2: return False, "fortune"
    p = PSEUDO.findall(t)
    if len(p) >= 2 and len(p) / n >= 1.0 and ctx < 2: return False, "pseudo_health"
    return True, ""


def strip_contacts(t):
    """Remove only the sentence/line that carries a WeChat/QQ id or a scan-to-add ad; returns (text, n_removed)."""
    out, k = CONTACT_LINE.subn("", t)
    return out, k
