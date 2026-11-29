"""zhq — cheap, transparent text-quality features for Chinese documents (worker `zh`).
Only trivial source-level rejects (`reject_reason`) + signals recorded in meta; heavy filtering is the pipeline's job.
"""
import re, zlib

_CJK = re.compile(r"[一-鿿㐀-䶿]")
_KANA = re.compile(r"[぀-ヿ]")
_HANGUL = re.compile(r"[가-힯]")
_HALF = re.compile(r"(?<=[一-鿿])[,.;:?!](?=\s|$|[一-鿿A-Za-z0-9\"'])")
_FULL = re.compile(r"[，。；：？！、]")
_WS = re.compile(r"\s+")
_BOILER = ("上一篇", "下一篇", "版权所有", "备案号", "联系我们", "阅读全文", "展开全部", "点击查看", "免责声明", "Copyright", "copyright", "客服热线",
           "咨询电话", "扫一扫", "关注我们", "微信公众号", "责任编辑", "网站地图", "返回顶部", "相关阅读", "热门推荐", "猜你喜欢", "点击进入", "下载APP", "ICP备")
_MOJI = ("锟斤拷", "â€", "Ã©", "ï¿½", "�", "ÃƒÂ")
_TRAD = re.compile("[們這個來說為與會對從發現體學國過還後時開關點裡麼實經電機員問應當覺見將進長門間東車馬鳥魚書產業務動區環軍際數據線頭氣親]")
_SIMP = re.compile("[们这个来说为与会对从发现体学国过还后时开关点里么实经电机员问应当觉见将进长门间东车马鸟鱼书产业务动区环军际数据线头气亲]")
_MKT = re.compile(r"(咨询|报名|微信|加QQ|QQ群|免费领取|免费获取|资料包|点击(查看|阅读|进入|了解|咨询|关注|领取)|小编|扫描.{0,6}二维码|关注.{0,10}(公众号|微信)|阅读下一页|点个赞|戳：|客服|电话[:：]|热线|立即购买|优惠|折扣|招商|加盟|代理)")
_CJKSP = re.compile(r"(?<=[\u4e00-\u9fff])[ \u3000](?=[\u4e00-\u9fff])")
_SPAM = re.compile(r"(请勿采集|内容来自|www\.[A-Za-z0-9]+\.(com|cn|net)|版权归原作者|如有侵权|转载请注明|本文来源|综合整理自网络|点击.{0,4}关注)")
_TAIL = re.compile(r"(本站|本文来源|版权|侵权|关注|订阅|公众号|扫码|转载|免责|联系我们|戳原文|阅读原文|点击|欢迎|更多精彩|声明|来源：|编辑：|责编|投稿)")
_SEO = re.compile(r"(厂家|\[email protected\]|\?\?|？？|Tag[:：]|关键词[:：]|相关推荐|上一条|下一条|评论\(\d+\)|沙发|客户服务|招商热线|批发价|供应商)")
_DBL = re.compile(r"[，。；：]{2,}")
_DIGIT = re.compile(r"[0-9]")
_END = "。！？!?”」』）)】》…\"'.；;"


def feats(t):
    n = len(t)
    s = t.rstrip()
    nsp = len(_WS.sub("", t)) or 1
    cjk = len(_CJK.findall(t)); half = len(_HALF.findall(t)); full = len(_FULL.findall(t))
    lines = [l.strip() for l in t.split("\n") if l.strip()]
    wins = {s[i:i + 30] for i in range(0, max(0, len(s) - 30), 15)}
    nw = max(0, len(s) - 30 + 14) // 15
    dup = max(0.0, 1 - len(wins) / nw) if nw > 3 else 0.0
    ll = sorted(len(l) for l in lines)
    med_line = ll[len(ll) // 2] if ll else 0
    tr, sm = len(_TRAD.findall(t)), len(_SIMP.findall(t))
    return dict(n=n, cjk=cjk / nsp, kana=len(_KANA.findall(t)), hangul=len(_HANGUL.findall(t)), halfw=half / (half + full) if half + full else 0.0,
                npunct=half + full, nlines=len(lines), uniq_line=len(set(lines)) / max(1, len(lines)), ends_ok=bool(s) and s[-1] in _END,
                dup=dup, mkt=len(_MKT.findall(t)), dbl=len(_DBL.findall(t)), cjksp=len(_CJKSP.findall(t)), seo=len(_SEO.findall(t)), tail_spam=len(_TAIL.findall(s[-160:])), spam=len(_SPAM.findall(t)), med_line=med_line, digit=len(_DIGIT.findall(t)) / nsp, boiler=sum(t.count(b) for b in _BOILER), moji=any(m in t for m in _MOJI),
                script="hant" if tr > 2 * sm + 3 else ("mixed" if tr > 3 and sm > 3 and tr * 4 > sm else "hans"))


def reject_reason(f, min_chars=300, max_halfw=0.1, max_dup=0.02, min_uniq_line=0.9, max_boiler=2):
    """Return the first reason a document fails the trivial source-level rules, else None."""
    if f["n"] < min_chars: return "short"
    if f["cjk"] < 0.7: return "low_cjk"
    if f["kana"] > 5 or f["hangul"] > 5: return "kana_hangul"
    if f["moji"]: return "mojibake"
    if f["npunct"] >= 5 and f["halfw"] > max_halfw: return "halfwidth_punct"
    if f["npunct"] < 3 and f["n"] > 400: return "no_punct"
    if not f["ends_ok"]: return "no_terminal_punct"
    if f["dup"] > max_dup: return "repeated_blocks"
    if f["nlines"] > 3 and f["uniq_line"] < min_uniq_line: return "repeated_lines"
    if f["boiler"] > max_boiler: return "boilerplate"
    if f["mkt"] >= 3: return "marketing"
    if f["dbl"] >= 3 and f["dbl"] * 1000 / f["n"] >= 1.5: return "double_punct"
    if f["nlines"] >= 8 and f["med_line"] < 20: return "short_lines_list"
    if f["cjksp"] >= 5 and f["cjksp"] * 1000 / f["n"] >= 3: return "cjk_spaced"
    if f["spam"] >= 2: return "spam_phrases"
    if f["seo"] >= 2 or (f["seo"] >= 1 and f["mkt"] >= 1): return "seo_site_junk"
    if f["tail_spam"] >= 1: return "tail_boilerplate"
    if f["digit"] > 0.15: return "digit_heavy"
    return None


# ---- weak-label fastText quality classifier (models/zh_quality.bin, trained by train_quality_zh.py) ----
_M = None
_WS2 = re.compile(r"\s+")


def zq(text, path="/opt/pretrain_next/data500b/models/zh_quality.bin"):
    """P(good) in [0,1] from the char-n-gram classifier (first 1000 non-space chars)."""
    global _M
    if _M is None:
        import fasttext
        _M = fasttext.load_model(path)
    r = _M.f.predict(" ".join(_WS2.sub("", text)[:1000]) + "\n", 2, 0.0, "strict")
    return dict((b, a) for a, b in r).get("__label__1", 0.0)
