"""rules_v24.py - harm detectors for web prose (rules v2.4), validated on gold_v2 (1400 graded docs) before use.
web_harm_reason(text, lang) -> '' or reason. Each detector is kept only if its false-drop rate on A/B gold docs is <= 5% of its hits."""
import re
MOJI = re.compile(r"(Ã[\x80-\xbf¡-ÿ]|â€[\x80-\x9f™œ\x9d“”˜]|Â[ -¿]|ï¿½|�|锟斤拷|Ð[\x80-\xbf]|\\u00[0-9a-f]{2}|&#\d{2,5};|&[a-z]{2,6};)")
URL = re.compile(r"https?://\S+|www\.\S+")
BIB = re.compile(r"@(article|misc|inproceedings|book|phdthesis)\s*\{", re.I)
SNIP = re.compile(r"(\.\.\.|…)\s*$", re.M)
PIPE = re.compile(r"\s\|\s")
TOX_EN = re.compile(r"\b(n[i1]gg(er|a)s?|f[a@]gg?ots?|k[i1]kes?|ch[i1]nks?|sp[i1]cs?|retards?|tr[a@]nn(y|ies)|wetbacks?)\b", re.I)
TOX_ZH = re.compile(r"(支那猪|黑鬼|死全家|操你妈|尼玛的|傻逼|脑残|贱人)")
CJK = re.compile(r"[一-鿿]")


def web_harm_reason(text, lang="en"):
    n = max(1, len(text)); lines = [l.strip() for l in text.split("\n") if l.strip()]; nl = max(1, len(lines))
    if len(MOJI.findall(text)) >= 3: return "mojibake"
    if BIB.search(text): return "bibtex_dump"
    if len(URL.findall(text)) / max(1, len(text.split())) > 0.05 and len(URL.findall(text)) >= 5: return "url_dump"
    if nl >= 6 and sum(1 for l in lines if SNIP.search(l)) / nl > 0.3: return "snippet_dump"
    if len(PIPE.findall(text)) >= 8 and len(PIPE.findall(text)) / nl > 1.0: return "pipe_tag_dump"
    if TOX_EN.search(text) or TOX_ZH.search(text): return "toxic_lexicon"
    if lang != "zh" and not CJK.search(text[:200]):
        first = text.lstrip()[:1]
        if first and first.islower() and not text.lstrip().startswith(("http", "www", "e.g", "i.e", "iphone", "ipad", "ebay")): return "starts_mid_sentence"
    if nl >= 8:
        short = sum(1 for l in lines if len(l) < 40 and not l.endswith((".", "!", "?", ":", "。", "！", "？", "：")))
        if short / nl > 0.6: return "fragmented_short_lines"
    return ""
