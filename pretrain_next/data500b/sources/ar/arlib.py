"""arlib — cheap, transparent source-level checks shared by the Arabic adapters (group ar).

Nothing here modifies text. `features()` measures; `reject_reason()` returns a short reason or None.
Heavy / uniform filtering is the pipeline's job; these are only the "trivial rejects" of DATA_SPEC 3.2 plus a few Arabic-specific
ones the audits showed were needed (listing pages, keyword-tag lines, Persian/Urdu leakage, Latin chat, kashida spam, loops).
"""
import re

AR = r"؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿"
RE_AR = re.compile(f"[{AR}]")
RE_LAT = re.compile(r"[A-Za-z]")
RE_TASHKEEL = re.compile(r"[ً-ْٰ]")
RE_TATWEEL = re.compile("ـ")
# letters that do not belong to Arabic orthography: Persian pe/che/zhe/gaf/keheh/farsi-yeh, Urdu, Pashto, Kurdish Sorani, Uyghur
RE_NONAR = re.compile("[پچژگکیےںھٹڈڑۆێڵہەۇڭۉۋېټځڅړږښڼۍ]")
RE_DIG_AR = re.compile("[٠-٩]")   # Arabic-Indic
RE_DIG_EA = re.compile("[۰-۹]")   # Extended (Persian) digits
RE_MOJI = re.compile("(?:Ø[§-¿]|Ù[\u0080-¿]|Ã[\u0080-¿]|â€)")  # "Ø§", "Ù„", "Ã©", "â€"
RE_MORE = re.compile(r"(?:…\s*المزيد|\.\.\.\s*المزيد|^\s*المزيد\s*$|اقرأ المزيد|إقرأ المزيد|قراءة المزيد|Read more|اقرأ أيضا|اقرأ ايضا|شاهد أيضا)", re.M)
RE_TAGLINE = re.compile(r"^\s*(?:كلمات دلالية|الكلمات الدلالية|الكلمات المفتاحية|وسوم|tags?|Tags?|التصنيفات|تصنيفات|الوسوم)\s*[:：]", re.M)
RE_UGLYURL = re.compile(r"(?:[?&](?:author|paged|page|s|search|tag|cat)=|/(?:tag|tags|category|categories|author|search|page|archive|archives)/|/page/\d+|/feed/?$)", re.I)
RE_FORUM = re.compile(r"(?:/t\d+-|showthread|viewtopic|/forum|/topic|/vb/|/threads?/|/dreams?[./-]|/ahlam|/tafsir-?ahlam|/profile|/user/|/members?/|/comments?/)", re.I)
RE_QURAN_URL = re.compile(r"(?:tafsir|tafseer|quran|meaning-of-verse|/ayah?[/-]|/surah?[/-]|/sura|hadith|/dorar|/ahlam|dream-?interpret|tafseer-ahlam)", re.I)
RE_SENT_END = re.compile(r"[.!?؟۔…:»\"”)\]]\s*$")


def features(text):
    n = len(text)
    ar = len(RE_AR.findall(text)); lat = len(RE_LAT.findall(text))
    nonar = len(RE_NONAR.findall(text))
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    nl = max(1, len(lines))
    uniq = len(set(lines)) / nl
    seen, dup = set(), 0
    for l in lines:
        if len(l) >= 30:
            if l in seen: dup += len(l)
            else: seen.add(l)
    short = sum(1 for l in lines if len(l) < 25) / nl
    words = text.split(); nw = max(1, len(words))
    tash_words = sum(1 for w in words if RE_TASHKEEL.search(w)) / nw if RE_TASHKEEL.search(text) else 0.0
    return dict(n_chars=n, ar_frac=round(ar / max(1, ar + lat + nonar), 4), lat_frac=round(lat / max(1, ar + lat), 4),
                nonar_frac=round(nonar / max(1, ar), 5), n_lines=len(lines), uniq_line_frac=round(uniq, 3), dup_char_frac=round(dup / max(1, n), 3),
                short_line_frac=round(short, 3), mean_line=round(n / nl, 1),
                tashkeel_word_frac=round(tash_words, 4), tatweel_frac=round(len(RE_TATWEEL.findall(text)) / max(1, n), 5),
                digits_ar=len(RE_DIG_AR.findall(text)), digits_ext=len(RE_DIG_EA.findall(text)),
                moji=len(RE_MOJI.findall(text)), more_lines=len(RE_MORE.findall(text)), tag_lines=len(RE_TAGLINE.findall(text)))


def reject_reason(f, url=None, min_chars=300, check_url=True):
    if f["n_chars"] < min_chars:
        return "short"
    if f["ar_frac"] < 0.70:
        return "script"
    if f["lat_frac"] > 0.30:
        return "latin"
    if f["nonar_frac"] > 0.004:       # Persian/Urdu/Pashto/Kurdish letters; Arabic text has essentially none
        return "nonarabic_letters"
    if f["moji"] >= 3:
        return "mojibake"
    if f["tatweel_frac"] > 0.02:
        return "kashida_spam"
    if f["n_lines"] >= 6 and f["uniq_line_frac"] < 0.75:
        return "repeated_lines"
    if f["n_lines"] >= 8 and f["short_line_frac"] > 0.6:
        return "listing_short_lines"
    if f["more_lines"] >= 3 or (f["n_lines"] and f["more_lines"] / f["n_lines"] > 0.1):
        return "read_more_listing"
    if f["tag_lines"] >= 1:
        return "tag_lines"
    if f["dup_char_frac"] > 0.08:
        return "dup_paragraphs"
    if check_url and url and RE_UGLYURL.search(url):
        return "index_url"
    if check_url and url and RE_FORUM.search(url):
        return "forum_url"
    if check_url and url and RE_QURAN_URL.search(url):
        return "quran_hadith_dream_url"   # verbatim-duplicated scripture/hadith pages and templated dream-interpretation pages (runbook: keep only a well-edited classical source)
    return None


def ends_ok(text):
    """True when the document ends on sentence-final punctuation (soft signal, stored in meta; not a reject)."""
    return bool(RE_SENT_END.search(text.rstrip()))
