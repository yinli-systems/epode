
# ---------------- Chinese Cosmopedia textbooks ----------------
# opencsg/chinese-cosmopedia: 15.5M synthetic docs (OpenCSG-Wukong-Enterprise-Long, seeds: baike 70%, knowledge QA, blogs, wiki).
# Kept: middle-school + college textbooks only (~7.8M). Dropped: preschool / normal stories (little knowledge) and wikihow
# (12-13% of docs with char-8-gram repetition > 0.2 in the 2026-12-02 probe). Per doc: leading prompt-echo labels removed
# ("### 课程单元标题", "**教育内容：**", "教科书课程单元：<title>" -> "### <title>"), and docs with char-8-gram repetition > 0.2 rejected.
# The 'score' column does not track repetition (probe), so it is not used.
import re as _re_cc
_CC_FMT = {"middle school textbook", "college textbook"}
_CC_LABEL = _re_cc.compile(r"^\s*(?:#{1,4}\s*)?(?:\*\*)?\s*(?:课程单元标题|单元标题|课程单元|教育内容|教科书课程单元|教科书内容|教科书|课程标题)\s*(?:\*\*)?\s*[:：]?\s*(?:\*\*)?\s*")


def _render_ccosmo(r):
    if r.get("data_format") not in _CC_FMT: return ""
    lines = (r.get("text") or "").strip().split("\n"); i = 0
    while i < len(lines) and i < 6:
        l = lines[i]; s = l.strip()
        if not s or s.strip("#*-— ") == "": i += 1; continue
        m = _CC_LABEL.match(l)
        if m:
            rest = l[m.end():].strip(" *#")
            if rest: lines[i] = "### " + rest; break
            i += 1; continue
        break
    t = "\n".join(lines[i:]).strip()
    s = _re_cc.sub(r"\s", "", t); g = [s[j:j + 8] for j in range(max(0, len(s) - 7))]
    if len(g) >= 20 and 1 - len(set(g)) / len(g) > 0.2: return ""
    return t


S.update({
    "ccosmo_zh_textbook": dict(repo="opencsg/chinese-cosmopedia", pat=["data/*"], group="zh", lang="zh",
        license="apache-2.0 (HF card) + OpenCSG community licence (non-commercial use; no commercial use planned)",
        sel_desc="Chinese Cosmopedia, middle-school + college textbook formats only, prompt-echo labels stripped, char-8-gram repetition <= 0.2 (SYNTHETIC)",
        meta=_meta(["data_format", "source", "score"]), render=_render_ccosmo, synthetic=True),
})
