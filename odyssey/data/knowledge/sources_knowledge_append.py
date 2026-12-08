
# ---------------- knowledge supplement ----------------
# FineWiki = Aug 2025 Wikimedia Enterprise HTML snapshot: templates rendered, tables + math kept (wikimedia/wikipedia 20231101 drops them),
# zhwiki 1.30M articles vs 0.80M ingested from the 2023 dump. Chinese Wikipedia is stored in mixed scripts (most pages traditional),
# so the zh text goes through OpenCC t2s (character + phrase level, no regional vocabulary rewrite) to match the simplified zh corpus.
_OCC = None


def _t2s(s):
    global _OCC
    if _OCC is None:
        import opencc
        try: _OCC = opencc.OpenCC("t2s.json")
        except Exception: _OCC = opencc.OpenCC("t2s")
    return _OCC.convert(s)


def _render_finewiki_zh(r):          # FineWiki text already opens with "# <title>" (markdown headings kept), so no title prefix
    return _t2s(r.get("text") or "")


S.update({
    "finewiki_en": dict(repo="HuggingFaceFW/finewiki", pat=["data/enwiki/*"], group="en_ref", lang="en", license="cc-by-sa-4.0 / gfdl",
        sel_desc="FineWiki enwiki (Aug 2025 Enterprise HTML snapshot; templates rendered, tables + math kept)",
        meta=_meta(["id", "page_id", "url", "title", "date_modified", "has_math"])),
    "finewiki_zh": dict(repo="HuggingFaceFW/finewiki", pat=["data/zhwiki/*"], group="zh", lang="zh", license="cc-by-sa-4.0 / gfdl",
        sel_desc="FineWiki zhwiki (Aug 2025), title + text converted to Simplified Chinese with OpenCC t2s",
        meta=_meta(["id", "page_id", "url", "title", "date_modified", "has_math"]), render=_render_finewiki_zh),
})
