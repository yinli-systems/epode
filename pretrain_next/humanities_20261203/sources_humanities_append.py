
# ---------------- humanities / social-science supplement ----------------
# Why: the 12-02 data audit (knowledge_20261202/audit_results) found MMLU humanities / social-science subjects thinnest in the 1T mix
# (human sexuality, moral disputes, philosophy, jurisprudence, logical fallacies, world religions, prehistory, macro/micro economics,
# international law, accounting) and CMMLU ancient Chinese / traditional Chinese medicine / law thin. These sources are s2 material: they get
# their own domains (hum_en, hum_ref, zh_hum) so the s2 mix can weight them; nothing enters the s1 mix without a new --mix + RESUME.
# IndustryCorpus2 chinese/high (law, finance, current affairs, literature, education, TCM) is NOT added: industry2_zh_hq already holds it.
# v2 (after the 12-03 probe): FineFineWeb domain labels are noisy (philosophy sample = retreat ad, clinic page, coaching blog), so each
# FineFineWeb doc must pass the Ultra-FineWeb EN classifier (ufw_score, CPU fastText) at >= FFW_UFW_MIN (calibrated to keep ~30% of the
# philosophy probe file); Chinese statutes: in force only; gujilab: books re-joined per source, translation pairs one direction only
# (classical -> modern) as "原文 / 译文"; Daizhige ships ONE LINE PER ROW, so lines are re-joined into documents (ingest_hf "join").
FFW_DOMAINS = ["philosophy", "law", "christianity", "economics", "finance", "history", "politics", "sociology", "psychology",
               "public_administration", "literature"]
FFW_UFW_MIN = 0.5          # replaced by the calibrated value in hum_setup2.sh


def _render_generic(r):
    """first non-empty text field; a title is prefixed when the body does not already start with it"""
    for k in ("text", "content", "body", "article", "passage", "正文", "内容"):
        v = r.get(k)
        if isinstance(v, str) and v.strip():
            t = r.get("title") or r.get("name") or r.get("标题")
            return f"{t}\n\n{v}" if isinstance(t, str) and t.strip() and not v.lstrip().startswith(t.strip()) else v
    return ""


def _keep_ffw(r):
    if (r.get("language_score") or 0) < 0.8: return False
    import ufw_score
    return ufw_score.score(r.get("text") or "", "en") >= FFW_UFW_MIN


def _piece_guji(r):
    if "task" in r:                                           # translate.jsonl: instruction pairs; keep classical -> modern only
        if r.get("task") != "c2m": return ""
        return f"原文：{(r.get('input') or '').strip()}\n译文：{(r.get('output') or '').strip()}"
    c = (r.get("content") or "").strip()
    if not c: return ""
    h = (r.get("chapter") or "").strip()
    return f"{h}\n{c}" if h and not c.startswith(h) else c


for _d in FFW_DOMAINS:
    S[f"ffw_{_d}"] = dict(repo="m-a-p/FineFineWeb", pat=[f"{_d}/*"], group="en_web", lang="en",
        license="apache-2.0 (m-a-p/FineFineWeb card; underlying FineWeb ODC-By 1.0)",
        sel_desc=f"FineFineWeb domain '{_d}'; ~15 GB evenly sampled files; Ultra-FineWeb EN score >= FFW_UFW_MIN and language score >= 0.8; filter v1.2 + rules + dedup + decon",
        meta=_meta(["url", "dump", "global_id", "token_count"]), keep=_keep_ffw)

POL_SUBSETS = ["cc_casebooks", "constitutions", "founding_docs", "uscode", "cfr", "state_code", "frcp", "fre", "olc_memos", "r_legaldvice",
               "echr", "eurlex", "undebates", "euro_parl", "irs_legal_advice_memos", "taxrulings", "examoutlines", "edgar"]
S.update({
    "pol_law": dict(repo="pile-of-law/pile-of-law", pat=[f"data/train.{s}.*" for s in POL_SUBSETS], group="en_ref", lang="en",
        license="cc-by-nc-sa-4.0 (non-commercial; no commercial use planned)",
        sel_desc="Pile of Law, legal-knowledge subsets only (casebooks, constitutions, US code, CFR, state codes, FRCP/FRE, OLC memos, legal advice, "
                 "ECHR, EUR-Lex, UN debates, Europarl, IRS memos, tax rulings, exam outlines, EDGAR); no court opinions (txt360_freelaw has them)",
        meta=_meta(["url", "created_timestamp"])),
    "zh_law_statutes": dict(repo="twang2218/chinese-law-and-regulations", pat=["data/*"], group="zh", lang="zh", license="apache-2.0",
        sel_desc="Chinese laws and regulations in force (status 有效; statute texts are not copyrightable in China)",
        meta=_meta(["type", "office"]), render=_render_generic, keep=lambda r: r.get("status") == "有效"),
    "zh_classical_gujilab": dict(repo="gujilab/chinese-classical-corpus", pat=["corpus.jsonl", "translate.jsonl"], group="zh", lang="zh",
        license="cc0-1.0", sel_desc="Classical Chinese (gujilab): books re-joined per source + classical->modern parallel passages",
        meta=_meta([]), join=dict(key="source", piece=_piece_guji, maxchars=20000)),
    "zh_classical_daizhige": dict(repo="buddhist-nlp/daizhige", pat=["data/train-*"], group="zh", lang="zh",
        license="unspecified on HF (Daizhige classical-text collection; pre-modern texts are public domain; non-commercial use)",
        sel_desc="Daizhige (殆知阁) classical Chinese texts, lines re-joined into documents (new doc at '钦定四库全书' or 20k chars)",
        meta=_meta([]), join=dict(key=None, marker="钦定四库全书", piece=lambda r: (r.get("text") or "").strip(), maxchars=20000)),
    "zh_tcm_pretrain": dict(repo="SylvanL/Traditional-Chinese-Medicine-Dataset-Pretrain", pat=["CPT_tcmBooks_*", "CPT_tcmKnowledge_*", "CPT_medicalRecord_*"],
        group="zh", lang="zh", license="apache-2.0", sel_desc="Traditional Chinese medicine pretraining corpus (TCM books, knowledge, case records); no exam / QA sets",
        meta=_meta([]), render=_render_generic),
})
