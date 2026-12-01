"""Source table for data1t_v2 (flagship 1T). One entry per source: HF repo, file patterns, licence, group/lang, how to read a row.
Pre-selection here is only the dataset-level slice + trivial rejects; real quality = filter_docs v1.2 + our teacher-trained classifier.
"""

def _txt(r):
    return r.get("text") or r.get("content") or ""


def _meta(keys):
    def f(r):
        m = {k: r[k] for k in keys if k in r and r[k] is not None}
        md = r.get("metadata")
        if isinstance(md, dict):
            for k in keys:
                if k in md and md[k] is not None:
                    m[k] = md[k]
        return m
    return f


def _fwedu_sel(r):
    return (r.get("int_score") or 0) >= 4 or (r.get("score") or 0) >= 3.6


def _render_numina(r):
    if not r.get("problem") or not r.get("solution"): return ""
    if r.get("problem_is_valid") in ("no", False) or r.get("solution_is_valid") in ("no", False): return ""
    return f"Problem: {r['problem'].strip()}\n\nSolution: {r['solution'].strip()}"


def _render_omr(r):
    # OpenMathReasoning cot rows are DeepSeek-R1 traces: drop the <think> part, keep only the final written solution after </think>
    # (concise by construction); keep it only if <= 2500 chars, it states a boxed answer and that answer equals expected_answer
    # (whitespace-insensitive string match = verification), and the problem had an extracted answer. No long reasoning traces.
    g = r.get("generated_solution") or ""
    if "</think>" not in g or r.get("problem_type") != "has_answer_extracted": return ""
    sol = g.split("</think>", 1)[1].strip()
    if not sol or len(sol) > 2500 or "\\boxed" not in sol: return ""
    norm = lambda x: "".join(str(x).replace("\\(", "").replace("\\)", "").replace("$", "").split())
    ea = norm(r.get("expected_answer") or "")
    if not ea or ea not in norm(sol): return ""
    return f"Problem: {r['problem'].strip()}\n\nSolution: {sol}"


def _render_chat(r):
    m = r.get("messages") or r.get("conversations")
    if not m: return ""
    parts = []
    for x in m:
        role = x.get("role") or x.get("from"); c = x.get("content") or x.get("value") or ""
        parts.append(f"[{role}]\n{c.strip()}")
    return "\n\n".join(parts)



_SC_HDR = __import__("re").compile(r"^(?:<reponame>[^\n<]*)?(?:<filename>[^\n<]*)?(?:<gh_stars>[^\n<]*)?\n?")


_SC_EXT = {"py": "python", "js": "javascript", "ts": "typescript", "tsx": "typescript", "java": "java", "c": "c", "h": "c", "cc": "cpp", "cpp": "cpp",
           "hpp": "cpp", "cxx": "cpp", "cs": "c-sharp", "go": "go", "rs": "rust", "sh": "shell", "sql": "sql", "kt": "kotlin", "rb": "ruby"}


def _render_starcoder(r):
    """StarCoderData puts <reponame>/<filename>/<gh_stars> header tokens in front of some files: strip them (they are not code).
    The rows have no language field: set it from the file extension so lang = code:<language> (rules_v2.code_reason needs it)."""
    p = r.get("max_stars_repo_path") or ""
    r.setdefault("language", _SC_EXT.get(p.rsplit(".", 1)[-1].lower() if "." in p else "", "unknown"))
    return _SC_HDR.sub("", r.get("content") or "", count=1)


def _meta_starcoder(r):
    p = r.get("max_stars_repo_path") or ""
    return dict(repo_name=r.get("max_stars_repo_name"), path=p, stars=r.get("max_stars_count"), ext=p.rsplit(".", 1)[-1].lower() if "." in p else "")

S = {
    # ---------------- English web / edu ----------------
    "nemotron_cc_v2_hq": dict(repo="nvidia/Nemotron-CC-v2", pat=["High-Quality/*"], group="en_web", lang="en",
        license="NVIDIA Data Agreement for Model Training (Nemotron-CC-v2, gated)", sel_desc="High-Quality (actual, not synthetic) bucket",
        token_path="/opt/hf_home/token_nemotron_ccv2",   # 2026-12-01: the pod's default login was refused for this repo; user's token (never printed)
        meta=_meta(["warc_record_id", "url", "quality", "language"])),
    "fineweb_edu_s4": dict(repo="HuggingFaceFW/fineweb-edu", pat=["data/CC-MAIN-202[2345]*/*.parquet"], group="en_web", lang="en",
        license="odc-by", sel_desc="CC-MAIN 2022-2025 dumps, int_score>=4 or score>=3.6", keep=_fwedu_sel,
        meta=_meta(["score", "int_score", "dump", "url", "token_count"])),
    "fineweb_edu_s4_old": dict(repo="HuggingFaceFW/fineweb-edu", pat=["data/CC-MAIN-201[3-9]*/*.parquet", "data/CC-MAIN-202[01]*/*.parquet"], group="en_web", lang="en",
        license="odc-by", sel_desc="CC-MAIN 2013-2021 dumps, int_score>=4 or score>=3.6", keep=_fwedu_sel,
        meta=_meta(["score", "int_score", "dump", "url", "token_count"])),
    "dclm_hq": dict(repo="mlfoundations/dclm-baseline-1.0-parquet", pat=["filtered/*/*.parquet", "filtered/*/*/*.parquet", "filtered/*/*/*/*.parquet"],
        group="en_web", lang="en", license="cc-by-4.0 (DCLM-Baseline 1.0)",
        sel_desc="DCLM-Baseline (already top-10% of DCLM-Pool by its fastText); every 28th file across all global/local shards; keep fasttext_score >= DCLM_MIN",
        keep=lambda r: float(r.get("fasttext_score") or 0) >= 0.5, meta=_meta(["url", "fasttext_score", "language_score"])),
    "ultrafineweb_en_l1hq": dict(repo="openbmb/Ultra-FineWeb", pat=["data/ultrafineweb_l1_en_hq/*"], group="en_web", lang="en",
        license="apache-2.0 (Ultra-FineWeb card)", sel_desc="ultrafineweb_l1_en_hq slice", meta=_meta(["score", "url"])),
    # ---------------- Chinese ----------------
    "cci4_zh_high": dict(repo="BAAI/CCI4.0-M2-Base-v1", pat=["zh_cc-high-loss0/*", "zh_cc-high-loss1/*", "zh_cc-high-loss2/*"],
        group="zh", lang="zh", license="CCI4.0 user agreement (BAAI, gated auto; research+commercial per card)",
        sel_desc="zh_cc-high-loss0/1/2 (BAAI high-quality Chinese CC)", meta=_meta(["id", "score", "url", "quality_score"])),
    "fwedu_zh_v21_45": dict(repo="opencsg/Fineweb-Edu-Chinese-V2.1", pat=["4_5/*"], group="zh", lang="zh", license="apache-2.0",
        sel_desc="score 4-5 bucket", meta=_meta(["score", "source"])),
    "fwedu_zh_v21_34": dict(repo="opencsg/Fineweb-Edu-Chinese-V2.1", pat=["3_4/*"], group="zh", lang="zh", license="apache-2.0",
        sel_desc="score 3-4 bucket (candidate pool; classifier decides)", meta=_meta(["score", "source"])),
    "ultrafineweb_zh": dict(repo="openbmb/Ultra-FineWeb", pat=["data/ultrafineweb_zh/*"], group="zh", lang="zh",
        license="apache-2.0 (Ultra-FineWeb card)", sel_desc="ultrafineweb_zh", meta=_meta(["score", "url"])),
    "wiki_zh": dict(repo="wikimedia/wikipedia", pat=["20231101.zh/*"], group="zh", lang="zh", license="cc-by-sa-3.0 / gfdl",
        sel_desc="zh wikipedia 20231101", meta=_meta(["url", "title"]), prefix_title=True),
    # ---------------- maths ----------------
    "nemotron_cc_math_4plus": dict(repo="nvidia/Nemotron-CC-Math-v1", pat=["4plus/*"], group="math", lang="en",
        license="NVIDIA Open Data License (Nemotron-CC-Math-v1)", sel_desc="4plus", meta=_meta(["url", "finemath_scores"])),
    "megamath_web_pro": dict(repo="LLM360/MegaMath", pat=["megamath-web-pro/*"], group="math", lang="en", license="odc-by",
        sel_desc="megamath-web-pro", meta=_meta(["url", "score"])),
    "finemath_4plus": dict(repo="HuggingFaceTB/finemath", pat=["finemath-4plus/*"], group="math", lang="en", license="odc-by",
        sel_desc="finemath-4plus", meta=_meta(["url", "score", "int_score"])),
    "infiwebmath_4plus": dict(repo="HuggingFaceTB/finemath", pat=["infiwebmath-4plus/*"], group="math", lang="en", license="odc-by",
        sel_desc="infiwebmath-4plus", meta=_meta(["url", "score", "int_score"])),
    # ---------------- code ----------------
    "stackv2_edu": dict(repo="common-pile/stackv2_edu_filtered", pat=["*"], group="code", lang="code", license="permissive (common-pile, per-file licence in meta)",
        sel_desc="Stack-v2-Edu (edu score filtered, permissive licences)", meta=_meta(["repo_name", "path", "language", "license", "license_type", "score", "int_score", "extension"]),
        code=True),
    "opc_anneal_algo": dict(repo="OpenCoder-LLM/opc-annealing-corpus", pat=["algorithmic_corpus/*"], group="code", lang="code", license="odc-by",
        sel_desc="algorithmic_corpus", meta=_meta(["language"]), code=True),
    "opc_anneal_snippet": dict(repo="OpenCoder-LLM/opc-annealing-corpus", pat=["synthetic_code_snippet/*"], group="code", lang="code", license="odc-by",
        sel_desc="synthetic_code_snippet", meta=_meta(["language"]), code=True),
    "opc_anneal_qa": dict(repo="OpenCoder-LLM/opc-annealing-corpus", pat=["synthetic_qa/*"], group="code", lang="code", license="odc-by",
        sel_desc="synthetic_qa (mid/anneal only)", meta=_meta(["language"]), code=True),
    # ---------------- reference ----------------
    "wiki_en": dict(repo="wikimedia/wikipedia", pat=["20231101.en/*"], group="en_ref", lang="en", license="cc-by-sa-3.0 / gfdl",
        sel_desc="en wikipedia 20231101", meta=_meta(["url", "title"]), prefix_title=True),
    "pes2o": dict(repo="common-pile/peS2o_filtered", pat=["*"], group="en_ref", lang="en", license="odc-by / per-paper open licence (common-pile)",
        sel_desc="peS2o (common-pile filtered, open-licence papers)", meta=_meta(["id", "source", "license"])),
    "libretexts": dict(repo="common-pile/libretexts_filtered", pat=["*"], group="en_ref", lang="en", license="CC (common-pile libretexts)",
        sel_desc="LibreTexts open textbooks", meta=_meta(["id", "license"])),
    "pressbooks": dict(repo="common-pile/pressbooks_filtered", pat=["*"], group="en_ref", lang="en", license="CC (common-pile pressbooks)",
        sel_desc="Pressbooks open textbooks", meta=_meta(["id", "license"])),
    # ---------------- mid / anneal (structured; rendered text + original fields in meta) ----------------
    "numinamath15": dict(repo="AI-MO/NuminaMath-1.5", pat=["*"], group="math", lang="en", license="apache-2.0",
        sel_desc="NuminaMath-1.5 problem+solution (human/curated solutions), valid flags only; decon drops AMC/AIME overlaps",
        render=_render_numina, meta=_meta(["source", "answer", "problem_type", "question_type"]), structured=True),
    "omr_concise": dict(repo="nvidia/OpenMathReasoning", pat=["data/cot-*"], group="math", lang="en", license="cc-by-4.0",
        sel_desc="OpenMathReasoning cot split, generated_solution <= 2500 chars (concise only; no long R1 traces)",
        render=_render_omr, meta=_meta(["expected_answer", "problem_source", "pass_rate_72b_tir"]), structured=True),
    "tulu3_sft": dict(repo="allenai/tulu-3-sft-mixture", pat=["data/*"], group="chat", lang="en", license="odc-by (per-subset licences in source)",
        sel_desc="Tulu-3 SFT mixture -> final chat format slice (mid/anneal 1-5%); decon + reply-length cap later",
        render=_render_chat, meta=lambda r: {"messages": r.get("messages"), "source": r.get("source")}, structured=True),
    "gutenberg": dict(repo="common-pile/project_gutenberg_filtered", pat=["*"], group="en_ref", lang="en", license="public domain (common-pile Project Gutenberg)",
        sel_desc="Project Gutenberg books (long-document source for 16K/32K)", meta=_meta(["id", "title", "license"])),
    "arxiv_papers": dict(repo="common-pile/arxiv_papers_filtered", pat=["*"], group="en_ref", lang="en", license="open licences per paper (common-pile arxiv_papers)",
        sel_desc="arXiv papers with open licences (common-pile)", meta=_meta(["id", "license"])),
    "doab": dict(repo="common-pile/doab_filtered", pat=["*"], group="en_ref", lang="en", license="open-access books (common-pile DOAB)",
        sel_desc="DOAB open-access books", meta=_meta(["id", "license"])),
    # ---------------- web survey P0 additions (2026-11-30, NEW_SOURCES_zh.md) ----------------
    "finepdfs_edu_en": dict(repo="HuggingFaceFW/finepdfs-edu", pat=["data/eng_Latn/*"], group="en_ref", lang="en", license="odc-by",
        sel_desc="FinePDFs-Edu English (edu-classified PDF text; long documents feed s2/s3)", meta=_meta(["url", "score", "int_score", "token_count"])),
    "swallow_math_v2_textbook": dict(repo="tokyotech-llm/swallow-math-v2", pat=["stage3-textbook/*"], group="math", lang="en", license="apache-2.0",
        sel_desc="SwallowMath-v2 stage3 textbook rewrite (SYNTHETIC: <=2 epochs, template caps)", meta=_meta(["url", "id"]), synthetic=True),
    "swallow_math_v2_qa": dict(repo="tokyotech-llm/swallow-math-v2", pat=["stage3-qa/*"], group="math", lang="en", license="apache-2.0",
        sel_desc="SwallowMath-v2 stage3 QA rewrite (SYNTHETIC)", meta=_meta(["url", "id"]), synthetic=True),
    "openwebmath": dict(repo="open-web-math/open-web-math", pat=["data/*"], group="math", lang="en", license="odc-by (+CommonCrawl ToU)",
        sel_desc="OpenWebMath (dedup vs FineMath/MegaMath/Nemotron-CC-Math)", meta=_meta(["url", "date"])),
    "mathcode_pile": dict(repo="MathGenie/MathCode-Pile", pat=["*_filtered/*", "mathematical_code/*"], group="math", lang="en", license="apache-2.0",
        sel_desc="MathCode-Pile (filtered web maths + maths code + synthetic subsets; subset kept in meta)", meta=_meta(["id", "source"])),
    "cosmopedia_v2": dict(repo="HuggingFaceTB/smollm-corpus", pat=["cosmopedia-v2/*"], group="en_web", lang="en", license="odc-by",
        sel_desc="Cosmopedia v2 (SYNTHETIC textbooks/stories; <=2 epochs, template caps); every 2nd file", meta=_meta(["prompt", "audience", "format", "seed_data"]), synthetic=True),
    "chinesewebtext2": dict(repo="CASIA-LM/ChineseWebText2.0", pat=["ChineseWebText2.0/*"], group="zh", lang="zh", license="apache-2.0",
        sel_desc="ChineseWebText 2.0; every 4th file (~440 GB of 1.77 TB); keep quality_score >= 0.8 (~top 12%)", meta=_meta(["quality_score", "domain", "toxicity"]),
        keep=lambda r: float(r.get("quality_score") or 0) >= 0.8),
    "fineweb2_cmn": dict(repo="HuggingFaceFW/fineweb-2", pat=["data/cmn_Hani/train/*"], group="zh", lang="zh", license="odc-by",
        sel_desc="FineWeb-2 cmn_Hani (heuristic-only; e5 high band only); every 4th file (~400 GB of 1.6 TB); language_score >= 0.95", meta=_meta(["url", "id", "date", "minhash_cluster_size"]),
        keep=lambda r: float(r.get("language_score") or 0) >= 0.95),
    "swallow_code_v2": dict(repo="tokyotech-llm/swallow-code-v2", pat=["stage5-auto-format/*"], group="code", lang="code", license="apache-2.0",
        sel_desc="SwallowCode-v2 stage5 (Python, LLM-rewritten = SYNTHETIC); every 3rd file (~320 GB of 954 GB); dataset score >= 6", meta=_meta(["id", "score", "repo_name", "path"]), code=True, synthetic=True,
        keep=lambda r: float(r.get("score") or 0) >= 6),
    "txt360_pg19": dict(repo="IFM/TxT360", pat=["data/pg19/*", "data/pg19/*/*"], group="en_ref", lang="en", license="odc-by (TxT360; PG-19 public-domain books)",
        sel_desc="TxT360 PG-19 books (real long documents for s3 32K)", meta=_meta(["meta"])),
    "txt360_phil": dict(repo="IFM/TxT360", pat=["data/phil_papers/*", "data/phil_papers/*/*"], group="en_ref", lang="en", license="odc-by (TxT360)",
        sel_desc="TxT360 PhilPapers", meta=_meta(["meta"])),
    "txt360_pmc": dict(repo="IFM/TxT360", pat=["data/pubmed_central/*", "data/pubmed_central/*/*"], group="en_ref", lang="en", license="odc-by (TxT360; PMC open-access subset)",
        sel_desc="TxT360 PubMed Central full text; every 2nd file", meta=_meta(["meta"])),
    "txt360_freelaw": dict(repo="IFM/TxT360", pat=["data/freelaw/*", "data/freelaw/*/*"], group="en_ref", lang="en", license="odc-by (TxT360; FreeLaw)",
        sel_desc="TxT360 FreeLaw court opinions; every 2nd file", meta=_meta(["meta"])),
    # ---------------- Nemotron-CC v1 (Common Crawl hosted, no HF gate) and v2.1 (HF, access granted) ----------------
    "nemotron_cc_v1_hq": dict(cc_paths="/opt/fd1t/code/nemotron_cc_v1_paths.gz", repo="commoncrawl:contrib/Nemotron/Nemotron-CC",
        pat=["quality=high/kind=actual/kind2=actual/"], group="en_web", lang="en", license="Common Crawl ToU + NVIDIA Nemotron-CC terms (to confirm)",
        sel_desc="Nemotron-CC v1 quality=high kind=actual (real text), every 2nd object across all 99 crawls (~490 GB of 987 GB)", meta=_meta(["warc_record_id", "url", "label"])),
    "nemotron_cc_v1_dqa": dict(cc_paths="/opt/fd1t/code/nemotron_cc_v1_paths.gz", repo="commoncrawl:contrib/Nemotron/Nemotron-CC",
        pat=["quality=high/kind=synthetic/kind2=diverse_qa_pairs/"], group="en_web", lang="en", license="Common Crawl ToU + NVIDIA Nemotron-CC terms",
        sel_desc="Nemotron-CC v1 high diverse_qa_pairs (SYNTHETIC; audit sample first: every 20th object)", meta=_meta(["warc_record_id", "url"]), synthetic=True),
    "nemotron_cc_v21_hq": dict(repo="nvidia/Nemotron-CC-v2.1", pat=["High-Quality/*"], group="en_web", lang="en",
        license="NVIDIA Data Access Agreement for Model Training (Nemotron-CC-v2.1)", sel_desc="v2.1 High-Quality (actual; 2024-2025 crawls)", meta=_meta(["url", "warc_record_id"])),
    "nemotron_cc_v21_hq_tr": dict(repo="nvidia/Nemotron-CC-v2.1", pat=["High-Quality-Translated-To-English/*"], group="en_web", lang="en",
        license="NVIDIA Data Access Agreement for Model Training", sel_desc="v2.1 High-Quality translated to English (audit translation quality)", meta=_meta(["url", "language"])),
    "nemotron_cc_v21_dqa": dict(repo="nvidia/Nemotron-CC-v2.1", pat=["High-Quality-DQA/*"], group="en_web", lang="en",
        license="NVIDIA Data Access Agreement for Model Training", sel_desc="v2.1 HQ diverse QA (SYNTHETIC)", meta=_meta(["url"]), synthetic=True),
    "nemotron_cc_v21_hq_syn": dict(repo="nvidia/Nemotron-CC-v2.1", pat=["High-Quality-Synthetic/*"], group="en_web", lang="en",
        license="NVIDIA Data Access Agreement for Model Training", sel_desc="v2.1 HQ synthetic rephrasings (SYNTHETIC; every 4th file, audit first)", meta=_meta(["url"]), synthetic=True),
    "txt360_arxiv": dict(repo="IFM/TxT360", pat=["data/arxiv/*", "data/arxiv/*/*"], group="en_ref", lang="en", license="odc-by (IFM/TxT360 v1.1)",
        sel_desc="TxT360 arXiv tex->md (dedup vs common-pile arxiv)", meta=_meta(["subset", "meta"])),
    "txt360_wikiext": dict(repo="IFM/TxT360", pat=["v1.1/wikipedia_extended/*", "v1.1/wikipedia_extended/*/*"], group="en_ref", lang="en", license="odc-by (IFM/TxT360 v1.1)",
        sel_desc="TxT360 Wikipedia extended (article + linked abstracts; long docs s2/s3); every 2nd file", meta=_meta(["subset", "meta"])),
    "txt360_uspto": dict(repo="IFM/TxT360", pat=["data/uspto/*", "data/uspto/*/*"], group="en_ref", lang="en", license="odc-by (IFM/TxT360 v1.1)",
        sel_desc="TxT360 USPTO patents", meta=_meta(["subset", "meta"])),
    "txt360_se": dict(repo="IFM/TxT360", pat=["data/stackexchange/*", "data/stackexchange/*/*"], group="en_ref", lang="en", license="odc-by (IFM/TxT360 v1.1)",
        sel_desc="TxT360 StackExchange (dedup vs common-pile SE)", meta=_meta(["subset", "meta"])),
    "txt360_hn": dict(repo="IFM/TxT360", pat=["data/hackernews/*", "data/hackernews/*/*"], group="en_web", lang="en", license="odc-by (IFM/TxT360 v1.1)",
        sel_desc="TxT360 HackerNews threads", meta=_meta(["subset", "meta"])),
    "txt360_dmmath": dict(repo="IFM/TxT360", pat=["data/dm_maths/*", "data/dm_maths/*/*"], group="math", lang="en", license="odc-by (IFM/TxT360 v1.1)",
        sel_desc="TxT360 DeepMind maths (SYNTHETIC arithmetic; capped)", meta=_meta(["subset", "meta"]), synthetic=True),
    # ---------------- CCI3-HQ, IndustryCorpus2, Nemotron-CC-Code ----------------
    "cci3_hq": dict(repo="BAAI/CCI3-HQ", pat=["data/*"], group="zh", lang="zh", license="CCI3-HQ user agreement (BAAI; access granted)",
        sel_desc="CCI3.0-HQ (zh priority #1; dedup vs CCI4)", meta=_meta(["id", "score", "url"])),
    "industry2_zh_hq": dict(repo="BAAI/IndustryCorpus2", pat=['subject_education_education/chinese/high/*', 'medicine_health_psychology_traditional_chinese_medicine/chinese/high/*', 'law_judiciary/chinese/high/*', 'finance_economics/chinese/high/*', 'computer_communication/chinese/high/*', 'technology_scientific_research/chinese/high/*', 'current_affairs_government_administration/chinese/high/*', 'mathematics_statistics/chinese/high/*', 'biomedicine/chinese/high/*', 'agriculture_forestry_animal_husbandry_fishery/chinese/high/*', 'electric_power_energy/chinese/high/*', 'literature_emotion/chinese/high/*'], group="zh", lang="zh", license="IndustryCorpus2 user agreement (BAAI; access granted)",
        sel_desc="IndustryCorpus2 chinese/high tier, knowledge domains only (no entertainment/sports/tourism/ads)", meta=_meta(["id", "industry_type", "score"])),
    "industry2_en_hq": dict(repo="BAAI/IndustryCorpus2", pat=['subject_education_education/english/high/*', 'medicine_health_psychology_traditional_chinese_medicine/english/high/*', 'law_judiciary/english/high/*', 'finance_economics/english/high/*', 'computer_communication/english/high/*', 'technology_scientific_research/english/high/*', 'current_affairs_government_administration/english/high/*', 'mathematics_statistics/english/high/*', 'biomedicine/english/high/*', 'agriculture_forestry_animal_husbandry_fishery/english/high/*', 'electric_power_energy/english/high/*'], group="en_web", lang="en", license="IndustryCorpus2 user agreement (BAAI; access granted)",
        sel_desc="IndustryCorpus2 english/high tier, knowledge domains; every 2nd file", meta=_meta(["id", "industry_type", "score"])),
    "nemotron_cc_code": dict(repo="nvidia/Nemotron-CC-Code-v1", pat=["data/*"], group="code", lang="en", license="NVIDIA Open Data License (Nemotron-CC-Code-v1)",
        sel_desc="Nemotron-CC-Code-v1 (code-rich CC pages); every 4th file; code-page rules + e5 + audit", meta=_meta(["url", "warc_record_id"])),
    "skypile": dict(repo="Skywork/SkyPile-150B", pat=["data/*"], group="zh", lang="zh", license="Skywork Community License + Apache-2.0 (commercial use approved)",
        sel_desc="SkyPile-150B; every 2nd file (~333 GB of 665 GB); dedup vs CCI4/CCI3/FWE-zh", meta=_meta(["id", "url"])),
    "stackexchange": dict(repo="common-pile/stackexchange_filtered", pat=["*"], group="en_ref", lang="en", license="CC-BY-SA (common-pile StackExchange)",
        sel_desc="StackExchange Q&A (common-pile filtered; ingested 2026-11-30)", meta=_meta(["id", "source"])),
    # ---------------- synthetic picks, (SYNTH_CANDIDATES_20261130_zh.md) ----------------
    "nemo_math_textbooks": dict(repo="nvidia/Nemotron-Pretraining-Specialized-v1", pat=["Nemotron-Pretraining-Math-Textbooks/*"], group="math", lang="en",
        license="cc-by-4.0 (Nemotron-Pretraining-Specialized-v1; Qwen3-generated)", sel_desc="Math-Textbooks (SYNTHETIC textbook sections from CC-Math undergrad+; <=2 epochs)",
        meta=_meta(["uuid", "category", "models_used"]), synthetic=True),
    "nemo_cc_math_4plus_mind": dict(repo="nvidia/Nemotron-CC-Math-v1", pat=["4plus_MIND/*"], group="math", lang="en",
        license="NVIDIA Open Data License (Nemotron-CC-Math-v1)", sel_desc="4plus_MIND (SYNTHETIC math dialogues over CC-Math 4plus); every 2nd file (~35B of 73B)",
        meta=_meta(["id", "url"]), synthetic=True),
    "nemo_wiki_rewrite": dict(repo="nvidia/Nemotron-Pretraining-Specialized-v1", pat=["Nemotron-Pretraining-Wiki-Rewrite/*"], group="en_ref", lang="en",
        license="cc-by-sa-4.0 (Wikipedia rewrite, Qwen3-30B-A3B)", sel_desc="Wiki-Rewrite (SYNTHETIC clarity rewrite of en Wikipedia; counts with wiki_en epochs)",
        meta=_meta(["uuid", "category", "models_used"]), synthetic=True),
    "nemo_code_concepts": dict(repo="nvidia/Nemotron-Pretraining-Specialized-v1.1", pat=["Nemotron-Pretraining-Code-Concepts/*"], group="code", lang="code:python",
        license="cc-by-4.0 (Nemotron-Pretraining-Specialized-v1.1; gpt-oss-generated)", sel_desc="Code-Concepts (SYNTHETIC Python functions with doctests; completion style)",
        meta=_meta(["uuid", "category", "models_used"]), synthetic=True),
    "nemo_spec11_small": dict(repo="nvidia/Nemotron-Pretraining-Specialized-v1.1",
        pat=["Nemotron-Pretraining-Formal-Logic/*", "Nemotron-Pretraining-Economics/*", "Nemotron-Pretraining-Unconditional-Algorithmic/*"], group="synth", lang="en",
        license="cc-by-4.0 (Nemotron-Pretraining-Specialized-v1.1)", sel_desc="Formal-Logic + Economics MC + Unconditional-Algorithmic (SYNTHETIC, small)",
        meta=_meta(["uuid", "category", "models_used"]), synthetic=True, structured=True),
    # ---------------- Ultra-FineWeb-L3 multi_style, "only the high-quality part": top 40% by UFW classifier + rules ----------------
    "ufw_l3_zh_ms": dict(repo="openbmb/Ultra-FineWeb-L3", pat=["data/ultrafineweb_zh_l3/multi_style/*"], group="zh", lang="zh",
        license="apache-2.0 (Ultra-FineWeb-L3; Qwen3-30B-A3B / MiniCPM4 rewrites)", sel_desc="UFW-L3 zh multi_style (SYNTHETIC rewrite); every 2nd file; UFW clf >= 0.876 (top 40%) + ufw_rules",
        meta=_meta(["uid", "style"]), synthetic=True, keep=lambda r: __import__("ufw_keep").keep(r, "zh")),
    "ufw_l3_en_ms": dict(repo="openbmb/Ultra-FineWeb-L3", pat=["data/ultrafineweb_en_l3/multi_style/*"], group="en_web", lang="en",
        license="apache-2.0 (Ultra-FineWeb-L3; Qwen3-30B-A3B / MiniCPM4 rewrites)", sel_desc="UFW-L3 en multi_style (SYNTHETIC rewrite); every 4th file; UFW clf >= 0.978 (top 40%) + ufw_rules",
        meta=_meta(["uid", "style"]), synthetic=True, keep=lambda r: __import__("ufw_keep").keep(r, "en")),
    # ---------------- real source code, via main ("code group gets REAL source code, >= 40%"), fix_blockers ----------------
    "starcoder_core": dict(repo="bigcode/starcoderdata", pat=[f"{x}/*" for x in ("python", "javascript", "typescript", "java", "c", "cpp", "c-sharp", "go", "rust",
                                                                            "shell", "sql", "kotlin", "ruby", "jupyter-scripts-dedup-filtered")],
        group="code", lang="code", code=True,
        license="The Stack v1.2 terms (permissively licensed GitHub files; gated: terms accepted on the pod's HF login; PII-redacted, opt-outs removed)",
        sel_desc="StarCoderData, 14 core languages (real GitHub source files); every 2nd file; pre-select max_stars_count >= 1 and 200-100k chars; "
                 "<reponame>/<filename>/<gh_stars> header tokens stripped; then filter v1.2 code rules + 13-gram decon + group dedup + 200-doc audit",
        render=_render_starcoder, meta=_meta_starcoder,
        keep=lambda r: (r.get("max_stars_count") or 0) >= 1 and 200 <= len(r.get("content") or "") <= 100_000),
}
