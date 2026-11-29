"""adapt_commonpile.py -- common-pile/*_filtered json.gz collections -> norm/en_ref/<source>.
Usage: adapt_commonpile.py SOURCE [--workers N] [--max-files N] [--files-from K]
One input file == one shard_tag (resumable).  Selection rules per source are in SOURCES below (evidence: audit/pilot reading, see AUDIT_*.md).
"""
import os, sys, re, json, time, gzip, argparse
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
os.environ.setdefault("HF_HOME", "/opt/hf_home"); os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
from multiprocessing import Pool
from normlib import ShardWriter

NORM = os.environ.get("NORM_OVERRIDE", "/opt/pretrain_next/data500b/norm/en_ref")
RAW = "/opt/pretrain_next/data500b/raw/en_ref"
ARXIV_RESERVE_FROM = "2024-02-01"   # newest data is 2024-07-31; latest six months (>= 2024-02-01) reserved for validation
ENT = re.compile(r"&#\d+;|&[a-z]+;")


def lic_short(m):
    return str(m.get("license", ""))[:80]


# ---- per-source selectors: return (text, lang, orig_id, url, meta) or None --------------------------------------------------------
RAW_TEX = re.compile(r"\\(?:documentclass|usepackage|newcommand|DIFadd|DIFdel|label|ref|cite|bibitem)\b|\\end\{document\}")


def header_repeats(t, n=4000):
    from collections import Counter
    c = Counter(l.strip() for l in t[:n].split("\n") if len(l.strip()) >= 30)
    return sum(1 for v in c.values() if v >= 3)


def sel_arxiv(d):
    t, m = d["text"], d["metadata"]
    if d["created"] >= ARXIV_RESERVE_FROM or len(t) < 5000:
        return None
    if len(RAW_TEX.findall(t)) >= 5 or header_repeats(t) >= 1:
        return None                                   # raw LaTeX source left in text / author-affiliation block repeated per author
    if sum(c.isalpha() for c in t[:50000]) / min(len(t), 50000) < 0.55:
        return None                                   # formula soup / garbled extraction
    ri = max(t.rfind("\n## References"), t.rfind("\n# References"), t.rfind("\n###### References"), t.rfind("\nReferences  \n"))
    if ri > 0 and (len(t) - ri) / len(t) > 0.35:
        return None                                   # reference-list dominated
    return t, "en", d["id"], m.get("url"), {"created": d["created"], "n_chars": len(t), "paper_license": lic_short(m)}


CAP = re.compile(r"^(Table|Figure|Fig\.?|TABLE|FIGURE|Supplementary (?:Table|Figure)s?)\s*S?\d+")
MARKS = re.compile("[\u0300-\u036f\ufe00-\ufe0f\ufb00-\ufb06]")


def trim_captions(t):
    """cut a trailing block of figure/table captions (only when it starts in the second half of the document and all lines after are short)"""
    lines = t.split("\n"); i = len(lines) - 1; first = None
    while i >= 0 and len(lines[i]) < 400:
        if CAP.match(lines[i].strip()):
            first = i
        i -= 1
    if first is not None and first > len(lines) * 0.5:
        return "\n".join(lines[:first]).rstrip()
    return t


RUNIN = re.compile(r"[a-z]{2}[.)][A-Z][a-z]")


def hash01(s):
    import hashlib
    return int(hashlib.sha1(str(s).encode()).hexdigest()[:8], 16) / 2**32


def sel_pes2o(d):
    t, m = d["text"], d["metadata"]
    if len(t) < 8000 or "." * 8 in t[:20000] or len(MARKS.findall(t[:30000])) > 3:
        return None                                    # TOC dot-leaders / ligature + combining-mark extraction debris
    if sum(c.isalpha() for c in t[:30000]) / min(len(t), 30000) < 0.62:
        return None
    fields = m.get("s2fieldsofstudy") or []
    rate = 0.25 if ("Medicine" in fields or "Biology" in fields) else 0.5     # volume control: pool is ~45B tokens, budget ~14-18B
    if hash01(d["id"]) >= rate:
        return None
    t = trim_captions(t)
    if re.match(r"\d+ [A-Z]", t) or len(RUNIN.findall(t[-700:])) >= 2:
        return None                                    # opens with footnote/affiliation numbering; ends in run-in figure-caption debris ("plane.d is the")
    if len(t) < 8000 or t.rstrip()[-1] not in ".)?!\"'\u201d\u2019]%":
        return None                                    # truncated / ends in a fragment
    meta = {"year": m.get("year"), "fields": fields, "pdf_src": m.get("pdf_src"), "oa_status": m.get("oa_status"),
            "paper_license": m.get("oa_license"), "n_chars": len(t)}
    return t, "en", d["id"], m.get("oa_url"), meta


BAD_PG = re.compile(r"(Volume|Vol\.) ?\d+|No\. ?\d+|Magazine|Punch|Journal|Compilation of the|Catalogue|Catalog of|Dictionary|Index|Proceedings|Report of|Reports of|Statutes|Almanac|Gazette|Review, |Bulletin|Transactions|Encyclop", re.I)
HDR_END = re.compile(r"\n\s*\n\s*\n")


def sel_gutenberg(d):
    t, m = d["text"], d["metadata"]
    title = (m.get("title") or "").replace("\r", "").strip()
    if m.get("language") != "en" or len(t) < 8000 or BAD_PG.search(title):
        return None
    header = footer = ""
    mt = re.match(r"\s*((?:Produced by|E-text prepared by|Etext produced by|This etext was produced|Transcribed from|Prepared by|Scanned and proofed|Proofed by)[^\n]*(?:\n[^\n]+)*)\n\s*\n", t)
    if mt:
        header, t = t[:mt.end()], t[mt.end():]
    mf = re.search(r"\n\s*(End of (?:the )?Project Gutenberg|\*\*\* ?END OF)[\s\S]*$", t)
    if mf and len(t) - mf.start() < 6000:
        footer, t = t[mf.start():], t[:mf.start()]
    t = t.strip("\n")
    me = None
    for me in re.finditer(r"\n[ \t]*(?:THE END|The End|FINIS|Finis)\.?[ \t]*\n", t[-6000:]):
        pass
    if me is not None and len(t) - (len(t[-6000:]) - me.end()) > 8000:
        cut = len(t) - (len(t[-6000:]) - me.end())
        footer = t[cut:][:600] + footer; t = t[:cut].rstrip("\n")
    mn = re.search(r"\n\s*(?:TRANSCRIBER|Transcriber)[\u2019']?[sS]?\s*(?:NOTES?|Notes?)[^\n]*\n", t[-9000:])
    if mn:
        cut = len(t) - 9000 + mn.start() if len(t) > 9000 else mn.start()
        footer = t[cut:][:600] + footer; t = t[:cut].rstrip("\n")
    mi = None
    for mi in re.finditer(r"\n\s*(?:INDEX|Index|GENERAL INDEX|INDEX OF [A-Z ]+)\.?\s*\n", t[int(len(t) * 0.8):]):
        pass
    if mi is not None:
        cut = int(len(t) * 0.8) + mi.start()
        footer = "[index trimmed] " + footer; t = t[:cut].rstrip("\n")
    if len(t) < 8000:
        return None
    tail = [l.strip() for l in t[-1500:].split("\n")[1:] if l.strip()]
    if tail and sum(1 for l in tail if len(l) < 45 and not l.endswith((".", "!", "?", '"', "\u201d", "\u2019", "'"))) / len(tail) > 0.8:
        return None                                    # ends in an index / list / dramatis personae / ads
    meta = {"title": title, "n_chars": len(t), "gutenberg_header": header.strip()[:600], "gutenberg_footer": footer.strip()[:600]}
    return t, "en", d["id"], m.get("url"), meta


ATTR = re.compile(r"^(Contributors and Attributions?|Licenses? and Attributions?|Licensing and Attributions?|Media Attributions?|Attributions?|Copyright and Attributions?)\s*:?$", re.I)


def trim_attribution(t):
    """cut a trailing 'Contributors and Attributions' style licence list (only in the last 35% of the page)"""
    lines = t.split("\n"); cut = None
    for i in range(len(lines) - 1, -1, -1):
        if ATTR.match(lines[i].strip()):
            cut = i
        if i < len(lines) * 0.65:
            break
    return "\n".join(lines[:cut]).rstrip() if cut is not None else t


END = (".", "!", "?", '"', "\u201d", "\u2019", ")", "]")


BOILER = re.compile(r"^[#*\s]*(References?|Bibliography|Author details|Author Contributions?|Funding|Conflicts? of Interest|Informed Consent Statement|Data Availability Statement|Institutional Review Board Statement|Acknowledg(?:e)?ments?|Disclaimer|Publisher.s Note|Notes?)[#*:\s.]*$", re.I)


def cut_boiler(t):
    """cut trailing back-matter (funding / conflicts / references / acknowledgements) if it starts in the last 35% of the section"""
    lines = t.split("\n"); cut = None
    for i in range(len(lines) - 1, -1, -1):
        if BOILER.match(lines[i]):
            cut = i
        if i < len(lines) * 0.65:
            break
    return "\n".join(lines[:cut]).rstrip() if cut is not None else t


def tail_fix(t):
    """drop trailing short non-sentence lines (glossaries, exercise stubs, figure fragments, dangling headings); None if the page is list-dominated
    or does not end in sentence punctuation afterwards (chunk cut mid-sentence)"""
    lines = t.split("\n"); n0 = len(t)
    while lines and (not lines[-1].strip() or (len(lines[-1]) < 90 and not lines[-1].rstrip().endswith(END))):
        lines.pop()
    t2 = "\n".join(lines).rstrip()
    if not t2 or len(t2) < 0.65 * n0 or not t2.endswith(END):
        return None
    return t2


def sel_simple(minlen, extra=None, trim=False, tailfix=False, no_front=False):
    def f(d):
        t, m = d["text"], d["metadata"]
        if "[ohm_question" in t or (extra and not extra(d)):
            return None
        trimmed = 0
        if trim:
            t2 = trim_attribution(t); trimmed = len(t) - len(t2); t = t2
        if tailfix:
            if no_front:
                if "Will-be-set-by-IN-TECH" in t or t.lstrip().startswith(("**Author details", "Author details")):
                    return None
                t = cut_boiler(t)
            t2 = tail_fix(t)
            if t2 is None:
                return None
            trimmed += len(t) - len(t2); t = t2
        if no_front and "Copyright Statement" in t[:3000]:
            return None
        if len(t) < minlen:
            return None
        meta = {k: m.get(k) for k in ("title", "author", "book_url", "publisher", "institution", "subject", "isbn", "wiki", "namespace", "site") if m.get(k) not in (None, "")}
        meta["n_chars"] = len(t)
        if trimmed:
            meta["trimmed"] = trimmed
        return t, "en", d["id"], m.get("url"), meta
    return f


DROPCAP = re.compile(r"^(?:[A-Z]{2,}|[B-HJ-Z])\s+[a-z]")


def wm_ok(wiki):
    def f(d):
        m = d["metadata"]; t = d["text"]
        if wiki == "wikisource.com" and DROPCAP.match(t):
            return False                               # chapter opens with an all-caps fragment: the drop-cap first letter was lost in extraction
        if m.get("wiki") != wiki or str(m.get("namespace")) != "0":
            return False
        if wiki == "wikisource.com" and ("DCPD Number" in t[-600:] or "Categories:" in t[-600:]):
            return False
        if len(ENT.findall(t)) > 3:
            return False
        lines = t.split("\n")
        if sum(1 for l in lines if l.lstrip().startswith("* ")) / max(1, len(lines)) > 0.35:
            return False
        return True
    return f


def se_ok(d):
    s = d["metadata"].get("site", "")
    if ".meta." in s or s.startswith("meta."):
        return False
    t = d["text"]
    return t.count("\n") >= 5


SOURCES = {
    # name: (repo, license, file prefix filter, selector, selection text)
    "arxiv_papers": ("common-pile/arxiv_papers_filtered", "mixed CC-BY / CC-BY-SA / CC0 / PD per paper (meta.paper_license)", sel_arxiv,
                     "created < 2024-02-01 (latest 6 months reserved); >=5000 chars; alpha share>=0.55; reference list < 35% of doc; >=5 raw-LaTeX commands (\\documentclass/\\label/\\cite...) or a header line repeated >=3 times rejected"),
    "pes2o": ("common-pile/peS2o_filtered", "CC-BY / CC-BY-SA / CC0 / PD per paper (meta.paper_license)", sel_pes2o,
              ">=8000 chars after trimming trailing figure/table caption blocks; alpha share>=0.62; no dot-leader/ligature/combining-mark debris; must end in sentence punctuation; no run-in caption debris in the last 700 chars, no footnote/affiliation opening; deterministic id-hash sample 25% of Medicine/Biology papers and 50% of other fields (volume control)"),
    "gutenberg": ("common-pile/project_gutenberg_filtered", "Public Domain", sel_gutenberg,
                  "language en; >=8000 chars after removing Gutenberg header/footer (kept in meta); periodicals/serials/dictionaries/reports by title regex rejected; last 1500 chars not list-like"),
    "libretexts": ("common-pile/libretexts_filtered", "CC-BY / CC-BY-SA / PD / GFDL per page (see url)", sel_simple(2000, trim=True, tailfix=True), "REJECTED after second audit (<90% A/B, tiny volume): >=2000 chars after trimming trailing attribution lists and non-sentence tail lines; must end in sentence punctuation; no [ohm_question placeholders"),
    "pressbooks": ("common-pile/pressbooks_filtered", "CC-BY / CC-BY-SA / CC0 / PD per book", sel_simple(2000, trim=True, tailfix=True), "REJECTED after second audit (<90% A/B, tiny volume)"),
    "oercommons": ("common-pile/oercommons_filtered", "CC-BY / CC-BY-SA / PD per item", sel_simple(2500), "REJECTED after audit (metadata lists, templates, bibliographies; ~50% C)"),
    "doab": ("common-pile/doab_filtered", "CC-BY / CC-BY-SA (open-access books)", sel_simple(3000, tailfix=True, no_front=True), ">=3000 chars (sections of open-access books); trailing non-sentence lines trimmed; must end in sentence punctuation (chunks cut mid-sentence rejected); eBook front matter rejected"),
    "wikisource": ("common-pile/wikimedia_filtered", "CC-BY-SA-4.0", sel_simple(1500, wm_ok("wikisource.com")), "wiki=wikisource, ns 0, >=1500 chars, <=3 HTML entities, bullet lines <35%, no lost drop-cap opening (^[A-Z]{2,} [a-z] or single capital other than A/I); no Categories:/DCPD metadata tail"),
    "wikibooks": ("common-pile/wikimedia_filtered", "CC-BY-SA-4.0", sel_simple(1500, wm_ok("wikibooks.com")), "REJECTED after audit (fan pages, citation stubs, game walkthroughs; ~35% C)"),
    "wikinews": ("common-pile/wikimedia_filtered", "CC-BY-SA-4.0", sel_simple(1500, wm_ok("wikinews.com")), "REJECTED after pilot: wiki links removed leaving holes (not used)"),
    "wikisisters": ("common-pile/wikimedia_filtered", "CC-BY-SA-4.0", None, "routes wikisource/wikibooks/wikinews ns 0 docs into three sources (see their rules)"),
    "public_domain_review": ("common-pile/public_domain_review_filtered", "CC-BY-SA-4.0", sel_simple(2500), ">=2500 chars (essays; short captions dropped)"),
    "stackexchange": ("common-pile/stackexchange_filtered", "CC-BY-SA-3.0/4.0", sel_simple(2500, se_ok), "REJECTED after pilot (unlabelled comment threads fused with answers); superseded by adapt_stackexchange.py (not used)"),
    "peps": ("common-pile/python_enhancement_proposals_filtered", "Public Domain", sel_simple(3000), ">=3000 chars"),
}


def work(args):
    name, fname = args
    from huggingface_hub import hf_hub_download
    repo, lic, selector, seltxt = SOURCES[name][:4]
    out = f"{NORM}/{name}"
    tag = fname.replace(".json.gz", "")
    if name == "wikisisters":
        out = f"{NORM}/wikisource"
    if ShardWriter.is_done(out, tag):
        return fname, "skip"
    for attempt in range(4):
        try:
            p = hf_hub_download(repo, fname, repo_type="dataset", local_dir=f"{RAW}/{name}"); break
        except Exception as e:
            print("download retry", fname, repr(e)[:200], flush=True); time.sleep(10 * (attempt + 1))
    else:
        return fname, "FAILED download"
    if name == "wikisisters":
        subs = {"wikisource.com": "wikisource"}
        ws = {k: ShardWriter(f"{NORM}/{v}", v, "en_ref", lic, repo, "", SOURCES[v][3], shard_tag=tag) for k, v in subs.items()}
        sels = {k: SOURCES[v][2] for k, v in subs.items()}
        n_in = 0
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                n_in += 1
                d = json.loads(line)
                k = d["metadata"].get("wiki")
                if k not in ws:
                    continue
                r = sels[k](d)
                if r is None:
                    ws[k].reject(); continue
                t, lang, oid, url, meta = r
                ws[k].add(t, lang, orig_id=oid, url=url, meta=meta)
        st = {v: ws[k].close() for k, v in subs.items()}
        os.remove(p)
        return fname, dict(n_in=n_in, **st)
    w = ShardWriter(out, name, "en_ref", lic, repo, "", seltxt, shard_tag=tag)
    n_in = 0
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            n_in += 1
            d = json.loads(line)
            r = selector(d)
            if r is None:
                w.reject(); continue
            t, lang, oid, url, meta = r
            w.add(t, lang, orig_id=oid, url=url, meta=meta)
    st = w.close()
    os.remove(p)
    return fname, dict(n_in=n_in, **st)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("source"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-files", type=int, default=0); ap.add_argument("--files-from", type=int, default=0)
    a = ap.parse_args()
    from huggingface_hub import HfApi
    repo = SOURCES[a.source][0]
    files = sorted(s.rfilename for s in HfApi().dataset_info(repo).siblings if s.rfilename.endswith(".json.gz"))
    files = files[a.files_from:]
    if a.max_files:
        files = files[:a.max_files]
    print(time.strftime("%F %T"), a.source, "start", len(files), "files", flush=True)
    with Pool(a.workers) as pool:
        for fname, st in pool.imap_unordered(work, [(a.source, f) for f in files]):
            print(time.strftime("%F %T"), fname, st, flush=True)
    print("ALL DONE", flush=True)
