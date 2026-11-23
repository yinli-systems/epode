"""keyframe_darkroom: Keyframe (video-model codename) v3 pretraining-data pipeline. CPU only.

  PYTHONHASHSEED=0 python keyframe_darkroom.py audit --out DIR --docs 4000
  PYTHONHASHSEED=0 python keyframe_darkroom.py scale --out DIR --budget_gb 100

Per document (parallel workers): source license check -> cleanup -> source-aware quality rules -> secret drop + PII
redaction -> Python syntax check (raw code) -> benchmark 13-gram decontamination -> MinHash signature -> tokenize.
Main process: exact (normalized SHA) + near-duplicate (MinHash LSH, 14x9) dedup across all sources, hash-based val
split (0.5%, capped per source), synthetic tagging, mix quotas with a synthetic cap, max 1 epoch per source.
Outputs: shards with .bin (uint32 cl100k tokens, EOT-prefixed docs) + .idx (doc offset, source id), per-shard manifest,
cumulative storyboard.json / quality_report.md. Nothing here marks the data training-ready.
"""
import os, re, sys, json, time, glob, math, random, pickle, hashlib, argparse, threading, unicodedata, collections, ast, shutil
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0 (hash-stable n-grams and MinHash shingles)"
BASE = "/workspace/keyframe"
CACHE = f"{BASE}/hf_cache"
PERMISSIVE_CODE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "cc0-1.0"}
OK_SAMPLE_LICENSES = {"cc-by-4.0", "cc-by-2.0", "cc0-1.0", "odc-by", "mit", "apache-2.0",
                      "cc-by-sa-4.0,gfdl", "cc-by-sa-4.0", "cc-by-sa-3.0"}  # share-alike accepted, flagged in manifest (same policy as zhwiki)
CODE_LANGS = {"Python", "JavaScript", "TypeScript", "Java", "C++", "C", "C#", "GO", "Go", "Rust", "Shell", "PHP", "Ruby",
              "SQL", "Scala", "Kotlin", "Swift", "Julia", "Lua", "Haskell", "Perl", "R", "Markdown", "TeX", "Dockerfile", "Makefile"}
NSP = "nvidia/Nemotron-Pretraining-Specialized-v1"
NVDA = "NVIDIA Data Agreement for Model Training: internal model training only; no redistribution of data or derived shards; models distributed may carry Qwen/phi-4 license obligations"

# name: repo, prefix(es), reader, kind, lang, synthetic, license note
SOURCES = {
    "fwe":           dict(repo="HuggingFaceTB/smollm-corpus", pre=["fineweb-edu-dedup/"], rd="text", kind="web", lang="en", syn=False, lic="odc-by"),
    "dclm":          dict(repo="mlfoundations/dclm-baseline-1.0-parquet", pre=["filtered/"], rd="text", kind="web", lang="en", syn=False, lic="cc-by-4.0"),
    "fwe_zh":        dict(repo="opencsg/Fineweb-Edu-Chinese-V2.1", pre=["4_5/", "3_4/"], rd="text", kind="web_zh", lang="zh", syn=False, lic="apache-2.0"),
    "zhwiki":        dict(repo="wikimedia/wikipedia", pre=["20231101.zh/"], rd="wiki", kind="wiki_zh", lang="zh", syn=False, lic="cc-by-sa-3.0 / gfdl (share-alike)"),
    "zh_cosmo":      dict(repo="opencsg/chinese-cosmopedia", pre=["data/"], rd="text", kind="synth", lang="zh", syn=True, lic="apache-2.0"),
    "code":          dict(repo="codeparrot/github-code-clean", pre=["data/"], rd="code", kind="code", lang="code", syn=False, lic="per-file permissive only (mit/apache/bsd/isc/unlicense/cc0)"),
    "cc_code":       dict(repo="nvidia/Nemotron-CC-Code-v1", pre=["data/"], rd="text", kind="code_web", lang="en", syn=False, lic=NVDA),
    "synth_code":    dict(repo="nvidia/Nemotron-Pretraining-Code-v1", pre=["Synthetic-Code/"], rd="text", kind="synth", lang="code", syn=True, lic=NVDA),
    "code_concepts": dict(repo="nvidia/Nemotron-Pretraining-Specialized-v1.1", pre=["Nemotron-Pretraining-Code-Concepts/"], rd="lic_text", kind="synth", lang="code", syn=True, lic="cc-by-4.0 (per-sample checked)"),
    "math3":         dict(repo="nvidia/Nemotron-CC-Math-v1", pre=["3/"], rd="text", kind="math_web", lang="en", syn=False, lic=NVDA),
    "math4":         dict(repo="nvidia/Nemotron-CC-Math-v1", pre=["4plus/"], rd="text", kind="math_web", lang="en", syn=False, lic=NVDA),
    "mind":          dict(repo="nvidia/Nemotron-CC-Math-v1", pre=["4plus_MIND/"], rd="text", kind="synth", lang="en", syn=True, lic=NVDA),
    "math_tb":       dict(repo=NSP, pre=["Nemotron-Pretraining-Math-Textbooks/"], rd="lic_text", kind="synth", lang="en", syn=True, lic="cc-by-4.0 (per-sample checked)"),
    "omr":           dict(repo="nvidia/OpenMathReasoning", pre=["data/cot-"], rd="omr", kind="synth", lang="en", syn=True, lic="cc-by-4.0"),
    "cosmo":         dict(repo="HuggingFaceTB/smollm-corpus", pre=["cosmopedia-v2/"], rd="text", kind="synth", lang="en", syn=True, lic="odc-by"),
    "stem_sft":      dict(repo=NSP, pre=["Nemotron-Pretraining-STEM-SFT/"], rd="lic_text", kind="synth", lang="en", syn=True, lic="cc-by-4.0 (per-sample checked)"),
    "rqa":           dict(repo=NSP, pre=["Nemotron-Pretraining-RQA/"], rd="lic_text", kind="synth", lang="en", syn=True, lic="cc-by-4.0 (per-sample checked)"),
    "wiki":          dict(repo=NSP, pre=["Nemotron-Pretraining-Wiki-Rewrite/"], rd="lic_text", kind="synth", lang="en", syn=True, lic="cc-by-sa-4.0 / gfdl per sample (share-alike)"),
    "infinibyte":    dict(repo=NSP, pre=["Nemotron-Pretraining-InfiniByte-Reasoning/"], rd="lic_text", kind="synth", lang="en", syn=True, lic="cc-by-4.0 (per-sample checked)"),
    "fact":          dict(repo="nvidia/Nemotron-Pretraining-Specialized-v1.2", pre=["Nemotron-Pretraining-Fact-Seeking/"], rd="lic_text", kind="synth_short", lang="en", syn=True, lic="cc-by-4.0 (per-sample checked)"),
    # high-quality additions (2026-10-29): FineWeb-Edu top band, FineMath top band, English Wikipedia
    "fwe4":          dict(repo="HuggingFaceFW/fineweb-edu", pre=["data/CC-MAIN-2024"], rd="edu4", kind="web", lang="en", syn=False, lic="odc-by"),
    "fm4":           dict(repo="HuggingFaceTB/finemath", pre=["finemath-4plus/"], rd="text", kind="math_web", lang="en", syn=False, lic="odc-by"),
    "enwiki":        dict(repo="wikimedia/wikipedia", pre=["20231101.en/"], rd="wiki", kind="web", lang="en", syn=False, lic="cc-by-sa-3.0 / gfdl (share-alike)"),
}
# stable mix (token shares, renormalized over available sources); synthetic total is capped separately
# v3.2 (2026-10-29): raw GitHub code cut to Stack-Edu-filtered 3.5%; freed share to Nemotron code, FineWeb-Edu >=4,
# FineMath-4plus, English Wikipedia; math3 -> math4. Synthetic total stays under SYN_CAP.
MIX_STABLE = dict(fwe=.17, fwe4=.10, dclm=.17, enwiki=.03, fwe_zh=.075, zhwiki=.015, zh_cosmo=.01, code=.035, cc_code=.05,
                  synth_code=.055, code_concepts=.03, math3=.025, math4=.045, fm4=.02, mind=.02, math_tb=.02, cosmo=.035,
                  stem_sft=.04, rqa=.015, wiki=.015, infinibyte=.01, fact=.005, omr=.0)
# Stack-Edu classifiers (HuggingFaceTB) for raw code; files in other languages are dropped
STACK_EDU = {"Python": "python", "JavaScript": "javascript", "TypeScript": "typescript", "Java": "java", "C++": "cpp",
             "C": "c", "Go": "go", "GO": "go", "Rust": "rust"}
CODE_EDU_MIN = float(os.environ.get("KF_CODE_EDU_MIN", "2.5"))
SYN_CAP = 0.30
SID = {n: i for i, n in enumerate(SOURCES)}

# ---------------------------------------------------------------- per-document work (runs in pool workers)
TOK = re.compile(r"[㐀-䶿一-鿿豈-﫿]|[^\W_]+", re.UNICODE)
CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b")
IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
CNID = re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")
SECRET = re.compile(r"(?:hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|-----BEGIN (?:RSA |OPENSSH |EC |DSA |PGP )?PRIVATE KEY-----"
                    r"|sk-(?:proj-)?[A-Za-z0-9_-]{32,}|ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{60,}|xox[abpr]-[A-Za-z0-9-]{20,}"
                    r"|AIza[0-9A-Za-z_-]{35}|sk_live_[0-9a-zA-Z]{24,})")
MOJIBAKE = re.compile(r"(?:Ã[\x80-\xbf¡-¿]|â€[™œ\x9d“”˜¦]|Â[\xa0-\xbf]|ï¿½)")
EN_STOP = {"the", "be", "to", "of", "and", "that", "have", "with", "is", "in", "for", "it", "as", "on", "are", "this"}
NSFW_EN = re.compile(r"\b(?:porn\w*|xxx|nude|nudes|hentai|camgirl\w*|escort service\w*|sex cam\w*|blowjob\w*|milf|onlyfans)\b", re.I)
SPAM_ZH = re.compile(r"(?:博彩|赌场|六合彩|时时彩|百家乐|代孕|成人视频|色情|裸聊|开房|网赚|刷单|贷款秒批|私服|外围女|av女优)")
AUTOGEN = re.compile(r"(?i)(auto-?generated|do not edit|generated by|this file was generated|@generated)")
MINHASH_B, MINHASH_R = 14, 9
_rng = np.random.RandomState(20261028)
MH_A = (_rng.randint(1, 2**62, size=MINHASH_B * MINHASH_R, dtype=np.int64).astype(np.uint64) * np.uint64(2) + np.uint64(1))
MH_B = _rng.randint(0, 2**62, size=MINHASH_B * MINHASH_R, dtype=np.int64).astype(np.uint64)

G = {}


def code_edu_score(text, lang):
    """Stack-Edu educational score (0-5) of a code file; classifiers load lazily, one torch thread per worker."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if "graders" not in G:
        torch.set_num_threads(1); G["graders"] = {}
    key = STACK_EDU[lang]
    if key not in G["graders"]:
        mid = f"HuggingFaceTB/stack-edu-classifier-{key}"
        G["graders"][key] = (AutoTokenizer.from_pretrained(mid), AutoModelForSequenceClassification.from_pretrained(mid).eval())
    tok, m = G["graders"][key]
    with torch.no_grad():
        return m(**tok(text, truncation=True, max_length=256, return_tensors="pt")).logits.item()


def worker_init(bench_path):
    import tiktoken, warnings
    warnings.filterwarnings("ignore", category=SyntaxWarning)  # ast.parse of legacy code with invalid escapes
    G["enc"] = tiktoken.get_encoding("cl100k_base")
    G["bench"] = pickle.load(open(bench_path, "rb")) if bench_path and os.path.exists(bench_path) else {}


def frac_dup_lines(lines):
    return 1 - len(set(lines)) / len(lines) if lines else 0.0


def quality(text, kind):
    n = len(text)
    min_len = {"synth_short": 60, "code": 50, "wiki_zh": 100}.get(kind, 200)
    if n < min_len:
        return "short"
    if n > 400_000:
        return "oversize"
    if text.count("�") > 2 or text.count("�") / n > 1e-4 or "\x00" in text:
        return "encoding_replacement_char"
    if sum(1 for c in text if ord(c) < 32 and c not in "\n\r\t") / n > 1e-3:
        return "control_chars"
    if len(MOJIBAKE.findall(text)) > max(3, n / 2000):
        return "mojibake"
    if SECRET.search(text):
        return "credential_pattern"
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if kind in ("web", "web_zh", "wiki_zh", "code_web"):
        if len(lines) >= 5 and frac_dup_lines(lines) > {"code_web": 0.45, "wiki_zh": 0.50}.get(kind, 0.30):
            return "repeated_lines"
    elif kind in ("math_web",):
        if len(lines) >= 8 and frac_dup_lines(lines) > 0.50:
            return "repeated_lines"
    elif kind in ("synth", "synth_short"):
        if len(lines) >= 8 and frac_dup_lines(lines) > 0.60:
            return "repeated_lines"
    if kind == "web":
        words = text.split()
        if len(words) < 50:
            return "short"
        mwl = sum(len(w) for w in words) / len(words)
        if not 3 <= mwl <= 10:
            return "gopher_word_length"
        if sum(1 for w in words if any(ch.isalpha() for ch in w)) / len(words) < 0.80:
            return "gopher_alpha_words"
        if len({w.lower() for w in words} & EN_STOP) < 2:
            return "gopher_stopwords"
        if lines and sum(1 for l in lines if l[:1] in "•-*·") / len(lines) > 0.9:
            return "gopher_bullets"
        if lines and sum(1 for l in lines if l.endswith(("...", "…"))) / len(lines) > 0.3:
            return "gopher_ellipsis"
        top = collections.Counter(zip(words, words[1:])).most_common(1)
        if top and len(words) > 100 and top[0][1] * 2 / len(words) > 0.20:
            return "repeated_ngram"
        if len(NSFW_EN.findall(text)) >= 3:
            return "nsfw_terms"
    elif kind in ("web_zh", "wiki_zh"):
        body = re.sub(r"\s", "", text)
        if len(CJK.findall(body)) / max(1, len(body)) < 0.30:
            return "low_cjk_ratio"
        if len(SPAM_ZH.findall(text)) >= 2:
            return "spam_gambling_adult_terms"
        top = collections.Counter(body[i:i + 4] for i in range(0, len(body) - 4, 2)).most_common(1)
        if top and len(body) > 400 and top[0][1] * 8 / len(body) > 0.25:
            return "repeated_ngram"
    elif kind == "code":
        ls = text.split("\n")
        if max(len(l) for l in ls) > 1000 or sum(len(l) for l in ls) / len(ls) > 120:
            return "minified_or_long_lines"
        if AUTOGEN.search("\n".join(ls[:8])):
            return "autogenerated"
        if sum(c.isalpha() for c in text) / n < 0.25:
            return "low_alpha"
        if len(ls) >= 10 and frac_dup_lines([l.strip() for l in ls if l.strip()]) > 0.6:
            return "repeated_lines"
    elif kind in ("code_web", "math_web"):
        if sum(c.isalpha() for c in text) / n < 0.20:
            return "low_alpha"
    return None


def is_public_ip(ip):
    a = [int(x) for x in ip.split(".")]
    if a[0] in (0, 10, 127) or (a[0] == 172 and 16 <= a[1] <= 31) or (a[0] == 192 and a[1] == 168) or a[0] >= 224:
        return False
    return not (a == [255, 255, 255, 255] or a[:2] == [169, 254])


def redact(text, kind):
    c = collections.Counter()

    def em(m):
        c["email"] += 1; return "<EMAIL>"

    def ip(m):
        if is_public_ip(m.group(0)):
            c["ip"] += 1; return "<IP_ADDRESS>"
        return m.group(0)

    def cid(m):
        c["cn_id"] += 1; return "<ID_NUMBER>"

    text = EMAIL.sub(em, text)
    if kind in ("web", "web_zh", "wiki_zh", "math_web"):  # code/synthetic text is full of version strings that look like IPs
        text = IPV4.sub(ip, text)
    if CJK.search(text):
        text = CNID.sub(cid, text)
    return text, c


def minhash_bands(toks, cjk):
    k = 5
    if cjk:  # character shingles for Chinese
        s = "".join(toks)
        sh = {hash(s[i:i + k]) for i in range(max(1, len(s) - k + 1))}
    else:
        sh = {hash(" ".join(toks[i:i + k])) for i in range(max(1, len(toks) - k + 1))}
    if len(sh) > 40000:
        sh = set(random.Random(len(sh)).sample(sorted(sh), 40000))
    h = np.fromiter(sh, dtype=np.int64, count=len(sh)).astype(np.uint64)
    sig = ((h[:, None] * MH_A[None, :] + MH_B[None, :]) >> np.uint64(32)).min(0)  # multiply-shift universal hashing
    return np.array([hash(sig[i * MINHASH_R:(i + 1) * MINHASH_R].tobytes()) for i in range(MINHASH_B)], dtype=np.int64)


def develop(batch):
    """Process one batch of (source, text, extra) -> list of result dicts."""
    out = []
    enc, bench = G["enc"], G["bench"]
    for name, text, extra in batch:
        src = SOURCES[name]
        kind = src["kind"]
        r = dict(reason=None, red=None, py=None)
        if not isinstance(text, str) or not text.strip():
            r["reason"] = "missing_text"; out.append(r); continue
        text = text.replace("\r\n", "\n").lstrip("\ufeff").strip()
        if src["rd"] == "code":
            lic = (extra.get("license") or "").lower()
            if lic not in PERMISSIVE_CODE:
                r["reason"] = "license_not_permissive"; out.append(r); continue
            if extra.get("language") not in CODE_LANGS or (extra.get("size") or 0) > 100_000:
                r["reason"] = "code_language_or_size"; out.append(r); continue
        if src["rd"] == "lic_text":
            lic = (extra.get("license") or "").lower()
            if lic not in OK_SAMPLE_LICENSES:
                r["reason"] = "sample_license_" + (lic or "missing"); out.append(r); continue
        q = quality(text, kind)
        if q:
            r["reason"] = q; r["snip"] = text[:300]; out.append(r); continue
        if src["rd"] == "code" and extra.get("language") == "Python":
            try:
                ast.parse(text); r["py"] = True
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                r["py"] = False; r["reason"] = "python_syntax_error"; out.append(r); continue
        if src["rd"] == "code":
            lang = extra.get("language")
            if lang not in STACK_EDU:
                r["reason"] = "code_lang_no_grader"; out.append(r); continue
            if code_edu_score(text, lang) < CODE_EDU_MIN:
                r["reason"] = "stack_edu_low"; out.append(r); continue
        text, red = redact(text, kind)
        r["red"] = dict(red) if red else None
        toks = TOK.findall(unicodedata.normalize("NFKC", text).lower())
        # contamination = a long contiguous overlap with benchmark text (>= 20 words, or >= 30 CJK chars);
        # short shared phrases (quotes, set phrases, slogans) are counted as minor and kept
        cjk_frac = len(CJK.findall(text)) / max(1, len(text))
        need = 18 if cjk_frac > 0.2 else 8   # consecutive matching 13-gram windows
        hits, run, best, best_at, best_b = collections.Counter(), 0, 0, 0, None
        for i in range(len(toks) - 12):
            b = bench.get(hash(" ".join(toks[i:i + 13])))
            if b:
                hits[b] += 1; run += 1
                if run > best:
                    best, best_at, best_b = run, i, b
            else:
                run = 0
        if best >= need:
            r["reason"] = "benchmark_overlap"; r["bench"] = {best_b: 1}
            r["snip"] = " ".join(toks[best_at - best + 1: best_at + 13])[:300]; out.append(r); continue
        r["bench_minor"] = sum(hits.values()) > 0
        norm = " ".join(toks)
        r["sha"] = int.from_bytes(hashlib.sha256(norm.encode()).digest()[:8], "little", signed=True)
        r["bands"] = minhash_bands(toks, cjk_frac > 0.2)
        r["tok"] = np.asarray([enc.eot_token] + enc.encode_ordinary(text), dtype=np.uint32)
        r["zh"] = cjk_frac > 0.2
        r["snip"] = text[:400]
        if src["rd"] == "code":
            r["lang"] = extra.get("language")
            r["code_text"] = text if extra.get("language") in ("C", "C++") and len(text) < 20000 else None
        out.append(r)
    return out


# ---------------------------------------------------------------- source file streams (main process)
PIN = {}  # dataset revisions pinned by --pin (also used for the legacy v1 file lists)


def list_files(api, pin=None):
    out, cache = {}, {}
    for name, s in SOURCES.items():
        if s["repo"] not in cache:
            cache[s["repo"]] = sorted(api.list_repo_files(s["repo"], repo_type="dataset", revision=(pin or {}).get(s["repo"])))
        out[name] = [f for f in cache[s["repo"]] if f.endswith(".parquet") and any(f.startswith(p) for p in s["pre"])]
    return out


def legacy_consumed(files_by_source):
    """Files whose content already went into the v1 legacy shards (frames_stable / frames_decay): skip, never re-download."""
    consumed = collections.defaultdict(set)
    legacy_pre = {"fwe": "fineweb-edu-dedup/", "dclm": "filtered/", "code": "data/", "synth_code": "Synthetic-Code/", "cc_code": "data/",
                  "code_concepts": "Nemotron-Pretraining-Code-Concepts/", "math3": "3/", "math4": "4plus/", "mind": "4plus_MIND/",
                  "math_tb": "Nemotron-Pretraining-Math-Textbooks/", "omr": "data/", "cosmo": "cosmopedia-v2/", "stem_sft": "Nemotron-Pretraining-STEM-SFT/",
                  "rqa": "Nemotron-Pretraining-RQA/", "wiki": "Nemotron-Pretraining-Wiki-Rewrite/", "infinibyte": "Nemotron-Pretraining-InfiniByte-Reasoning/",
                  "fact": "Nemotron-Pretraining-Fact-Seeking/"}
    from huggingface_hub import HfApi
    api, rc = HfApi(), {}
    for mix, path, node in (("stable", f"{BASE}/frames_stable/state.json", 0), ("decay", f"{BASE}/frames_decay/state.json", 0)):
        if not os.path.exists(path):
            continue
        st = json.load(open(path))
        for name, (fi, _) in st["cursors"].items():
            if name not in SOURCES or name not in legacy_pre:  # v1-only source (e.g. mc) is not used by v3
                continue
            repo = SOURCES[name]["repo"]
            if repo not in rc:
                rc[repo] = sorted(api.list_repo_files(repo, repo_type="dataset", revision=PIN.get(repo)))
            fl = [f for f in rc[repo] if f.startswith(legacy_pre[name]) and f.endswith(".parquet")][:-1]
            random.Random(1234).shuffle(fl)
            if mix == "decay":
                fl = fl[::-1]
            fl = fl[node::2]
            consumed[name] |= set(fl[:fi + 1])
    return consumed


def cached_path(repo, f):
    snaps = [p for p in glob.glob(f"{CACHE}/datasets--{repo.replace('/', '--')}/snapshots/*/{f}") if os.path.exists(p)]
    return snaps[0] if snaps else None  # os.path.exists follows the symlink: identical files share a blob that may be gone


class Stream:
    """Ordered parquet files of one source (cached first), one-epoch, with download prefetch and bounded in-flight batches."""

    def __init__(s, name, files, pool, cursor, revision):
        s.name, s.files, s.pool, s.rev = name, files, pool, revision
        s.fi, s.row = cursor
        s.inflight = collections.deque()
        s.ready = collections.deque()
        s.exhausted = False
        s.rows_iter = None
        s.dl_next = None
        s.files_done = []
        s.delete_raw = True
        s.warm = None

    def _get(s, i):
        from huggingface_hub import hf_hub_download
        repo = SOURCES[s.name]["repo"]
        p = cached_path(repo, s.files[i])
        if p:
            return p, True
        for attempt in range(12):
            try:
                return hf_hub_download(repo, s.files[i], repo_type="dataset", cache_dir=CACHE, revision=s.rev), False
            except Exception as e:
                print(f"[{s.name}] download retry {attempt}: {type(e).__name__}", flush=True); time.sleep(15 * (attempt + 1))
        raise RuntimeError(f"download failed: {s.name} {s.files[i]}")

    def _prefetch(s, i):
        if i >= len(s.files):
            s.dl_next = None; return
        box = {}
        th = threading.Thread(target=lambda: box.setdefault("r", s._get(i)), daemon=True); th.start()
        s.dl_next = (i, th, box)

    def _rows(s):
        rd = SOURCES[s.name]["rd"]
        while s.fi < len(s.files):
            if s.dl_next is None or s.dl_next[0] != s.fi:
                s._prefetch(s.fi)
            i, th, box = s.dl_next
            th.join()
            path, was_cached = box["r"]
            if not os.path.exists(path):  # shared blob removed after the prefetch: fetch again
                path, was_cached = s._get(s.fi)
            s._prefetch(s.fi + 1)
            cols = {"text": ["text"], "wiki": ["title", "text"], "code": ["code", "language", "license", "size", "path"],
                    "lic_text": ["text", "license"], "omr": ["problem", "generated_solution", "inference_mode"],
                    "edu4": ["text", "int_score"]}[rd]
            pf = pq.ParquetFile(path)
            row = 0
            for b in pf.iter_batches(batch_size=1024, columns=cols):
                d = b.to_pydict()
                n = len(d[cols[0]])
                for j in range(n):
                    if row < s.row:
                        row += 1; continue
                    if rd == "text":
                        t, ex = d["text"][j], {}
                    elif rd == "wiki":
                        t, ex = (d["title"][j] or "") + "\n\n" + (d["text"][j] or ""), {}
                    elif rd == "code":
                        t, ex = d["code"][j], {"language": d["language"][j], "license": d["license"][j], "size": d["size"][j]}
                    elif rd == "lic_text":
                        t, ex = d["text"][j], {"license": d["license"][j]}
                    elif rd == "edu4":
                        if (d["int_score"][j] or 0) < 4:
                            row += 1; s.row = row; continue
                        t, ex = d["text"][j], {}
                    else:
                        if d["inference_mode"][j] != "cot":
                            row += 1; s.row = row; continue
                        t, ex = f"Problem: {d['problem'][j]}\n\nSolution: {d['generated_solution'][j]}", {}
                    row += 1; s.row = row
                    yield t, ex
            s.files_done.append(dict(file=s.files[s.fi], revision=s.rev, rows=row, from_cache=was_cached))
            if s.delete_raw:
                try:
                    os.remove(os.path.realpath(path))  # raw parquet fully processed; keeps disk bounded
                except OSError:
                    pass
            s.fi, s.row = s.fi + 1, 0
        s.exhausted = True

    def pump(s, max_inflight, batch=256):
        if s.rows_iter is None:
            s.rows_iter = s._rows()
        while len(s.inflight) < max_inflight and not s.exhausted:
            items = []
            for t, ex in s.rows_iter:
                items.append((s.name, t, ex))
                if len(items) >= batch:
                    break
            if not items:
                break
            s.inflight.append(s.pool.apply_async(develop, (items,)))
        while s.inflight and s.inflight[0].ready():
            s.ready.extend(s.inflight.popleft().get())

    def results(s, max_inflight):
        """Yield processed docs, keeping the pipeline full; ends when the source is exhausted."""
        while True:
            s.pump(max_inflight)
            while s.ready:
                yield s.ready.popleft()
            if s.exhausted and not s.inflight:
                return
            if s.inflight:
                if s.warm and not s.inflight[0].ready():
                    s.warm(s)
                s.ready.extend(s.inflight.popleft().get())


# ---------------------------------------------------------------- dedup + bookkeeping
class Dedup:
    def __init__(s):
        s.exact = set()
        s.bands = [set() for _ in range(MINHASH_B)]

    def check_add(s, sha, bands):
        if sha in s.exact:
            return "exact_duplicate"
        if any(int(k) in s.bands[i] for i, k in enumerate(bands)):
            s.exact.add(sha)
            return "near_duplicate"
        s.exact.add(sha)
        for i, k in enumerate(bands):
            s.bands[i].add(int(k))
        return None

    def load_dir(s, d):
        for f in sorted(glob.glob(f"{d}/*.npz")):
            z = np.load(f)
            s.exact.update(z["sha"].tolist())
            for i in range(MINHASH_B):
                s.bands[i].update(z["bands"][:, i].tolist())


def new_stats():
    return dict(examined=0, kept=0, train_docs=0, val_docs=0, train_tokens=0, val_tokens=0, zh_tokens=0,
                reasons=collections.Counter(), redactions=collections.Counter(), bench=collections.Counter(),
                py_pass=0, py_fail=0, code_langs=collections.Counter())


def account(st, r, verdict):
    st["examined"] += 1
    if r.get("py") is True:
        st["py_pass"] += 1
    elif r.get("py") is False:
        st["py_fail"] += 1
    for k, v in (r.get("red") or {}).items():
        st["redactions"][k] += v
    if r.get("bench"):
        for k, v in r["bench"].items():
            st["bench"][k] += 1
    if r.get("bench_minor"):
        st["redactions"]["kept_with_minor_benchmark_phrase"] += 1
    if verdict:
        st["reasons"][verdict] += 1


def to_jsonable(o):
    if isinstance(o, collections.Counter):
        return dict(o.most_common())
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def write_report(out, stats, extra, title):
    tot_ex = sum(s["examined"] for s in stats.values())
    tot_kept = sum(s["kept"] for s in stats.values())
    tok = sum(s["train_tokens"] for s in stats.values())
    syn_tok = sum(s["train_tokens"] for n, s in stats.items() if SOURCES[n]["syn"])
    zh_tok = sum(s["zh_tokens"] for s in stats.values())
    dup = sum(s["reasons"].get("exact_duplicate", 0) + s["reasons"].get("near_duplicate", 0) for s in stats.values())
    contam = sum(s["reasons"].get("benchmark_overlap", 0) for s in stats.values())
    summary = dict(examined=tot_ex, kept=tot_kept, retention=round(tot_kept / max(1, tot_ex), 4), train_tokens=tok,
                   synthetic_token_share=round(syn_tok / max(1, tok), 4), zh_token_share=round(zh_tok / max(1, tok), 4),
                   dedup_removed=dup, dedup_rate_of_quality_passed=round(dup / max(1, dup + tot_kept), 4), benchmark_overlap_removed=contam)
    rep = dict(title=title, updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), training_ready=False, summary=summary,
               sources={n: dict(**to_jsonable(s), retention=round(s["kept"] / max(1, s["examined"]), 4), token_share=round(s["train_tokens"] / max(1, tok), 4),
                                synthetic=SOURCES[n]["syn"], lang=SOURCES[n]["lang"], repo=SOURCES[n]["repo"], license=SOURCES[n]["lic"]) for n, s in stats.items()},
               **extra)
    with open(f"{out}/storyboard.json.tmp", "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    os.replace(f"{out}/storyboard.json.tmp", f"{out}/storyboard.json")
    L = [f"# {title}", "", f"Updated {rep['updated_utc']} · training_ready = **false** (pending human review)", "",
         f"- Examined {tot_ex:,} docs, kept {tot_kept:,} ({100*summary['retention']:.1f}%), train tokens {tok/1e6:,.1f}M",
         f"- Synthetic token share {100*summary['synthetic_token_share']:.1f}% (cap {100*SYN_CAP:.0f}%), Chinese token share {100*summary['zh_token_share']:.1f}%",
         f"- Duplicates removed {dup:,} ({100*summary['dedup_rate_of_quality_passed']:.1f}% of quality-passed), benchmark-overlap removed {contam:,}", "",
         "| source | syn | examined | kept | retention | train tok (M) | share | top drop reasons | bench hits |", "|---|---|---|---|---|---|---|---|---|"]
    for n, s in stats.items():
        top = ", ".join(f"{k} {v}" for k, v in s["reasons"].most_common(3))
        bh = ", ".join(f"{k} {v}" for k, v in s["bench"].most_common(3))
        L.append(f"| {n} | {'Y' if SOURCES[n]['syn'] else ''} | {s['examined']:,} | {s['kept']:,} | {100*s['kept']/max(1,s['examined']):.1f}% | "
                 f"{s['train_tokens']/1e6:.1f} | {100*s['train_tokens']/max(1,tok):.1f}% | {top} | {bh} |")
    open(f"{out}/quality_report.md", "w").write("\n".join(L) + "\n")
    return summary


# ---------------------------------------------------------------- modes
def setup(a):
    from huggingface_hub import HfApi
    api = HfApi()
    # --pin: list files at the dataset revisions another node's build used, so node partitions stay disjoint and identical
    pin = json.load(open(a.pin))["revisions"] if a.pin else None
    PIN.update(pin or {})
    files = list_files(api, pin)
    consumed = legacy_consumed(files)
    revs = dict(pin) if pin else {}
    order = {}
    for name, fl in files.items():
        s = SOURCES[name]
        if s["repo"] not in revs:
            revs[s["repo"]] = api.dataset_info(s["repo"]).sha
        fl = [f for f in fl if f not in consumed[name]]
        if name == "fwe_zh":  # top quality bucket first
            rng = random.Random(4321); top = [f for f in fl if f.startswith("4_5/")]; rest = [f for f in fl if not f.startswith("4_5/")]
            rng.shuffle(top); rng.shuffle(rest); fl = top + rest
        else:
            random.Random(4321).shuffle(fl)
        fl = fl[a.node_rank::a.n_nodes]
        cached = [f for f in fl if cached_path(s["repo"], f)]
        order[name] = cached + [f for f in fl if f not in set(cached)]
    return order, revs, {n: len(v) for n, v in consumed.items()}


def shutdown(pool):
    for p in list(getattr(pool, "_pool", [])):  # Pool.terminate() can hang with in-flight async tasks
        try:
            p.kill()
        except Exception:
            pass
    sys.stdout.flush()
    os._exit(0)


def run_audit(a):
    order, revs, n_consumed = setup(a)
    os.makedirs(a.out, exist_ok=True)
    pool = Pool(a.procs, initializer=worker_init, initargs=(a.bench,))
    dd = Dedup()
    stats = {n: new_stats() for n in SOURCES}
    samples = collections.defaultdict(lambda: collections.defaultdict(list))
    c_snips = collections.defaultdict(list)
    for name in SOURCES:
        st = stats[name]
        s = Stream(name, order[name], pool, (0, 0), revs[SOURCES[name]["repo"]])
        s.delete_raw = False  # audit must not discard raw files the scale run will read again
        t0 = time.time()
        for r in s.results(a.procs * 2):
            if st["examined"] >= a.docs:
                break
            verdict = r["reason"]
            if verdict is None:
                verdict = dd.check_add(r["sha"], r["bands"])
            account(st, r, verdict)
            if verdict:
                if len(samples[name][verdict]) < 3 and r.get("snip"):
                    samples[name][verdict].append(r["snip"][:300] if verdict != "benchmark_overlap" else f"[{','.join(r['bench'])}] {r['snip']}")
                continue
            st["kept"] += 1; st["train_docs"] += 1; st["train_tokens"] += len(r["tok"])
            st["zh_tokens"] += len(r["tok"]) if r["zh"] else 0
            if r.get("lang"):
                st["code_langs"][r["lang"]] += 1
                if r.get("code_text") and len(c_snips[r["lang"]]) < 40:
                    c_snips[r["lang"]].append(r["code_text"])
            if len(samples[name]["kept"]) < 4 and random.random() < 0.05:
                samples[name]["kept"].append(r["snip"])
        for x in s.inflight:  # drain abandoned batches
            x.wait()
        st["files"] = s.files_done + ([dict(file=s.files[s.fi], partial_rows=s.row)] if s.fi < len(s.files) else [])
        st["seconds"] = round(time.time() - t0, 1)
        print(f"AUDIT {name}: examined {st['examined']} kept {st['kept']} tokens {st['train_tokens']} reasons {dict(st['reasons'].most_common(6))} ({st['seconds']}s)", flush=True)
        write_report(a.out, stats, dict(mode="audit", docs_per_source=a.docs, legacy_v1_files_skipped=n_consumed, revisions=revs), "Keyframe darkroom v3 — storyboard audit")
    # gcc syntax spot-check of C / C++ samples
    syntax = {}
    for lang, flag in (("C", ["gcc", "-fsyntax-only", "-x", "c", "-w"]), ("C++", ["g++", "-fsyntax-only", "-x", "c++", "-std=c++17", "-w"])):
        ok = n = 0
        for code in c_snips.get(lang, []):
            import subprocess
            p = subprocess.run(flag + ["-"], input=code.encode(), capture_output=True, timeout=30)
            n += 1; ok += p.returncode == 0
        syntax[lang] = dict(checked=n, compiles_standalone=ok, note="standalone -fsyntax-only; missing project headers count as failures")
    summary = write_report(a.out, stats, dict(mode="audit", docs_per_source=a.docs, legacy_v1_files_skipped=n_consumed, revisions=revs, code_syntax_spotcheck=syntax),
                           "Keyframe darkroom v3 — storyboard audit")
    json.dump({n: {k: v for k, v in d.items()} for n, d in samples.items()}, open(f"{a.out}/storyboard_samples.json", "w"), ensure_ascii=False, indent=1)
    print("AUDIT_COMPLETE", json.dumps(summary), flush=True)
    shutdown(pool)


def run_scale(a):
    order, revs, n_consumed = setup(a)
    os.makedirs(f"{a.out}/shards", exist_ok=True); os.makedirs(f"{a.out}/dedup", exist_ok=True); os.makedirs(f"{a.out}/val", exist_ok=True)
    st_path = f"{a.out}/state.json"
    state = json.load(open(st_path)) if os.path.exists(st_path) else dict(next_shard=0, cursors={}, val_tokens={}, exhausted=[])
    if not os.path.exists(st_path) and a.resume_from:
        # continue another build's file partition exactly where it stopped (its frozen orders + cursors): disjoint from
        # everything that build consumed; its val caps carry over so no second validation set is drawn
        prev = json.load(open(a.resume_from))
        state = dict(next_shard=0, cursors=prev["cursors"], val_tokens=prev["val_tokens"], exhausted=prev["exhausted"],
                     orders=prev["orders"], resumed_from=a.resume_from)
        print(f"resuming partition of {a.resume_from}", flush=True)
    stats = {n: new_stats() for n in SOURCES}
    if os.path.exists(f"{a.out}/stats.pkl"):
        stats = pickle.load(open(f"{a.out}/stats.pkl", "rb"))
        for n in SOURCES:
            stats.setdefault(n, new_stats())
    dd = Dedup(); dd.load_dir(f"{a.out}/dedup")
    if a.seed_dedup:  # other node's train+val keys: global dedup across node partitions, and its val stays unseen here
        for d in a.seed_dedup.split(","):
            n0 = len(dd.exact); dd.load_dir(d); print(f"seed dedup: {len(dd.exact) - n0} keys from {d}", flush=True)
    pool = Pool(a.procs, initializer=worker_init, initargs=(a.bench,))
    # per-source orders are frozen in state on first run so resumes see the same file sequence
    if "orders" not in state:
        state["orders"] = order
    for n in SOURCES:  # sources added after this build started: this node's partition of them
        if n not in state["orders"]:
            state["orders"][n] = order[n]; print(f"new source {n}: {len(order[n])} files", flush=True)
    streams = {n: Stream(n, state["orders"][n], pool, tuple(state["cursors"].get(n, (0, 0))), revs[SOURCES[n]["repo"]]) for n in SOURCES}
    for st_ in streams.values():
        st_.delete_raw = not a.keep_raw
    def warm(cur):  # keep every source's pipeline primed while one source's quota is being filled
        for st_ in streams.values():
            if st_ is not cur and len(st_.ready) < 4096:
                st_.pump(4)
    for st_ in streams.values():
        st_.warm = warm
    iters = {n: streams[n].results(max(8, a.procs // 3)) for n in SOURCES}
    val_tok = collections.Counter(state["val_tokens"])
    exhausted = set(state["exhausted"])

    def weights():
        w = {n: v for n, v in MIX_STABLE.items() if v > 0 and n not in exhausted}
        tot = sum(w.values())
        w = {n: v / tot for n, v in w.items()}
        syn = sum(v for n, v in w.items() if SOURCES[n]["syn"])
        if syn > SYN_CAP:  # scale synthetic down, natural up
            f_syn, f_nat = SYN_CAP / syn, (1 - SYN_CAP) / (1 - syn)
            w = {n: v * (f_syn if SOURCES[n]["syn"] else f_nat) for n, v in w.items()}
        return w

    while True:
        used = sum(os.path.getsize(f) for f in glob.glob(f"{a.out}/shards/*.bin"))
        if used >= a.budget_gb * 1e9 or shutil.disk_usage(a.out).free < a.reserve_gb * 1e9:
            write_report(a.out, stats, dict(mode="scale", budget_gb=a.budget_gb, status="budget_reached", shards=state["next_shard"], revisions=revs,
                                            legacy_v1_files_skipped=n_consumed, exhausted=sorted(exhausted)), "Keyframe darkroom v3 — reel build")
            print(f"BUDGET_REACHED shards={state['next_shard']} used={used/1e9:.1f}GB", flush=True)
            break
        i = state["next_shard"]
        t0 = time.time()
        w = weights()
        docs, shard_stats, keys_sha, keys_b = [], collections.Counter(), [], []
        for name, wt in w.items():
            quota = int(wt * a.shard_tokens)
            got = 0
            st = stats[name]
            while got < quota:
                if True:
                    try:
                        r = next(iters[name])
                    except StopIteration:
                        exhausted.add(name)
                        print(f"[{name}] exhausted after one epoch; its share is redistributed", flush=True)
                        break
                    verdict = r["reason"] or dd.check_add(r["sha"], r["bands"])
                    account(st, r, verdict)
                    if verdict:
                        continue
                    st["kept"] += 1
                    # validation: 0.5% by content hash, capped per source; always disjoint from train and dedup-protected
                    if (r["sha"] % 1000) < 5 and val_tok[name] < a.val_tokens_per_source:
                        with open(f"{a.out}/val/{name}.bin", "ab") as f:
                            r["tok"].tofile(f)
                        val_tok[name] += len(r["tok"]); st["val_docs"] += 1; st["val_tokens"] += len(r["tok"])
                        keys_sha.append(r["sha"]); keys_b.append(r["bands"])
                        continue
                if r.get("lang"):
                    st["code_langs"][r["lang"]] += 1
                docs.append((SID[name], r["tok"])); keys_sha.append(r["sha"]); keys_b.append(r["bands"])
                got += len(r["tok"]); st["train_docs"] += 1; st["train_tokens"] += len(r["tok"])
                st["zh_tokens"] += len(r["tok"]) if r["zh"] else 0
                shard_stats[name] += len(r["tok"])
        if not docs:
            print("all sources exhausted", flush=True); break
        random.Random(i).shuffle(docs)
        lens = np.array([len(t) for _, t in docs], dtype=np.uint64)
        offs = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.uint64)
        base = f"{a.out}/shards/reel_{i:05d}"
        np.concatenate([t for _, t in docs]).tofile(base + ".bin.tmp")
        np.savez(base + ".idx.npz", offset=offs, length=lens.astype(np.uint32), source=np.array([s for s, _ in docs], dtype=np.uint8))
        np.savez(f"{a.out}/dedup/keys_{i:05d}.npz", sha=np.array(keys_sha, dtype=np.int64), bands=np.stack(keys_b).astype(np.int64))
        os.rename(base + ".bin.tmp", base + ".bin")
        tok = int(lens.sum())
        syn = sum(v for n, v in shard_stats.items() if SOURCES[n]["syn"])
        man = dict(shard=i, file=os.path.basename(base) + ".bin", tokens=tok, docs=len(docs), seconds=round(time.time() - t0, 1),
                   synthetic_share=round(syn / max(1, tok), 4), tokens_by_source=dict(shard_stats), source_ids=SID,
                   created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with open(f"{a.out}/manifest.jsonl", "a") as f:
            f.write(json.dumps(man) + "\n")
        state["next_shard"] = i + 1
        state["cursors"] = {n: [streams[n].fi, streams[n].row] for n in SOURCES}
        state["val_tokens"] = dict(val_tok); state["exhausted"] = sorted(exhausted)
        for n in SOURCES:
            stats[n]["files"] = stats[n].get("files", []) + streams[n].files_done
            streams[n].files_done = []
        json.dump(state, open(st_path + ".tmp", "w")); os.replace(st_path + ".tmp", st_path)
        pickle.dump(stats, open(f"{a.out}/stats.pkl.tmp", "wb")); os.replace(f"{a.out}/stats.pkl.tmp", f"{a.out}/stats.pkl")
        summ = write_report(a.out, stats, dict(mode="scale", budget_gb=a.budget_gb, status="running", shards=i + 1, revisions=revs,
                                               legacy_v1_files_skipped=n_consumed, exhausted=sorted(exhausted)), "Keyframe darkroom v3 — reel build")
        print(f"REEL {i}: {tok/1e6:.0f}M tokens, {len(docs)} docs, synthetic {100*man['synthetic_share']:.1f}%, {man['seconds']}s | "
              f"total kept {summ['kept']} retention {summ['retention']} dedup {summ['dedup_rate_of_quality_passed']}", flush=True)
    shutdown(pool)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["audit", "scale"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", default=f"{BASE}/video_model_data_v3/benchmark_ngrams.pkl")
    ap.add_argument("--docs", type=int, default=4000)
    ap.add_argument("--procs", type=int, default=96)
    ap.add_argument("--node_rank", type=int, default=0)
    ap.add_argument("--n_nodes", type=int, default=2)
    ap.add_argument("--shard_tokens", type=int, default=250_000_000)
    ap.add_argument("--budget_gb", type=float, default=100)
    ap.add_argument("--reserve_gb", type=float, default=60)
    ap.add_argument("--val_tokens_per_source", type=int, default=2_000_000)
    ap.add_argument("--keep_raw", action="store_true")
    ap.add_argument("--seed_dedup", default="")   # comma-separated dedup key dirs of other nodes' builds (dedup/keys_*.npz)
    ap.add_argument("--resume_from", default="")  # state.json of a finished build: continue its partition after its cursors
    ap.add_argument("--pin", default="")          # storyboard.json of another node's build: reuse its dataset revisions
    a = ap.parse_args()
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` dumps stacks to the log (no ptrace in containers)
    if not os.path.exists(a.bench):
        sys.exit(f"benchmark index missing: {a.bench} (run benchmark_lens.py first)")
    run_audit(a) if a.mode == "audit" else run_scale(a)
