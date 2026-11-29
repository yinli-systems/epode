"""Adapter: competitive-programming problems with ACCEPTED solutions -> norm/code/qa_<source>/ .
sources: code_contests (deepmind, train only), taco (BAAI, ALL/train), apps (codeparrot, train.jsonl), codeforces (open-r1/codeforces train statements + open-r1/codeforces-submissions verdict OK).
One record per problem: text = statement + up to 3 accepted solutions (shortest distinct, language-diverse, python2 excluded); meta keeps every field (all <=5 solutions, public tests, origin, difficulty).
Problems matching benchmark TEST splits (work/code/bench_fp.json: statement fingerprint, Codeforces contest/index) are dropped and counted.
usage: adapt_qa_competitive.py SOURCE"""
import os, sys, json, re, hashlib, collections
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, HfApi
from normlib import ShardWriter
from fp_util import stmt_fp
FP = json.load(open("/opt/pretrain_next/data500b/work/code/bench_fp.json")); FPS = set(FP["stmt"]); CFB = set(FP["cf"])
RAW = "/opt/pretrain_next/data500b/raw/code/qa"
NOPY2 = True
FENCE = {"python3": "python", "cpp": "cpp", "java": "java", "python": "python", "c": "c", "rust": "rust", "go": "go", "csharp": "csharp", "kotlin": "kotlin", "javascript": "javascript", "pypy3": "python", "ruby": "ruby", "scala": "scala", "haskell": "haskell", "php": "php"}
LABEL = {"python3": "Python 3", "cpp": "C++", "java": "Java", "c": "C", "rust": "Rust", "go": "Go", "csharp": "C#", "kotlin": "Kotlin", "javascript": "JavaScript", "ruby": "Ruby", "scala": "Scala", "haskell": "Haskell", "php": "PHP"}
CFLANG = lambda s: ("python3" if re.match(r"(PyPy 3|Python 3)", s) else "cpp" if re.match(r"(GNU C\+\+|Clang\+\+|MS C\+\+)", s) else "java" if s.startswith("Java") else "rust" if s.startswith("Rust") else "go" if s == "Go" else "kotlin" if s.startswith("Kotlin") else "csharp" if re.match(r"(Mono C#|\.NET|C#)", s) else None)

def pick(sols, k=5):
    """sols: [(lang, code)] -> up to k distinct shortest, round-robin over languages (shortest per language first)"""
    seen, by = set(), collections.defaultdict(list)
    for lang, code in sols:
        code = code.replace("\r\n", "\n").strip("\n") + "\n"
        key = re.sub(r"\s+", "", code)
        if key in seen or len(code) < 20 or len(code) > 20000 or max(map(len, code.split("\n"))) > 400: continue
        seen.add(key); by[lang].append(code)
    # anti-golf: sort by length, drop the shortest quartile when >=8 distinct candidates (code-golf / one-liner style), drop lines with >=3 ';' separators
    for l in list(by):
        v = sorted((c for c in by[l] if not any(line.count(";") >= 3 for line in c.split("\n"))), key=len)
        if len(v) >= 8: v = v[len(v) // 4:]
        elif len(v) >= 4: v = v[1:]
        if v: by[l] = v
        else: del by[l]
    out = []; i = 0
    while len(out) < k and any(len(v) > i for v in by.values()):
        for l in sorted(by, key=lambda l: len(by[l][0])):
            if len(by[l]) > i and len(out) < k: out.append((l, by[l][i]))
        i += 1
    return out

def render(title, statement, sols, n_text=2):
    parts = [f"# {title}\n\n" if title else "", statement.strip(), "\n"]
    for l, code in sols[:n_text]:
        parts.append(f"\n## Solution ({LABEL.get(l, l)})\n\n```{FENCE.get(l, l)}\n{code}```\n")
    return "".join(parts)

def tests_of(io, k=8, cap=3000):
    """io pairs -> [{"input": str, "output": str}]; non-string (call-based: args list / return value) are stored as JSON text"""
    out = []
    for i, o in io:
        if not isinstance(i, str) or not isinstance(o, str):
            try: i, o = json.dumps(i), json.dumps(o)
            except Exception: continue
        if len(i) <= cap and len(o) <= cap: out.append({"input": i, "output": o})
        if len(out) >= k: break
    return out

def emit(w, st, pid, title, statement, sols, meta):
    if len(statement.strip()) < 100: st["short_stmt"] += 1; return
    if stmt_fp(statement) in FPS: st["bench_stmt"] += 1; return
    if meta.get("cf_id") and meta["cf_id"] in CFB: st["bench_cf"] += 1; return
    sels = pick(sols)
    if not sels: st["no_solution"] += 1; return
    meta = dict(meta, kind="problem_solution", solutions=[{"lang": l, "code": c} for l, c in sels], n_solutions_available=len(sols))
    w.add(render(title, statement, sels), "en", orig_id=pid, meta=meta)

def iter_pq(path, cols=None):
    f = pq.ParquetFile(path)
    for i in range(f.metadata.num_row_groups):
        yield from f.read_row_group(i, columns=cols).to_pylist()

def mk(source, lic, repo, cfg, sel):
    d = f"/opt/pretrain_next/data500b/norm/code/qa_{source}"
    return d, lambda tag: ShardWriter(d, "qa_" + source, "code", lic, repo, cfg, "", sel, tag)

def run_code_contests():
    out, mkw = mk("code_contests", "cc-by-4.0", "deepmind/code_contests", "train", "train split only; correct `solutions` (python3/c++/java; python2 dropped); <=5 shortest distinct; bench-fp drops")
    api = HfApi(); files = [f for f in api.list_repo_files("deepmind/code_contests", repo_type="dataset") if f.startswith("data/train")]
    LN = {2: "cpp", 3: "python3", 4: "java", 1: "python2"}
    for fn in files:
        tag = os.path.basename(fn)[:14]
        if ShardWriter.is_done(out, tag): continue
        p = hf_hub_download("deepmind/code_contests", fn, repo_type="dataset", local_dir=RAW); w = mkw(tag); st = collections.Counter()
        for r in iter_pq(p, ["name", "description", "public_tests", "solutions", "source", "difficulty", "cf_contest_id", "cf_index", "cf_rating", "cf_tags", "is_description_translated", "private_tests", "generated_tests"]):
            if r["is_description_translated"]: st["translated"] += 1; continue
            sols = [(LN.get(l), c) for l, c in zip(r["solutions"]["language"], r["solutions"]["solution"]) if LN.get(l) and LN.get(l) != "python2"]
            pt = r["public_tests"]; cf = f'{r["cf_contest_id"]}/{r["cf_index"]}' if r["cf_contest_id"] else None
            emit(w, st, hashlib.sha1(r["name"].encode()).hexdigest()[:16], r["name"], r["description"], sols,
                 dict(origin="code_contests", name=r["name"], source_id=r["source"], difficulty=r["difficulty"], cf_id=cf, cf_rating=r["cf_rating"], cf_tags=list(r["cf_tags"] or []),
                      tests=tests_of(list(zip(pt["input"], pt["output"])) + list(zip(r["private_tests"]["input"], r["private_tests"]["output"])) + list(zip(r["generated_tests"]["input"][:6], r["generated_tests"]["output"][:6])))))
        w.reject(sum(st.values())); w.close(); os.remove(p); print("done", tag, w.stats["docs"], dict(st), flush=True)

def run_taco():
    out, mkw = mk("taco", "apache-2.0", "BAAI/TACO", "ALL/train", "train split only; accepted `solutions`; <=5 shortest distinct python3 (code is python); bench-fp drops")
    api = HfApi(); files = [f for f in api.list_repo_files("BAAI/TACO", repo_type="dataset") if f.startswith("ALL/train")]
    for fn in files:
        tag = os.path.basename(fn)[:20]
        if ShardWriter.is_done(out, tag): continue
        p = hf_hub_download("BAAI/TACO", fn, repo_type="dataset", local_dir=RAW); w = mkw(tag); st = collections.Counter()
        for r in iter_pq(p, ["question", "solutions", "starter_code", "input_output", "difficulty", "raw_tags", "tags", "name", "source", "url", "date"]):
            try: sols = [("python3", c) for c in json.loads(r["solutions"] or "[]")]
            except Exception: st["bad_solutions_json"] += 1; continue
            m = re.search(r"codeforces\.com/(?:problemset/problem|contest)/(\d+)/(?:problem/)?(\w+)", r["url"] or ""); cf = f"{m.group(1)}/{m.group(2)}" if m else None
            io = []
            try:
                j = json.loads(r["input_output"] or "{}"); io = list(zip(j.get("inputs", []), j.get("outputs", [])))
                fn_name = j.get("fn_name")
            except Exception: fn_name = None
            stmt = r["question"] + (f"\n\nStarter code:\n```python\n{r['starter_code'].strip()}\n```" if (r["starter_code"] or "").strip() else "")
            emit(w, st, hashlib.sha1((r["question"] or "").encode()).hexdigest()[:16], "", stmt, sols,
                 dict(origin="taco:" + str(r["source"]), difficulty=r["difficulty"], tags=r["tags"], raw_tags=r["raw_tags"], url=r["url"], cf_id=cf, fn_name=fn_name, tests=tests_of(io)))
        w.reject(sum(st.values())); w.close(); os.remove(p); print("done", tag, w.stats["docs"], dict(st), flush=True)

def run_apps():
    out, mkw = mk("apps", "mit", "codeparrot/apps", "train.jsonl", "train.jsonl only (APPS train); `solutions` (human, python3); <=5 shortest distinct; bench-fp drops")
    tag = "train"
    if ShardWriter.is_done(out, tag): return
    p = hf_hub_download("codeparrot/apps", "train.jsonl", repo_type="dataset", local_dir=RAW); w = mkw(tag); st = collections.Counter()
    for l in open(p):
        r = json.loads(l)
        try: sols = [("python3", c) for c in json.loads(r["solutions"] or "[]")]
        except Exception: st["bad_solutions_json"] += 1; continue
        m = re.search(r"codeforces\.com/(?:problemset/problem|contest)/(\d+)/(?:problem/)?(\w+)", r.get("url") or ""); cf = f"{m.group(1)}/{m.group(2)}" if m else None
        io = []; fn_name = None
        try:
            j = json.loads(r["input_output"] or "{}"); fn_name = j.get("fn_name"); io = list(zip(j.get("inputs", []), j.get("outputs", [])))
        except Exception: pass
        stmt = r["question"] + (f"\n\nStarter code:\n```python\n{r['starter_code'].strip()}\n```" if (r.get("starter_code") or "").strip() else "")
        emit(w, st, "p" + str(r["id"]), "", stmt, sols, dict(origin="apps", difficulty=r["difficulty"], url=r.get("url"), cf_id=cf, fn_name=fn_name, apps_problem_id=r["id"], tests=tests_of(io)))
    w.reject(sum(st.values())); w.close(); os.remove(p); print("done apps", w.stats["docs"], dict(st), flush=True)

def run_codeforces():
    """statements from open-r1/codeforces train (test split = recent contests: dropped by cf id), accepted (verdict OK, TESTS) submissions from codeforces-submissions"""
    out, mkw = mk("codeforces", "cc-by-4.0", "open-r1/codeforces + open-r1/codeforces-submissions", "default", "problem statements (train split, not in bench cf ids) + <=5 shortest distinct verdict=OK solutions in python3/c++/java/rust/go/kotlin/c#")
    api = HfApi(); stm = {}
    for fn in [f for f in api.list_repo_files("open-r1/codeforces", repo_type="dataset") if f.startswith("data/train")]:
        from huggingface_hub import HfFileSystem
        p = HfFileSystem().open(f"datasets/open-r1/codeforces/{fn}", "rb")   # range reads: only the needed column chunks are fetched (the files are mostly test data)
        for r in iter_pq(p, ["id", "title", "description", "input_format", "output_format", "note", "examples", "rating", "tags", "contest_start_year", "interaction_format"]):
            if r["interaction_format"]: continue
            if not r["description"]: continue
            s = r["description"].strip()
            if r["input_format"]: s += "\n\nInput\n\n" + r["input_format"].strip()
            if r["output_format"]: s += "\n\nOutput\n\n" + r["output_format"].strip()
            for i, ex in enumerate(r["examples"] or [], 1): s += f"\n\nExample {i}\n\nInput:\n{ex['input'].rstrip()}\n\nOutput:\n{ex['output'].rstrip()}"
            if r["note"]: s += "\n\nNote\n\n" + r["note"].strip()
            stm[r["id"]] = dict(title=r["title"], stmt=s, rating=r["rating"], tags=list(r["tags"] or []), year=r["contest_start_year"], ex=[(e["input"], e["output"]) for e in (r["examples"] or [])])
        p.close()
    print("statements", len(stm), flush=True)
    tag = "all"
    if ShardWriter.is_done(out, tag): return
    best = collections.defaultdict(lambda: collections.defaultdict(list))   # pid -> lang -> [(len, code)] keeping shortest 4
    for fn in [f for f in api.list_repo_files("open-r1/codeforces-submissions", repo_type="dataset") if f.startswith("data/train")]:
        p = hf_hub_download("open-r1/codeforces-submissions", fn, repo_type="dataset", local_dir=RAW)
        for r in iter_pq(p, ["source", "programmingLanguage", "verdict", "testset", "problem_id"]):
            if r["verdict"] != "OK" or r["testset"] != "TESTS" or r["problem_id"] not in stm or r["problem_id"] in BENCH_IDS: continue
            l = CFLANG(r["programmingLanguage"] or "")
            if not l or not r["source"] or len(r["source"]) > 20000: continue
            b = best[r["problem_id"]][l]; b.append((len(r["source"]), r["source"])); b.sort(); del b[4:]
        os.remove(p); print("read", fn, len(best), flush=True)
    w = mkw(tag); st = collections.Counter()
    for pid, d in best.items():
        S = stm[pid]; sols = [(l, c) for l, v in d.items() for _, c in v]
        emit(w, st, pid.replace("/", "_"), S["title"], S["stmt"], sols, dict(origin="codeforces", cf_id=pid, rating=S["rating"], tags=S["tags"], year=S["year"], tests=tests_of(S["ex"])))
    st["bench_cf_problems_skipped_statement_side"] = sum(1 for k in stm if k in BENCH_IDS)
    w.reject(sum(st.values())); w.close(); print("done", tag, w.stats["docs"], dict(st), flush=True)
BENCH_IDS = CFB
if __name__ == "__main__":
    {"code_contests": run_code_contests, "taco": run_taco, "apps": run_apps, "codeforces": run_codeforces}[sys.argv[1]]()
