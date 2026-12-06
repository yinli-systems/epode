#!/usr/bin/env python3
"""math_build.py (FLAGSHIP pod; 2026-12-06 ~19:50 Dubai)..

Why: step 15000 GSM8K 8-shot 24 vs Saga x24q base 65.3, MATH500 22.2 vs 35.0; s1 has only ~0.1% word-problem solutions. Saga's fix used exactly
OMI-2 GSM-type (msol16_gsm), MetaMathQA GSM (gsmmeta19) and generated arithmetic (arith19). Qwen3-8B agreement (verify800): MetaMath GSM 96%,
OMI-2 aug GSM 88.5%, Orca 68% (excluded).

Output: plain-text documents (jsonl.zst, field "text", "src") under /opt/fd1t/staging/math_raw/<src>.jsonl.zst. NOTHING with chat/role/END strings
(lessons A1/A2/E7): no "



  
             
             The answer is X." Solution 80..1200 chars. Answer must be numeric. Counting questions ("how many", "number of") need an integer answer
             (the 36/5 -> "7" flaw found in verify800). Drop solutions with code fences, "```", "\\begin{", or > 25% LaTeX chars.
  metamath   meta-math/MetaMathQA, type GSM_* only (MIT). "#### X\\nThe answer is: X" -> "The answer is X." Exact-duplicate queries dropped.
             GSM_SV/FOBAR keep their "unknown variable x" style (real algebra practice).
  ape_zh     MU-NLPC/calc-ape210k train (Chinese primary-school word problems; MIT). Rendered as 题目 / 列式 / 计算 (from the calculator chain) /
             答. Kept only if the equation re-evaluates (exact fractions) to result_float and the result is a clean number (integer, <= 4 decimals, or
             a fraction shown as a/b).
  arith      generated arithmetic, correct by construction (seed fixed): multi-digit multiplication with partial products, long division with
             remainder / decimal, fraction add/sub/mul, percentages, order of operations, unit-free word-style one-liners; en + zh.
Decontamination is NOT done here: the official decon_v2 gate (master_index13: gsm8k, math, math500, mgsm, svamp, ...) runs on the chunk.
"""
import collections, glob, hashlib, io, json, os, random, re, sys, time
from fractions import Fraction
import zstandard, pyarrow.parquet as pq

R = "/opt/fd1t/raw/math_20261206"; O = "/opt/fd1t/staging/math_raw"; os.makedirs(O, exist_ok=True)
rng = random.Random(20261206); t0 = time.time(); ST = collections.defaultdict(collections.Counter)
CTRL = re.compile(r"<\|[^|>]*\|>|\b(User|Assistant|Human|AI|System)\s*:", re.I)

class Out:
    def __init__(s, name):
        s.f = open(f"{O}/{name}.jsonl.zst", "wb"); s.w = zstandard.ZstdCompressor(level=6).stream_writer(s.f); s.n = 0; s.ch = 0; s.name = name
    def put(s, text):
        if CTRL.search(text): ST[s.name]["ctrl_drop"] += 1; return
        s.w.write((json.dumps({"text": text, "src": s.name}, ensure_ascii=False) + "\n").encode()); s.n += 1; s.ch += len(text)
    def close(s): s.w.close(); s.f.close(); print("WROTE", s.name, s.n, "docs", s.ch, "chars", flush=True)

def layout(q, sol, zh=False):
    r = rng.random()
    if zh:
        return f"题目：{q}\n{sol}" if r < 0.6 else (f"问题：{q}\n解答：{sol}" if r < 0.85 else f"{q}\n\n{sol}")
    if r < 0.40: return f"Question: {q}\nAnswer: {sol}"
    if r < 0.70: return f"Problem: {q}\nSolution: {sol}"
    if r < 0.85: return f"Q: {q}\nA: {sol}"
    return f"{q}\n\n{sol}"

NUMRE = re.compile(r"^-?\d+(\.\d+)?$")
COUNT = re.compile(r"\bhow many\b|\bnumber of\b", re.I)
ILLPOSED = re.compile(r"new problem|create an? (new|similar|different) problem|inspired by (this|the)|\bthe original problem\b|\bround(ed|ing)? (down|up|to)\b|\bapproximately\b|\bfraction of an? \w+|\bwhole number\b|\bcan(no|')t (have|make|buy|sell|be|use|eat|devour|take) (a )?(partial|fraction)", re.I)
def latex_share(s): return sum(c in "\\{}$^_" for c in s) / max(1, len(s))

# ---------------- OMI-2 GSM-type ----------------
def omi2(name="omi2_gsm", SRC=("augmented_gsm8k", "gsm8k"), PER=2, MAXLEN=1200, MAXTEX=0.25, NUMERIC=True, MINAGREE=0.9):
    # v3: problem-level consistency. OMI-2 keeps every sampled solution; the share whose \boxed answer equals expected_answer is a cheap
    # signal of a well-posed problem (inconsistent augmented problems, e.g. a Venn problem whose numbers contradict, split the votes).
    o = Out(name); st = ST[name]; by = collections.defaultdict(list); BAD = set(); NSOL = collections.Counter(); NOK = collections.Counter()
    for p in sorted(glob.glob(f"{R}/nvidia__OpenMathInstruct-2/data/train-*.parquet")):
        t = pq.read_table(p, columns=["problem", "generated_solution", "expected_answer", "problem_source"])
        for q, s, a, src in zip(*(t.column(c).to_pylist() for c in ("problem", "generated_solution", "expected_answer", "problem_source"))):
            if src not in SRC: continue
            NSOL[q.strip()] += 1
            if "[asy]" in q or "[asy]" in s: st["asy"] += 1; BAD.add(q.strip()); continue
            st["read"] += 1; a = (a or "").strip().replace(",", "") if NUMERIC else (a or "").strip()
            if NUMERIC and not NUMRE.match(a): st["non_numeric"] += 1; continue
            if NUMERIC and COUNT.search(q) and "." in a and float(a) != int(float(a)): st["count_nonint"] += 1; continue
            if ILLPOSED.search(q + "\n" + s): st["ill_posed"] += 1; BAD.add(q.strip()); continue   # the whole problem is dropped below
            bx = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", s)
            if len(bx) != 1 or (bx[0].strip().replace(",", "").replace("$", "") != a if NUMERIC else bx[0].strip() != a): st["boxed_mismatch"] += 1; continue
            if "```" in s or "\\begin{asy}" in s or latex_share(s) > MAXTEX: st["format"] += 1; continue
            NOK[q.strip()] += 1
            s2 = re.sub(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", s).strip()
            if not 80 <= len(s2) <= MAXLEN: st["length"] += 1; continue
            by[q.strip()].append(s2)
        print("omi2", os.path.basename(p), dict(st), round(time.time() - t0), "s", flush=True)
    for q, sols in by.items():
        if q in BAD: st["ill_posed_problem"] += 1; continue
        if NOK[q] / NSOL[q] < MINAGREE: st["low_agree_problem"] += 1; continue
        st["problems"] += 1; seen = set(); keep = []
        for s in sorted(sols, key=len):
            k = re.sub(r"\W+", "", s.lower())[:300]
            if k in seen: continue
            seen.add(k); keep.append(s)
            if len(keep) == PER: break
        for s in keep:
            o.put(layout(q, s if s.rstrip().endswith(".") else s + "."))
    o.close()

def omi2_mathorig():   # v4 (20:10 Dubai): only the ORIGINAL MATH train problems (human-written, human answers); 1 concise solution each.
    omi2("omi2_mathorig", ("math",), PER=1, MAXLEN=1000, MAXTEX=0.35, NUMERIC=False, MINAGREE=0.8)

def omi2_math():   # NOT USED (20:10 Dubai): augmented MATH problems read 3/6 wrong or prompt-leaked in samples   # OMI-2 MATH-type (augmented_math + math train): 1 concise solution per problem; Qwen3-8B agreement ~75% (hard problems)
    omi2("omi2_math", ("augmented_math", "math"), PER=1, MAXLEN=1000, MAXTEX=0.35, NUMERIC=False, MINAGREE=0.8)

# ---------------- MetaMathQA GSM ----------------
def metamath():
    o = Out("metamath_gsm"); st = ST["metamath_gsm"]; seen = set()
    for x in json.load(open(glob.glob(f"{R}/meta-math__MetaMathQA/MetaMathQA-395K.json")[0])):
        if not x["type"].startswith("GSM_"): continue
        st["read"] += 1; q = x["query"].strip(); r = x["response"].strip()
        m = re.search(r"\n#### (.+)\nThe answer is: (.+)$", r)
        if not m: st["no_answer"] += 1; continue
        body = re.sub(r"<<[^<>]*>>", "", r[:m.start()]).strip(); a = m.group(2).strip()   # strip GSM calculator marks
        q = re.sub(r"(What is the value of (the )?unknown variable \w+\?)(\s*\1)+", r"\1", q)        # MetaMath SV duplicates the question
        if q in seen: st["dup_query"] += 1; continue
        if not 60 <= len(body) <= 1500: st["length"] += 1; continue
        seen.add(q); st[x["type"]] += 1
        o.put(layout(q, f"{body}\nThe answer is {a}."))
    o.close()

# ---------------- Ape210K zh ----------------
def ev(expr):
    e = expr.replace("x=", "").replace("^", "**").replace("[", "(").replace("]", ")")
    e = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", e)
    e = re.sub(r"(\d+\.\d+|\d+)", lambda m: f"Fraction('{m.group(1)}')", e)
    if re.search(r"[^\d\s+\-*/().Fraction'%]", e.replace("Fraction", "")): return None
    try: r = eval(e, {"Fraction": Fraction, "__builtins__": {}})
    except Exception: return None
    return r if isinstance(r, Fraction) else Fraction(r) if isinstance(r, int) else None   # float = irrational power -> skip
def fmt(v):
    if v.denominator == 1: return str(v.numerator)
    f = float(v); s = f"{f:.4f}".rstrip("0").rstrip(".")
    return s if abs(Fraction(s) - v) == 0 else f"{v.numerator}/{v.denominator}"
def ape():
    o = Out("ape_zh"); st = ST["ape_zh"]
    t = pq.read_table(glob.glob(f"{R}/MU-NLPC__calc-ape210k/data/train-*.parquet")[0])
    for x in t.to_pylist():
        st["read"] += 1; q = x["question_chinese"].strip(); eq = x["equation"].strip()
        v = ev(eq) if eq.startswith("x=") else None
        if v is None: st["eval_fail"] += 1; continue
        try: g = float(x["result_float"])
        except (TypeError, ValueError): st["no_result"] += 1; continue
        if abs(float(v) - g) > 1e-6 * max(1, abs(g)): st["mismatch"] += 1; continue
        if v < 0 or len(fmt(v)) > 12: st["odd_value"] += 1; continue
        steps = []
        for ex, out in re.findall(r'<gadget id="calculator">(.*?)</gadget>\s*<output>(.*?)</output>', x["chain"] or ""):
            vv = ev("x=" + ex)
            if vv is None: steps = None; break
            steps.append(f"{ex.replace('*', '×')} = {fmt(vv)}")
        if not steps or len(steps) > 8: st["no_chain"] += 1; continue
        a = fmt(v); body = "列式：" + eq.replace("*", "×") + "\n计算：" + "；".join(steps) + f"。\n答：{a}。"
        st["kept"] += 1; o.put(layout(q, body, zh=True))
    o.close()

# ---------------- generated arithmetic ----------------
def arith(n_en=128_000, n_zh=64_000):
    st = ST["arith"]
    def mul():
        a, b = rng.randint(12, 9999), rng.randint(12, 999)
        parts = []; bs = str(b)
        for i, d in enumerate(reversed(bs)):
            if d != "0": parts.append((int(d) * 10 ** i, a * int(d) * 10 ** i))
        parts.reverse(); lines = " + ".join(str(p) for _, p in parts)
        return f"{a} × {b}", f"{a} × {b} = " + " + ".join(f"{a} × {m}" for m, _ in parts) + f" = {lines} = {a * b}", a * b
    def div():
        b = rng.randint(3, 99); qv = rng.randint(11, 9999); r = rng.randint(0, b - 1); a = b * qv + r
        if r == 0: return f"{a} ÷ {b}", f"{b} × {qv} = {a}, so {a} ÷ {b} = {qv}", qv
        return f"{a} ÷ {b}", f"{b} × {qv} = {b * qv}, and {a} - {b * qv} = {r}, so {a} ÷ {b} = {qv} remainder {r}", f"{qv} remainder {r}"
    def frac():
        a, b, c, d = rng.randint(1, 9), rng.randint(2, 12), rng.randint(1, 9), rng.randint(2, 12); op = rng.choice("+-×")
        x, y = Fraction(a, b), Fraction(c, d)
        if op == "-" and x < y: x, y, a, b, c, d = y, x, c, d, a, b
        L = b * d // __import__("math").gcd(b, d)
        if op == "×": v = x * y; s = f"{a}/{b} × {c}/{d} = {a * c}/{b * d}"
        else:
            v = x + y if op == "+" else x - y; na, nc = a * (L // b), c * (L // d)
            s = f"{a}/{b} {op} {c}/{d} = {na}/{L} {op} {nc}/{L} = {na + nc if op == '+' else na - nc}/{L}"
        vs = str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
        if not s.endswith("= " + vs) and s.split("= ")[-1] != vs: s += f" = {vs}"
        return f"{a}/{b} {op} {c}/{d}", s, vs
    def pct():
        p = rng.choice([5, 10, 12, 15, 20, 25, 30, 35, 40, 45, 60, 75, 80, 120, 150]); n = rng.randint(2, 500) * 4
        v = Fraction(p * n, 100); vs = fmt(v)
        return f"{p}% of {n}", f"{p}% of {n} = {p}/100 × {n} = {p * n}/100 = {vs}", vs
    def dec():
        a = round(rng.uniform(0.1, 999), rng.choice([1, 2])); b = round(rng.uniform(0.1, 99), rng.choice([1, 2])); op = rng.choice("+-×")
        A, B = Fraction(str(a)), Fraction(str(b))
        if op == "-" and A < B: a, b, A, B = b, a, B, A
        v = A + B if op == "+" else A - B if op == "-" else A * B; vs = fmt(v)
        if op == "×":
            da, db = len(str(a).split(".")[1]), len(str(b).split(".")[1]); ia, ib = int(str(a).replace(".", "")), int(str(b).replace(".", ""))
            return f"{a} × {b}", f"{ia} × {ib} = {ia * ib}; {a} has {da} decimal place{'s' if da > 1 else ''} and {b} has {db}, so {a} × {b} = {vs}", vs
        return f"{a} {op} {b}", f"{a} {op} {b} = {vs}", vs
    def ops():
        a, b, c, d = (rng.randint(2, 60) for _ in range(4)); form = rng.randint(0, 2)
        if form == 0: e, s, v = f"{a} + {b} × {c}", f"Multiply first: {b} × {c} = {b * c}. Then {a} + {b * c} = {a + b * c}.", a + b * c
        elif form == 1: e, s, v = f"({a} + {b}) × {c}", f"Brackets first: {a} + {b} = {a + b}. Then {a + b} × {c} = {(a + b) * c}.", (a + b) * c
        else: e, s, v = f"{a} × {b} - {c} × {d}", f"{a} × {b} = {a * b} and {c} × {d} = {c * d}, so {a * b} - {c * d} = {a * b - c * d}.", a * b - c * d
        return e, s, v
    GEN = [mul, mul, div, frac, pct, dec, ops]
    ZH = {"remainder": "余", "Multiply first": "先算乘法", "Brackets first": "先算括号里", "Then": "再算", "so": "所以", "and": "，",
          "has": "有", "decimal places": "位小数", "decimal place": "位小数", "of": "的"}
    # v4 (20:25 Dubai): worksheets of 8 exercises per document (single exercises failed chunk_qa "short"), en and zh in separate files
    # (zh goes to the zh chunk), and far fewer: ~12% of the batch instead of 30%.
    for lang, n in (("en", n_en), ("zh", n_zh)):
        o = Out(f"arith_{lang}"); sheet = []
        for i in range(n):
            g = rng.choice(GEN); e, s, v = g()
            if lang == "zh":
                for k, w in ZH.items(): s = s.replace(k, w)
                e2 = e.replace(" of ", "的"); t = rng.choice([f"计算：{e2}\n{s}", f"{e2} = ?\n{s}", f"算一算：{e2}。\n{s}"])
                t = t.replace("% 的 ", "%的").replace("%的 ", "%的").replace(": ", "：").replace(". 再算", "。再算").replace(" ， ", "，").replace(", 所以", "，所以")
                if t.endswith("."): t = t[:-1] + "。"
            else:
                t = rng.choice([f"Compute {e}.\n{s}", f"What is {e}?\n{s}", f"Calculate {e}.\n{s}", f"{e} = ?\n{s}"])
            st[g.__name__] += 1; sheet.append(f"{len(sheet) + 1}. {t}")
            if len(sheet) == 8:
                head = rng.choice(["练习：", "口算与笔算练习", "计算练习"]) if lang == "zh" else rng.choice(["Practice exercises", "Worked arithmetic", "Exercises with solutions"])
                o.put(head + "\n\n" + "\n\n".join(sheet)); sheet = []
        o.close()

if __name__ == "__main__":
    for name in (sys.argv[1:] or ["arith", "ape", "metamath", "omi2"]): globals()[name]()
    json.dump({k: dict(v) for k, v in ST.items()}, open(f"{O}/BUILD_STATS.json", "w"), indent=1)
    print("MATH_BUILD_DONE", json.dumps({k: dict(v) for k, v in ST.items()}), round(time.time() - t0), "s", flush=True)
