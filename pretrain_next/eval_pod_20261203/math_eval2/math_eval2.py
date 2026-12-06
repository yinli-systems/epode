#!/usr/bin/env python3
"""math_eval2.py CKPT OUT_JSON  (EVAL pod; 2026-12-06 Dubai evening)..

Free-answer math beyond GSM8K, same HF port as every other eval (flag_eval_build.build; CFG env picks the config, Saga x24q =
/opt/flag_eval/saga_kf7b65.json). Greedy, bf16. Nothing downloaded (both sets are cached).
  M  MATH (Hendrycks) test: 500 problems, stratified by subject (7) with a fixed seed; Minerva 4-shot prompt ("Problem:/Solution:",
     "Final Answer: The final answer is X. I hope it is correct."); answer = text after "The final answer is", else last \\boxed{};
     Minerva normalisation; also numeric equality. Reported overall, per level and per subject.
  Z  Ape210K test (Chinese primary-school word problems): first 400 items, 4-shot from the train split in plain Chinese
     ("题目：…\\n列式：…\\n答案：…"); correct if the number after the last "答案：" equals result_float (fractions a/b parsed).
"""
import json, os, random, re, sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
import datasets
ck, out = sys.argv[1], sys.argv[2]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
m = build(ck, os.environ.get("CFG", "/opt/flag_eval/full_C.json"))
EOT, END = 0, 9
enc = lambda s: tok.encode(s, add_special_tokens=False).ids

@torch.no_grad()
def gen(prompts, n_new, stops, bs=24):
    outs = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; P = [prompts[i] for i in idx]; L = max(len(x) for x in P)
        ids = torch.tensor([[0] * (L - len(x)) + x for x in P], device="cuda")
        am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in P], device="cuda")
        o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=n_new, do_sample=False, eos_token_id=[EOT, END], pad_token_id=0)
        for j, i in enumerate(idx):
            g = o[j, L:].tolist(); g = g[:next((k for k, t in enumerate(g) if t in (EOT, END)), len(g))]; s = tok.decode(g)
            for st in stops:
                if st in s: s = s[:s.index(st)]
            outs[i] = s
        print(f"  gen {b + len(idx)}/{len(prompts)} {round(time.time() - t0)} s", flush=True)
    return outs

# ---------------- Minerva normalisation (lm-eval minerva_math) ----------------
SUBS = [("an ", ""), ("a ", ""), (".$", "$"), ("\\$", ""), (r"\ ", ""), (" ", ""), ("mbox", "text"), (",\\text{and}", ","),
        ("\\text{and}", ","), ("\\text{m}", "\\text{}")]
REMOVED = ["square", "ways", "integers", "dollars", "mph", "inches", "ft", "hours", "km", "units", "\\ldots", "sue", "points", "feet",
           "minutes", "digits", "cents", "degrees", "cm", "gm", "pounds", "meters", "meals", "edges", "students", "childrentickets",
           "multiples", "\\text{s}", "\\text{.}", "\\text{\ns}", "\\text{}^2", "\\text{}^3", "\\text{\n}", "\\text{}", r"\mathrm{th}",
           r"^\circ", r"^{\circ}", r"\;", r",\!", "{,}", '"', "\\dots"]
def norm(a):
    a = a.split("=")[-1]
    for b, c in SUBS: a = a.replace(b, c)
    for r in REMOVED: a = a.replace(r, "")
    a = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", a); a = re.sub(r"(\\text\{)(.*?)(\})", "\\2", a)
    a = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", a); a = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", a); a = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", a)
    a = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", a); a = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", a); a = a.replace("$", "")
    a = a.replace("dfrac", "frac").replace("tfrac", "frac").replace("\\left", "").replace("\\right", "").replace("\\%", "").replace("%", "")
    if a.replace(",", "").isdigit(): a = a.replace(",", "")
    return a.strip().rstrip(".")
def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0: i = s.rfind("\\fbox")
    if i < 0: return None
    j = s.find("{", i)
    if j < 0: return None
    d = 0
    for k in range(j, len(s)):
        d += s[k] == "{"; d -= s[k] == "}"
        if d == 0: return s[j + 1:k]
    return None
def fnum(x):
    x = x.replace(",", "")
    mm = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", x) or re.fullmatch(r"(-?\d+)/(-?\d+)", x)
    if mm: return int(mm.group(1)) / int(mm.group(2)) if int(mm.group(2)) else None
    try: return float(x)
    except ValueError: return None
def same(p, g):
    if p is None: return False
    a, b = norm(p), norm(g)
    if a == b: return True
    x, y = fnum(a), fnum(b)
    return x is not None and y is not None and abs(x - y) <= 1e-6 * max(1, abs(y))

FEW = r"""Problem:
Find the domain of the expression  $\frac{\sqrt{x-2}}{\sqrt{5-x}}$.}

Solution:
The expressions inside each square root must be non-negative. Therefore, $x-2 \ge 0$, so $x\ge2$, and $5 - x \ge 0$, so $x \le 5$. Also, the denominator cannot be equal to zero, so $5-x>0$, which gives $x<5$. Therefore, the domain of the expression is $\boxed{[2,5)}$.
Final Answer: The final answer is $[2,5)$. I hope it is correct.

Problem:
If $\det \mathbf{A} = 2$ and $\det \mathbf{B} = 12,$ then find $\det (\mathbf{A} \mathbf{B}).$

Solution:
We have that $\det (\mathbf{A} \mathbf{B}) = (\det \mathbf{A})(\det \mathbf{B}) = (2)(12) = \boxed{24}.$
Final Answer: The final answer is $24$. I hope it is correct.

Problem:
Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?

Solution:
If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2\cdot 12\cdot20=480$ pounds of weight.  If he lifts two 15-pound weights instead for $n$ times, he will lift a total of $2\cdot15\cdot n=30n$ pounds of weight.  Equating this to 480 pounds, we can solve for $n$:
\begin{align*}
30n&=480\\
\Rightarrow\qquad n&=480/30=\boxed{16}
\end{align*}
Final Answer: The final answer is $16$. I hope it is correct.

Problem:
If the system of equations

\begin{align*}
6x-4y&=a,\\
6y-9x &=b.
\end{align*}has a solution $(x, y)$ where $x$ and $y$ are both nonzero, find $\frac{a}{b},$ assuming $b$ is nonzero.

Solution:
If we multiply the first equation by $-\frac{3}{2}$, we obtain

$$6y-9x=-\frac{3}{2}a.$$Since we also know that $6y-9x=b$, we have

$$-\frac{3}{2}a=b\Rightarrow\frac{a}{b}=\boxed{-\frac{2}{3}}.$$
Final Answer: The final answer is $-\frac{2}{3}$. I hope it is correct.

"""
t0 = time.time(); R = {"ckpt": ck, "cfg": os.environ.get("CFG", "full_C")}
SUBJ = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
allp = []
for s in SUBJ:
    for ex in datasets.load_dataset("EleutherAI/hendrycks_math", s, split="test", cache_dir="/opt/hf_home/datasets"): allp.append(dict(ex, subj=s))
rng = random.Random(20261206); rng.shuffle(allp)
per = {s: [x for x in allp if x["subj"] == s] for s in SUBJ}; tot = len(allp)
M = []
for s in SUBJ: M += per[s][:round(500 * len(per[s]) / tot)]
reps = gen([[EOT] + enc(FEW + "Problem:\n" + x["problem"].strip() + "\n\nSolution:") for x in M], 512, ["\n\nProblem:", "Problem:\n", "I hope it is correct."], bs=24)
for x, r in zip(M, reps):
    mm = re.findall(r"The final answer is (.*?)(?:\. I hope|\n|$)", r + "\n")
    p = mm[-1].strip() if mm else last_boxed(r)
    x["pred"] = p; x["ok"] = int(same(p, last_boxed(x["solution"]) or "")); x["reply"] = r.strip()[:700]
acc = lambda L: round(100 * sum(x["ok"] for x in L) / max(1, len(L)), 2)
R["math500"] = acc(M); R["math_n"] = len(M)
R["math_by_level"] = {lv: [acc([x for x in M if x["level"] == lv]), len([x for x in M if x["level"] == lv])] for lv in sorted({x["level"] for x in M})}
R["math_by_subject"] = {s: [acc([x for x in M if x["subj"] == s]), len([x for x in M if x["subj"] == s])] for s in SUBJ}
R["math_examples"] = [dict(subj=x["subj"], level=x["level"], q=x["problem"][:300], gold=last_boxed(x["solution"]), pred=x["pred"], ok=x["ok"],
                           reply=x["reply"]) for x in M[::25]]
print("MATH500", R["math500"], json.dumps(R["math_by_level"]), round(time.time() - t0), "s", flush=True)

A = datasets.load_dataset("MU-NLPC/calc-ape210k", cache_dir="/opt/hf_home/datasets")
tr = [x for x in A["train"].select(range(2000)) if len(x["question_chinese"]) < 90 and "x=" in x["equation"]][:4]
def ans(v):
    f = float(v); return str(int(f)) if f.is_integer() else (f"{f:.4f}".rstrip("0"))
shots = "".join(f"题目：{x['question_chinese']}\n列式：{x['equation']}\n答案：{ans(x['result_float'])}\n\n" for x in tr)
Z = list(A["test"])[:400]
reps = gen([[EOT] + enc(shots + f"题目：{x['question_chinese']}\n列式：") for x in Z], 96, ["\n\n题目", "题目："], bs=48)
okz, zex = [], []
for x, r in zip(Z, reps):
    mm = re.findall(r"答案[：:]\s*(-?[\d.,]+(?:/\d+)?)", r); g = float(x["result_float"]); p = None
    if mm:
        v = mm[-1].replace(",", "").rstrip(".")
        try: p = int(v.split("/")[0]) / int(v.split("/")[1]) if "/" in v else float(v)
        except (ValueError, ZeroDivisionError): p = None
    ok = int(p is not None and abs(p - g) <= 1e-4 * max(1, abs(g))); okz.append(ok)
    if len(zex) < 10: zex.append(dict(q=x["question_chinese"], gold=g, reply=r.strip()[:200], ok=ok))
R["ape210k_zh"] = round(100 * sum(okz) / len(okz), 2); R["ape_examples"] = zex
R["seconds"] = round(time.time() - t0)
json.dump(R, open(out, "w"), ensure_ascii=False, indent=1)
print("MATHEVAL2", json.dumps({k: R[k] for k in ("math500", "math_by_level", "math_by_subject", "ape210k_zh", "seconds")}), flush=True)
