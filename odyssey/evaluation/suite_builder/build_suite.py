#!/usr/bin/env python3
"""build_suite.py - normalise every downloaded eval set and build representative subsets ( 2026-11-30).

Input  /opt/evalsuite/raw/<name>/...   (fetch_evals.py)
Output /opt/evalsuite/full/<task>.jsonl      every item, unified schema
       /opt/evalsuite/subset/<task>.jsonl    the representative subset used during pretraining
       /opt/evalsuite/quick512.jsonl         fixed 512-item cross-task quick set
       /opt/evalsuite/SUITE_MANIFEST.json    per task: n_full, n_subset, strata, distribution check, expected SE

Unified record: {id, task, type, category, ...}
  type "mc":   context (may be ""), question, choices [str], answer (int index)       -> scored by log-likelihood (completion format)
  type "gen":  prompt, answers [str] (any match), answer_type ("short"|"number"|"math")  -> greedy generation, exact/normalised match
  type "code": prompt, tests (str), entry_point, lang                                    -> execution
  type "lm":   text                                                                     -> BPB / loss

Subset rule (representative by construction, then validated on real checkpoints by validate_subsets.py):
  * n_full <= FULL_MAX (1500): the subset IS the full set (identical by construction).
  * otherwise stratified sampling with proportional allocation over the task's native strata (subject / category / level / round),
    target size n so that the finite-population SE of an accuracy near 50% is <= 1.0 point (about 2,000-2,600 items, capped by n_full);
    K=300 candidate draws, keep the one whose marginals (stratum shares, answer-letter shares, prompt-length deciles) are closest to the
    full set (smallest max absolute deviation). Seed fixed -> reproducible.
"""
import csv, glob, io, json, math, os, random, re, sys, zipfile, collections

R = "/opt/evalsuite"; RAW = f"{R}/raw"; FULL_MAX = 3000; SE_TARGET = 0.010; K = 300; SEED = 20261130


def pq_rows(pattern):
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(pattern, recursive=True)):
        if f.endswith(".parquet"):
            for r in pq.read_table(f).to_pylist(): yield f, r
        elif f.endswith((".jsonl", ".json")):
            with open(f, encoding="utf-8") as fh:
                txt = fh.read()
            try:
                obj = json.loads(txt); rows = obj if isinstance(obj, list) else obj.get("data") or obj.get("examples") or []
                for r in rows: yield f, r
            except Exception:
                for l in txt.splitlines():
                    if l.strip(): yield f, json.loads(l)
        elif f.endswith(".csv"):
            with open(f, encoding="utf-8") as fh:
                for r in csv.DictReader(fh): yield f, r
        elif f.endswith(".tsv"):
            with open(f, encoding="utf-8") as fh:
                for r in csv.reader(fh, delimiter="\t"): yield f, {"_row": r}


def F(name): return f"{RAW}/{name}/**/*"


L4 = "ABCDEFGHIJ"


def mc(task, i, q, ch, a, cat="", ctx=""):
    return dict(id=f"{task}:{i}", task=task, type="mc", category=str(cat or ""), context=ctx or "", question=q, choices=[str(c) for c in ch], answer=int(a))


def gen(task, i, p, ans, cat="", at="short"):
    ans = [str(x) for x in (ans if isinstance(ans, list) else [ans]) if str(x).strip()]
    return dict(id=f"{task}:{i}", task=task, type="gen", category=str(cat or ""), prompt=p, answers=ans, answer_type=at)


def code(task, i, p, tests, ep, lang="python", cat=""):
    return dict(id=f"{task}:{i}", task=task, type="code", category=cat, prompt=p, tests=tests, entry_point=ep, lang=lang)


A = {}   # task -> adapter returning a list of records


def ad(name):
    def deco(fn): A[name] = fn; return fn
    return deco


@ad("hellaswag")
def _(t): return [mc(t, i, r["ctx"], r["endings"], int(r["label"]), r.get("activity_label")) for i, (_, r) in enumerate(pq_rows(F("hellaswag"))) if str(r.get("label", "")).strip()]
@ad("arc_challenge")
def _(t): return [mc(t, r["id"], r["question"], r["choices"]["text"], list(r["choices"]["label"]).index(r["answerKey"])) for _, r in pq_rows(F("arc_challenge"))]
@ad("arc_easy")
def _(t): return [mc(t, r["id"], r["question"], r["choices"]["text"], list(r["choices"]["label"]).index(r["answerKey"])) for _, r in pq_rows(F("arc_easy"))]
@ad("piqa")
def _(t): return [mc(t, i, r["goal"], [r["sol1"], r["sol2"]], int(r["label"])) for i, (_, r) in enumerate(pq_rows(F("piqa"))) if str(r.get("label")) in ("0", "1")]
@ad("winogrande")
def _(t):
    out = []
    for i, (_, r) in enumerate(pq_rows(F("winogrande"))):
        s = r["sentence"]; k = s.index("_"); pre, post = s[:k], s[k + 1:]
        out.append(dict(id=f"{t}:{i}", task=t, type="mc", category="", context="", question=post.strip(), choices=[pre + r["option1"], pre + r["option2"]],
                        answer=int(r["answer"]) - 1, format="partial_eval"))   # score the shared continuation given each option (lm-eval style)
    return out
@ad("boolq")
def _(t): return [mc(t, i, r["question"] + "?", ["no", "yes"], int(bool(r["answer"])), ctx=r["passage"]) for i, (_, r) in enumerate(pq_rows(F("boolq")))]
@ad("openbookqa")
def _(t): return [mc(t, r["id"], r["question_stem"], r["choices"]["text"], list(r["choices"]["label"]).index(r["answerKey"])) for _, r in pq_rows(F("openbookqa"))]
@ad("sciq")
def _(t):
    out = []
    for i, (_, r) in enumerate(pq_rows(F("sciq"))):
        ch = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]; rnd = random.Random(i); rnd.shuffle(ch)
        out.append(mc(t, i, r["question"], ch, ch.index(r["correct_answer"]), ctx=r.get("support") or ""))
    return out
@ad("commonsense_qa")
def _(t): return [mc(t, r["id"], r["question"], r["choices"]["text"], list(r["choices"]["label"]).index(r["answerKey"]), r.get("question_concept")) for _, r in pq_rows(F("commonsense_qa"))]
@ad("social_iqa")
def _(t): return [mc(t, i, r["question"], [r["answerA"], r["answerB"], r["answerC"]], int(r["label"]) - 1, ctx=r["context"]) for i, (_, r) in enumerate(pq_rows(F("social_iqa")))]
@ad("copa")
def _(t): return [mc(t, r.get("idx", i), r["premise"] + (" because" if r["question"] == "cause" else " therefore"), [r["choice1"], r["choice2"]], int(r["label"]), r["question"]) for i, (_, r) in enumerate(pq_rows(F("copa")))]
@ad("logiqa")
def _(t): return [mc(t, i, r.get("query") or r.get("question"), r["options"], int(r.get("correct_option", r.get("label", 0))), ctx=r.get("context", "")) for i, (_, r) in enumerate(pq_rows(F("logiqa")))]
@ad("bbh")
def _(t): return [gen(t, f"{os.path.basename(os.path.dirname(f))}_{i}", r["input"], r["target"], os.path.basename(os.path.dirname(f)) if "test" not in os.path.basename(os.path.dirname(f)) else f.split("/")[-3]) for i, (f, r) in enumerate(pq_rows(F("bbh")))]
@ad("agieval")
def _(t):
    out = []
    for i, (f, r) in enumerate(pq_rows(f"{RAW}/agieval/**/*")):
        sub = f.split("/agieval/")[1].split("/")[0]; ch = r.get("choices") or []; g = r.get("gold")
        if isinstance(g, list): g = g[0] if g else None
        if ch and g is not None and 0 <= int(g) < len(ch):
            out.append(mc(t, f"{sub}_{i}", r["query"], ch, int(g), sub))
    return out
@ad("mmlu")
def _(t): return [mc(t, i, r["question"], r["choices"], int(r["answer"]), r["subject"]) for i, (_, r) in enumerate(pq_rows(F("mmlu")))]
@ad("mmlu_pro")
def _(t): return [mc(t, r["question_id"], r["question"], r["options"], int(r["answer_index"]), r["category"]) for _, r in pq_rows(F("mmlu_pro"))]
@ad("mmlu_redux")
def _(t):
    out = []
    for i, (f, r) in enumerate(pq_rows(F("mmlu_redux"))):
        sub = f.split("/")[-2] if "test" in f.split("/")[-1] else f.split("/")[-3]
        if str(r.get("error_type", "ok")) not in ("ok", "None", "", "none"): continue       # keep only items annotated as correct
        out.append(mc(t, f"{sub}_{i}", r["question"], r["choices"], int(r["answer"]), sub))
    return out
@ad("mmlu_cf")
def _(t):
    out = []
    for i, (f, r) in enumerate(pq_rows(F("mmlu_cf"))):
        q = r.get("Question") or r.get("question"); ch = [r.get(k) for k in "ABCD"] if r.get("A") is not None else r.get("choices")
        a = r.get("Answer") or r.get("answer")
        if q and ch and a is not None:
            out.append(mc(t, i, q, ch, L4.index(a) if isinstance(a, str) else int(a), r.get("Subject") or os.path.basename(f).split(".")[0]))
    return out
@ad("gpqa_diamond")
def _(t):
    out = []
    for i, (_, r) in enumerate(pq_rows(F("gpqa_diamond"))):
        ch = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]; random.Random(i).shuffle(ch)
        out.append(mc(t, i, r["Question"], ch, ch.index(r["Correct Answer"]), r.get("High-level domain")))
    return out
@ad("supergpqa")
def _(t): return [mc(t, r.get("uuid", i), r["question"], r["options"], L4.index(r["answer_letter"]), r.get("discipline")) for i, (_, r) in enumerate(pq_rows(F("supergpqa")))]
@ad("triviaqa")
def _(t): return [gen(t, r["question_id"], r["question"], [r["answer"]["value"]] + list(r["answer"]["aliases"])) for _, r in pq_rows(F("triviaqa"))]
@ad("nq_open")
def _(t): return [gen(t, i, r["question"], list(r["answer"])) for i, (_, r) in enumerate(pq_rows(F("nq_open")))]
@ad("truthfulqa_mc")
def _(t): return [mc(t, i, r["question"], r["mc1_targets"]["choices"], list(r["mc1_targets"]["labels"]).index(1)) for i, (_, r) in enumerate(pq_rows(F("truthfulqa_mc")))]
@ad("medqa")
def _(t): return [mc(t, i, r["question"], [r["options"][k] for k in "ABCD"], L4.index(r["answer_idx"])) for i, (_, r) in enumerate(pq_rows(F("medqa")))]
@ad("simpleqa")
def _(t):
    import ast
    def topic(m):
        try: return (ast.literal_eval(m) if isinstance(m, str) else (m or {})).get("topic", "")
        except Exception: return ""
    return [gen(t, i, r["problem"], r["answer"], topic(r.get("metadata"))) for i, (_, r) in enumerate(pq_rows(F("simpleqa")))]
@ad("gsm8k")
def _(t): return [gen(t, i, r["question"], r["answer"].split("####")[-1].strip().replace(",", ""), at="number") for i, (_, r) in enumerate(pq_rows(F("gsm8k")))]
@ad("gsm_symbolic")
def _(t): return [gen(t, f"{os.path.basename(f).split('.')[0]}_{i}", r["question"], str(r["answer"]).split("####")[-1].strip().replace(",", ""), f.split("/")[-2], "number") for i, (f, r) in enumerate(pq_rows(F("gsm_symbolic")))]
@ad("math")
def _(t):
    def boxed(s):
        k = s.rfind("\\boxed{")
        if k < 0: return ""
        d = 0; j = k + 7
        for e in range(j, len(s)):
            if s[e] == "{": d += 1
            elif s[e] == "}":
                if d == 0: return s[j:e]
                d -= 1
        return ""
    return [gen(t, i, r["problem"], boxed(r["solution"]), f"{r['type']}|{r['level']}", "math") for i, (_, r) in enumerate(pq_rows(F("math")))]
@ad("math500")
def _(t): return [gen(t, r.get("unique_id", i), r["problem"], r["answer"], f"{r.get('subject')}|{r.get('level')}", "math") for i, (_, r) in enumerate(pq_rows(F("math500")))]
@ad("mathqa")
def _(t):
    out = []
    for i, (_, r) in enumerate(pq_rows(F("mathqa"))):
        opts = [o.split(")", 1)[-1].strip() for o in re.split(r",\s*(?=[a-e] \))", r["options"])]
        if len(opts) == 5: out.append(mc(t, i, r["Problem"], opts, "abcde".index(r["correct"]), r.get("category")))
    return out
@ad("svamp")
def _(t): return [gen(t, r.get("ID", i), (r.get("Body", "") + " " + r.get("Question", "")).strip() or r.get("question_concat"), str(r["Answer"]).rstrip("0").rstrip(".") if "." in str(r["Answer"]) else str(r["Answer"]), r.get("Type"), "number") for i, (_, r) in enumerate(pq_rows(F("svamp")))]
@ad("mgsm")
def _(t):
    out = []
    for i, (f, r) in enumerate(pq_rows(F("mgsm"))):
        lang = "zh" if "zh" in f else "en" if "en" in f.split("/")[-1] or "/en/" in f else None
        if lang and r.get("question"): out.append(gen(t, f"{lang}_{i}", r["question"], str(r.get("answer_number")), lang, "number"))
    return out
@ad("aime")
def _(t): return [gen(t, f"{y}_{i}", r.get("problem") or r.get("question"), str(r.get("answer")), y, "math") for y in ("aime2024", "aime2025") for i, (_, r) in enumerate(pq_rows(F(y)))]
@ad("amc23")
def _(t): return [gen(t, i, r.get("problem") or r.get("question"), str(r.get("answer")), "", "math") for i, (_, r) in enumerate(pq_rows(F("amc23")))]
@ad("humaneval")
def _(t): return [code(t, r["task_id"], r["prompt"], r["test"], r["entry_point"]) for _, r in pq_rows(F("humaneval"))]
@ad("humanevalplus")
def _(t): return [code(t, r["task_id"], r["prompt"], r["test"], r["entry_point"]) for _, r in pq_rows(F("humanevalplus"))]
@ad("mbpp")
def _(t): return [code(t, f"{'s' if 'sanitized' in f else 'f'}{r['task_id']}", (r.get("text") or r.get("prompt")) + "\n" + "\n".join(r["test_list"][:1]), "\n".join(r["test_list"]), "", cat="sanitized" if "sanitized" in f else "full") for f, r in pq_rows(F("mbpp"))]
@ad("mbppplus")
def _(t): return [code(t, r["task_id"], r["prompt"], r["test"], "") for _, r in pq_rows(F("mbppplus"))]
@ad("cruxeval_o")
def _(t): return [gen(t, r["id"], f"{r['code']}\n# What does f return for this input?\nf({r['input']}) ==", r["output"], "", "short") for _, r in pq_rows(F("cruxeval"))]
@ad("cruxeval_i")
def _(t): return [gen(t, r["id"], f"{r['code']}\n# Give an input that makes f return {r['output']}\nassert f(", r["input"], "", "short") for _, r in pq_rows(F("cruxeval"))]
@ad("race")
def _(t): return [mc(t, r["example_id"] + "_" + str(i), r["question"], r["options"], L4.index(r["answer"]), "high" if "high" in f else "middle", r["article"]) for i, (f, r) in enumerate(pq_rows(F("race")))]
@ad("drop")
def _(t): return [gen(t, r["query_id"], f"{r['passage']}\n\nQuestion: {r['question']}\nAnswer:", list(r["answers_spans"]["spans"])) for _, r in pq_rows(F("drop"))]
@ad("squad_v2")
def _(t): return [gen(t, r["id"], f"{r['context']}\n\nQuestion: {r['question']}\nAnswer:", list(r["answers"]["text"]) or ["unanswerable"], "answerable" if len(r["answers"]["text"]) else "unanswerable") for _, r in pq_rows(F("squad_v2"))]
@ad("coqa")
def _(t):
    out = []
    for i, (_, r) in enumerate(pq_rows(F("coqa"))):
        qs, ans = r["questions"], r["answers"]["input_text"]; hist = ""
        for j, (q, a) in enumerate(zip(qs, ans)):
            out.append(gen(t, f"{i}_{j}", f"{r['story']}\n\n{hist}Q: {q}\nA:", a, "turn%d" % min(j, 9))); hist += f"Q: {q}\nA: {a}\n"
    return out
@ad("rte")
def _(t): return [mc(t, i, f"{r['premise']}\nQuestion: {r['hypothesis']} True or False?\nAnswer:", ["True", "False"], int(r["label"])) for i, (_, r) in enumerate(pq_rows(F("rte"))) if int(r["label"]) >= 0]
@ad("anli")
def _(t): return [mc(t, f"{f.split('/')[-2]}_{i}", f"{r['premise']}\nQuestion: {r['hypothesis']} True, False, or Neither?\nAnswer:", ["True", "Neither", "False"], int(r["label"]), f.split("/")[-2] if "test_r" in f.split("/")[-2] else os.path.basename(f)[:7]) for i, (f, r) in enumerate(pq_rows(F("anli")))]
@ad("wic")
def _(t): return [mc(t, i, f"Sentence 1: {r['sentence1']}\nSentence 2: {r['sentence2']}\nQuestion: Is the word '{r['word']}' used in the same way in the two sentences above?\nAnswer:", ["no", "yes"], int(r["label"])) for i, (_, r) in enumerate(pq_rows(F("wic"))) if int(r["label"]) >= 0]
@ad("lambada")
def _(t): return [gen(t, i, r["text"].rsplit(" ", 1)[0], r["text"].rsplit(" ", 1)[1], "", "last_word") for i, (_, r) in enumerate(pq_rows(F("lambada")))]
@ad("belebele")
def _(t): return [mc(t, f"{r.get('dialect', '')}_{i}", r["question"], [r[f"mc_answer{k}"] for k in range(1, 5)], int(r["correct_answer_num"]) - 1, r.get("dialect") or ("zho_Hans" if "zho" in f else "eng_Latn"), r["flores_passage"]) for i, (f, r) in enumerate(pq_rows(F("belebele")))]
@ad("cmmlu")
def _(t):
    out = []; z = glob.glob(f"{RAW}/cmmlu/**/*.zip", recursive=True)
    if z:
        with zipfile.ZipFile(z[0]) as zf:
            for n in zf.namelist():
                if ("/test/" in n or n.startswith("test/")) and n.endswith(".csv"):
                    sub = os.path.basename(n)[:-4]
                    for i, r in enumerate(csv.DictReader(io.TextIOWrapper(zf.open(n), encoding="utf-8"))):
                        out.append(mc(t, f"{sub}_{i}", r["Question"], [r[k] for k in "ABCD"], L4.index(r["Answer"].strip()), sub))
    else:
        for i, (f, r) in enumerate(pq_rows(F("cmmlu"))):
            out.append(mc(t, i, r["Question"], [r[k] for k in "ABCD"], L4.index(r["Answer"].strip()), f.split("/")[-2]))
    return out
@ad("ceval")
def _(t): return [mc(t, f"{f.split('/')[-2]}_{r['id']}", r["question"], [r[k] for k in "ABCD"], L4.index(r["answer"]), f.split("/")[-2] if "val" not in f.split("/")[-2] else f.split("/")[-3]) for f, r in pq_rows(F("ceval"))]
@ad("c3")
def _(t):
    out = []
    for i, (f, r) in enumerate(pq_rows(F("c3"))):
        doc = "\n".join(r["documents"]) if isinstance(r.get("documents"), list) else r.get("context", "")
        qs = r.get("questions") or {}
        if isinstance(qs, dict) and qs.get("question"):
            for j, (q, ch, a) in enumerate(zip(qs["question"], qs["choice"], qs["answer"])):
                out.append(mc(t, f"{i}_{j}", q, ch, list(ch).index(a), "dialog" if "dialog" in f else "mixed", doc))
    return out
@ad("cmrc2018")
def _(t): return [gen(t, r["id"], f"{r['context']}\n\n问题：{r['question']}\n答案：", list(r["answers"]["text"])) for _, r in pq_rows(F("cmrc2018"))]
@ad("cluewsc")
def _(t): return [mc(t, r.get("idx", i), f"{r['text']}\n问题：句中的“{r['target']['span2_text']}”指的是“{r['target']['span1_text']}”吗？\n答案：", ["否", "是"], 1 - int(r["label"]) if r.get("label") in (0, 1) else 0) for i, (_, r) in enumerate(pq_rows(F("cluewsc")))]
@ad("ocnli")
def _(t): return [mc(t, r.get("idx", i), f"{r['sentence1']}\n问题：{r['sentence2']} 对、错、还是不确定？\n答案：", ["对", "不确定", "错"], int(r["label"])) for i, (_, r) in enumerate(pq_rows(F("ocnli"))) if int(r["label"]) >= 0]
@ad("afqmc")
def _(t): return [mc(t, r.get("idx", i), f"句子一：{r['sentence1']}\n句子二：{r['sentence2']}\n问题：这两句话意思相同吗？\n答案：", ["不同", "相同"], int(r["label"])) for i, (_, r) in enumerate(pq_rows(F("afqmc"))) if int(r["label"]) >= 0]
@ad("chinese_simpleqa")
def _(t): return [gen(t, r.get("id", i), r["question"], r["answer"], r.get("primary_category")) for i, (_, r) in enumerate(pq_rows(F("chinese_simpleqa")))]
@ad("wikitext103")
def _(t):
    txt = "".join(r["text"] for _, r in pq_rows(F("wikitext103"))); arts = re.split(r"\n (?== [^=])", txt)
    return [dict(id=f"{t}:{i}", task=t, type="lm", category="", text=a.strip()) for i, a in enumerate(arts) if len(a.strip()) > 500]


# --- batch 2 ---------------------------------------------------------------------------
@ad("simpleqa_verified")
def _(t): return [gen(t, r.get("original_index", i), r["problem"], r["answer"], r.get("topic")) for i, (_, r) in enumerate(pq_rows(F("simpleqa_verified")))]
@ad("gsm1k")
def _(t):
    import pyarrow as pa
    out = []
    for f in glob.glob(f"{RAW}/gsm1k/**/*.arrow", recursive=True):
        for i, r in enumerate(pa.ipc.open_stream(open(f, "rb")).read_all().to_pylist()):
            out.append(gen(t, i, r["question"], str(r["answer"]).split("####")[-1].strip().replace(",", ""), "", "number"))
    return out
@ad("bbeh")
def _(t):
    out = []
    for f in glob.glob(f"{RAW}/bbeh/**/*.json", recursive=True):
        for i, r in enumerate(json.load(open(f))):
            out.append(gen(t, f"{r.get('task', '')}_{i}", r["input"], r.get("target", r.get("answer", "")), r.get("task")))
    return out
@ad("global_mmlu")
def _(t):
    out = []
    for f, r in pq_rows(F("global_mmlu")):
        lang = f.split("/")[-2]
        out.append(mc(t, f"{lang}_{r['sample_id']}", r["question"], [r["option_a"], r["option_b"], r["option_c"], r["option_d"]], L4.index(r["answer"].strip()), f"{lang}|{r['subject']}"))
    return out
@ad("bigcodebench")
def _(t): return [code(t, r["task_id"], r["complete_prompt"], r["test"], r.get("entry_point", "task_func")) for _, r in pq_rows(F("bigcodebench"))]
@ad("livecodebench")
def _(t):
    out = []
    for f, r in pq_rows(F("livecodebench")):
        out.append(dict(id=f"{t}:{r.get('question_id')}", task=t, type="code", category=f"{r.get('platform')}|{r.get('difficulty')}", prompt=r.get("question_content", ""),
                        tests=r.get("public_test_cases", ""), entry_point="", lang="python", contest_date=str(r.get("contest_date", ""))))
    return out


def strata_key(r):
    return r.get("category") or ""


def choose_subset(items, task):
    n = len(items)
    if n <= FULL_MAX: return items, dict(method="full", se_pts=round(100 * math.sqrt(0.25 / max(1, n)), 2))
    target = min(n, math.ceil(0.25 / (SE_TARGET ** 2 + 0.25 / n)))                 # finite-population SE <= 1.0 point at p=0.5
    groups = collections.defaultdict(list)
    for r in items: groups[strata_key(r)].append(r)
    alloc = {g: max(1, round(target * len(v) / n)) for g, v in groups.items()}
    lens = sorted(len(json.dumps(r, ensure_ascii=False)) for r in items); dec = [lens[int(len(lens) * q / 10)] for q in range(1, 10)]

    def profile(rs):
        c = collections.Counter(strata_key(r) for r in rs); a = collections.Counter(r.get("answer", -1) for r in rs)
        d = collections.Counter(sum(len(json.dumps(r, ensure_ascii=False)) > x for x in dec) for r in rs); m = len(rs)
        return {("s", k): v / m for k, v in c.items()} | {("a", k): v / m for k, v in a.items()} | {("d", k): v / m for k, v in d.items()}
    P = profile(items); best = None
    for k in range(K):
        rnd = random.Random(SEED * 1000 + k); pick = []
        for g, v in groups.items(): pick += rnd.sample(v, min(len(v), alloc[g]))
        Q = profile(pick); dev = max(abs(P.get(x, 0) - Q.get(x, 0)) for x in set(P) | set(Q))
        if best is None or dev < best[0]: best = (dev, k, pick)
    dev, k, pick = best
    se = 100 * math.sqrt(0.25 / len(pick) * (1 - len(pick) / n))
    return sorted(pick, key=lambda r: r["id"]), dict(method="stratified_best_of_K", strata=len(groups), draw=k, max_marginal_dev=round(dev, 4), se_pts=round(se, 2))


def main():
    os.makedirs(f"{R}/full", exist_ok=True); os.makedirs(f"{R}/subset", exist_ok=True); man = {}
    for t, fn in A.items():
        try:
            items = fn(t)
        except Exception as e:
            man[t] = dict(error=f"{type(e).__name__}: {str(e)[:160]}"); print("ERR", t, man[t]["error"], flush=True); continue
        if not items: man[t] = dict(error="no items (not downloaded?)"); print("EMPTY", t, flush=True); continue
        with open(f"{R}/full/{t}.jsonl", "w") as fo:
            for r in items: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        sub, info = choose_subset(items, t) if items[0]["type"] != "lm" else (items[:400], dict(method="first_400_articles"))
        with open(f"{R}/subset/{t}.jsonl", "w") as fo:
            for r in sub: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        man[t] = dict(type=items[0]["type"], n_full=len(items), n_subset=len(sub), **info); print("OK", t, man[t], flush=True)
    # quick512: S-priority, loglik-scorable or short-answer tasks, equal allocation, stratified inside each task
    Q = ["hellaswag", "arc_challenge", "arc_easy", "piqa", "winogrande", "boolq", "openbookqa", "sciq", "mmlu", "mmlu_pro", "triviaqa", "gsm8k",
         "race", "lambada", "cmmlu", "ceval"]
    per = 512 // len(Q); quick = []
    for t in Q:
        p = f"{R}/subset/{t}.jsonl"
        if not os.path.exists(p): continue
        rs = [json.loads(l) for l in open(p)]; groups = collections.defaultdict(list)
        for r in rs: groups[strata_key(r)].append(r)
        rnd = random.Random(SEED); order = sorted(groups); pick = []
        while len(pick) < min(per, len(rs)):                     # round-robin over strata -> category-balanced
            for g in order:
                if groups[g] and len(pick) < per: pick.append(groups[g].pop(rnd.randrange(len(groups[g]))))
        quick += pick
    with open(f"{R}/quick512.jsonl", "w") as fo:
        for r in quick: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    man["_quick512"] = dict(n=len(quick), tasks=Q, per_task=per)
    json.dump(man, open(f"{R}/SUITE_MANIFEST.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
