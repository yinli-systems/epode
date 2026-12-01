"""fmt_families.py - registry of answer-format families.

choose_spec(item, family, rng, slice_name) decides whether a family fits an Item and fixes its parameters
(label words, final-line pattern, list separator, JSON key, budget N ...). instruction(spec, rng) fills a template
from fmt_templates.json. Rendering is in fmt_render.py, strict parsing in fmt_parse.py.
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
TPL = json.load(open(os.path.join(HERE, "fmt_templates.json"), encoding="utf-8"))
T = TPL["families"]

PH_LINE = dict(en=["Answer: {a}", "Final answer: {a}", "ANSWER: {a}", "Final Answer: {a}", "Result: {a}"],
               zh=["答案：{a}", "最终答案：{a}", "答：{a}", "结果：{a}", "【答案】{a}"])
PH_IS = dict(en=["The answer is {a}.", "So the answer is {a}.", "Therefore, the answer is {a}.", "The final answer is {a}.", "Thus the answer is {a}."],
             zh=["答案是{a}。", "所以答案是{a}。", "因此，答案为{a}。", "最终答案是{a}。", "综上，答案是{a}。"])
PH_SHOW = dict(en=["X", "X", "<answer>", "[answer]"], zh=["X", "X", "<答案>"])
BOX_LINE = dict(en=["\\boxed{%s}", "The answer is $\\boxed{%s}$.", "So the final answer is $\\boxed{%s}$.", "Therefore, $\\boxed{%s}$.", "$\\boxed{%s}$"],
                zh=["\\boxed{%s}", "答案为 $\\boxed{%s}$。", "所以最终答案是 $\\boxed{%s}$。", "因此答案是 $\\boxed{%s}$。", "$\\boxed{%s}$"])
VOCAB = dict(yesno=dict(en=[("Yes", "No"), ("yes", "no"), ("YES", "NO")], zh=[("是", "否"), ("对", "错")]),
             tf=dict(en=[("True", "False"), ("true", "false"), ("Correct", "Incorrect")], zh=[("正确", "错误"), ("对", "错")]),
             tfu=dict(en=[("True", "False", "Uncertain"), ("True", "False", "Unknown")], zh=[("正确", "错误", "不确定"), ("对", "错", "无法判断")]))
LABEL_CLAUSE = dict(en=[" Use {V}.", " (Answer {V}.)", " The answer must be {V}.", " Answer with {V}."],
                    zh=["（答案为{V}）", "判断结果用{V}表示。", "答案只能是{V}。", "（用{V}作答）"])
TAGS = dict(en=[("<answer>", "</answer>"), ("<final>", "</final>"), ("[ANSWER]", "[/ANSWER]"), ("<result>", "</result>"), ("[[", "]]")],
            zh=[("<answer>", "</answer>"), ("<答案>", "</答案>"), ("[ANSWER]", "[/ANSWER]"), ("【", "】")])
SEPS = dict(en=[(", ", "separated by commas"), ("; ", "separated by semicolons"), ("\n", "one per line"), ("num", "as a numbered list (1., 2., ...)")],
            zh=[("、", "用顿号（、）分隔"), ("，", "用中文逗号分隔"), ("\n", "每行一个"), ("num", "用编号列表（1. 2. ……）")])
MARKS = dict(en=[("num", "a numbered list"), ("step", "lines starting with \"Step 1:\", \"Step 2:\", ..."), ("dash", "bullet points starting with \"- \"")],
             zh=[("num", "编号列表（1. 2. ……）"), ("zhstep", "“第1步：”“第2步：”这样的格式"), ("dash", "以“- ”开头的要点")])
PFX = dict(en=["Solution:", "Reasoning:", "Explanation:", "Working:"], zh=["解：", "分析：", "思路：", "解答如下。"])
INLINE = ("num", "math", "mc", "yesno", "tf", "tfu", "text", "list")
REPORT_FAMILY = {"number_unit": "number", "code_block_reason": "code_block", "c_lower": "constraint", "c_upper": "constraint",
                 "c_nocomma": "constraint", "c_prefix": "constraint", "c_quote": "constraint", "budget_words": "budget_len",
                 "budget_chars": "budget_len"}
FMT_FAMILIES = ["boxed", "answer_is", "answer_line", "letter", "json", "label", "label_first", "number", "list", "explain_n",
                "answer_only", "steps_then_answer", "md_table", "code_block", "tags", "constraint"]
REASON_CONTAINERS = ["boxed", "answer_is", "answer_line", "tags", "json"]


def pick(rng, xs):
    return xs[rng.randrange(len(xs))]


def vocab_text(v, lang):
    q = [f"\"{x}\"" for x in v] if lang == "en" else [f"“{x}”" for x in v]
    if lang == "en":
        return " or ".join(q) if len(q) == 2 else ", ".join(q[:-1]) + ", or " + q[-1]
    return "或".join(q) if len(q) == 2 else "、".join(q[:-1]) + "或" + q[-1]


def has_reasoning(it):
    return bool(it.get("steps")) or bool((it.get("rationale") or "").strip())


def choose_spec(it, fam, rng, slice_name):
    """spec dict or None. In concise_reason every spec carries reasoning (except easy one-liners)."""
    a, lang, steps = it["atype"], it["lang"], it.get("steps") or []
    R = has_reasoning(it); B = slice_name == "concise_reason"; easy = it.get("difficulty") == "easy"
    sp = dict(fam=fam, lang=lang, atype=a)
    if a == "mc": sp["mcstyle"] = pick(rng, ["B", "B", "(B)"])
    if a in VOCAB: sp["vocab"] = list(pick(rng, VOCAB[a][lang]))
    if a == "list": sp["sep"], sp["sepdesc"] = pick(rng, SEPS[lang])
    multiline_list = a == "list" and sp.get("sep") in ("\n", "num")
    if a == "num" and it.get("unit"): sp["unit"] = it["unit"]
    if fam in ("boxed", "answer_is", "answer_line", "tags"):
        if a not in INLINE or multiline_list or (fam == "boxed" and a == "list"): return None
        if fam == "boxed" and a == "text" and re.search(r"[{}\\]", it["gold"]): return None
        if fam == "answer_is" and a in ("text", "list", "math") and re.search(r"[.!?。！？]$", str(it["gold"][-1] if a == "list" else it["gold"])): return None
        if a == "num" and it.get("unit") and fam in ("answer_is", "answer_line") and rng.random() < 0.35: sp["with_unit"] = True
        if fam == "answer_is": sp["ph"] = pick(rng, PH_IS[lang])
        if fam == "answer_line": sp["ph"] = pick(rng, PH_LINE[lang])
        if fam == "boxed": sp["boxline"] = pick(rng, BOX_LINE[lang])
        if fam == "tags": sp["open"], sp["close"] = pick(rng, TAGS[lang])
        if B and not R and not easy: return None
        sp["reason"] = R and (B or rng.random() < 0.55)
        sp["rstyle"] = pick(rng, ["prose", "prose", "lines"])
        return sp
    if B and fam not in ("explain_n", "steps_then_answer", "label_first", "json", "code_block", "constraint"): return None
    if fam == "letter": return dict(sp, reason=False) if a == "mc" else None
    if fam == "label": return dict(sp, reason=False) if a in VOCAB else None
    if fam == "label_first":
        if a not in VOCAB or not steps or len(steps) > 3: return None
        return dict(sp, reason=True, rstyle="prose")
    if fam == "number":
        if a != "num": return None
        if it.get("unit") and rng.random() < 0.5: sp.update(fam="number_unit", with_unit=True)
        return dict(sp, reason=False)
    if fam == "list": return dict(sp, reason=False) if a == "list" else None
    if fam == "json":
        if a == "code_out" or (a == "table" and len(it["gold"]["rows"]) > 15): return None
        sp["reason"] = False
        if a not in ("json", "table"):
            sp["key"] = pick(rng, ["answer", "choice"] if a == "mc" else ["answer", "label", "verdict"] if a in VOCAB else
                             ["answer", "items"] if a == "list" else ["answer", "answer", "final_answer", "result"])
            if a in ("yesno", "tf") and rng.random() < 0.3: sp["json_bool"] = True
            if a == "num" and it.get("unit") and rng.random() < 0.3: sp["json_unit"] = True
            short_rat = bool(steps) or len(it.get("rationale") or "") < 900
            if R and short_rat and (B or rng.random() < 0.3): sp.update(json_reason=True, reason=True)
        return None if B and not sp.get("json_reason") else sp
    if fam == "explain_n":
        if a not in INLINE or not steps or multiline_list: return None
        return dict(sp, N=None, ph=pick(rng, PH_LINE[lang]), reason=True, rstyle="prose")      # N set by the builder after counting
    if fam == "answer_only":
        if a not in INLINE or (a == "math" and len(it["gold"]) > 40) or multiline_list: return None
        return dict(sp, reason=False)
    if fam == "steps_then_answer":
        if a not in INLINE or len(steps) < 2 or multiline_list: return None
        m, d = pick(rng, MARKS[lang])
        return dict(sp, mark=m, markdesc=d, ph=pick(rng, PH_LINE[lang]), reason=True, rstyle="list")
    if fam == "md_table":
        if a == "table" and len(it["gold"]["rows"]) <= 15: sp["cols"] = list(it["gold"]["columns"])
        elif a == "json" and all(not isinstance(v, (list, dict)) for v in it["gold"].values()):
            sp["cols"] = list(pick(rng, [("Name", "Answer"), ("Item", "Value")] if lang == "en" else [("名称", "答案"), ("项目", "结果")]))
        elif a == "list":
            sp["cols"] = (["Rank", "Item"] if lang == "en" else ["序号", "内容"]) if it.get("list_ordered") else (["Item"] if lang == "en" else ["内容"])
        else: return None
        return dict(sp, reason=False)
    if fam == "code_block":                      # templates speak of program output: code tasks only
        if not it["task"].startswith("code_io") or a not in ("code_out", "num", "text"): return None
        sp["reason"] = bool(steps) and (B or rng.random() < 0.4)
        if B and not sp["reason"]: return None
        if sp["reason"]: sp.update(fam="code_block_reason", rstyle="prose")
        return dict(sp, fence=pick(rng, ["```", "```", "```text"]))
    if fam == "constraint":
        if a not in ("num", "yesno", "tf", "tfu", "text", "mc"): return None
        c = pick(rng, ["c_nocomma", "c_prefix", "c_quote"] + (["c_lower", "c_upper"] if lang == "en" else []))
        if c in ("c_lower", "c_upper") and (a == "mc" or re.search(r"[\\$]|\b[a-zA-Z]\s*[=+*/^-]|[=+*/^-]\s*[a-zA-Z]\b", it["question"] + " ".join(steps))): return None
        ph = pick(rng, PH_LINE[lang])
        if c == "c_lower": ph = ph.lower()
        if c == "c_upper": ph = ph.upper().replace("{A}", "{a}")
        sp.update(fam=c, ph=ph, case_insensitive=c in ("c_lower", "c_upper"), rstyle="prose")
        if c == "c_prefix": sp["pfx"] = pick(rng, PFX[lang])
        short_rat = bool(steps) or len(it.get("rationale") or "") < 900
        sp["reason"] = R and short_rat and (B or c == "c_prefix" or rng.random() < 0.6)
        if c == "c_prefix" and not sp["reason"]: return None          # a "Solution:" prefix needs a solution after it
        return None if B and not sp["reason"] and not easy else sp
    return None


def budget_spec(base, kind, rng):
    """attach an explicit length budget (concise_reason). kind: budget_words | budget_chars | budget_steps | budget_sent | brief"""
    s = dict(base); s["budget"] = kind
    if kind == "budget_steps": s.update(rstyle="list", mark=pick(rng, ["num", "num", "zhstep"] if s["lang"] == "zh" else ["num", "num", "step"]))
    return s


def _fill(t, spec, rng, force_x):
    lang = spec["lang"]; rep = {}
    if "ph" in spec: rep["{PH}"] = spec["ph"].replace("{a}", "X" if force_x else pick(rng, PH_SHOW[lang]))
    if spec.get("vocab"): rep["{V}"] = vocab_text(spec["vocab"], lang)
    if "_schema" in spec: rep["{SCHEMA}"] = spec["_schema"]
    if "sepdesc" in spec: rep["{SEP}"] = spec["sepdesc"]
    if "markdesc" in spec: rep["{MARK}"] = spec["markdesc"]
    if "cols" in spec: rep["{COLS}"] = " | ".join(spec["cols"]) if rng.random() < 0.5 else ", ".join((f"\"{c}\"" if lang == "en" else f"“{c}”") for c in spec["cols"])
    if "open" in spec: rep["{OPEN}"], rep["{CLOSE}"] = spec["open"], spec["close"]
    if "unit" in spec: rep["{UNIT}"] = spec["unit"]
    rep["{EX}"] = "(X)" if spec.get("mcstyle") == "(B)" else "X"
    if "pfx" in spec: rep["{PFX}"] = spec["pfx"]
    if spec.get("N") is not None: rep["{N}"] = str(spec["N"])
    for k, v in rep.items(): t = t.replace(k, v)
    return t


def instruction(spec, rng, fam_key=None):
    """returns (instruction text, template id)"""
    fam = fam_key or spec["fam"]; lang = spec["lang"]; pool = T[fam][lang]; i = rng.randrange(len(pool)); raw = pool[i]
    force_x = bool(re.search(r"X is your|replacing X|replace X|X 为|X 换成|X filled", raw))
    t = _fill(raw, spec, rng, force_x); add = []
    if lang == "en":
        t = re.sub(r"\b1 (sentence|step|word)s\b", r"1 \1", t)
    if fam_key is not None:                      # budget / brief lead-ins carry no answer-form clauses
        return t, f"{fam}:{lang}:{i}"
    if spec.get("vocab") and "{V}" not in raw and fam not in ("json",):
        add.append(pick(rng, LABEL_CLAUSE[lang]).replace("{V}", vocab_text(spec["vocab"], lang)))
    if spec.get("atype") == "mc" and fam not in ("letter", "json", "label"):
        if spec.get("mcstyle") == "(B)":
            add.append(pick(rng, [" Write the option letter in parentheses, e.g. (X).", " Give the option as a letter in parentheses."]) if lang == "en" else pick(rng, ["选项字母写成 (X) 的形式。", "选项字母加括号，如 (X)。"]))
        else:
            add.append(pick(rng, [" Give the option letter as the answer.", " The answer should be the letter of the option."]) if lang == "en" else pick(rng, ["答案写选项字母。", "答案用选项字母表示。"]))
    if spec.get("with_unit") and fam != "number_unit":
        add.append(pick(rng, [" Include the unit.", " Write the unit after the number."]) if lang == "en" else pick(rng, ["答案要带单位。", "数字后写上单位。"]))
    if spec.get("atype") == "list" and fam in ("boxed", "answer_is", "answer_line", "tags", "explain_n", "steps_then_answer", "answer_only") and "sepdesc" in spec:
        add.append((" List the items " + spec["sepdesc"] + ".") if lang == "en" else ("各项" + spec["sepdesc"] + "。"))
    if add and re.search(r"[\w\]>)]$", t.rstrip()):                # both languages (zh "结果：X数字后…" was glued before 2026-12-01 15:00)
        t = t.rstrip() + "\n" + "".join(add).strip()             # template ends with the bare pattern: start clauses on a new line
    elif lang == "en": t = t.rstrip() + "".join(add)
    else: t = t + "".join(x.strip() for x in add)
    return t, f"{fam}:{lang}:{i}"


def json_schema_text(it, spec):
    a, g = it["atype"], it["gold"]
    if a == "json":
        return "{" + ", ".join(f"\"{k}\": " + ("<number>" if isinstance(v, (int, float)) and not isinstance(v, bool) else "\"...\"") for k, v in g.items()) + "}"
    if a == "table":
        return "{\"rows\": [{" + ", ".join(f"\"{c}\": ..." for c in g["columns"]) + "}, ...]}"
    k = spec["key"]
    if a == "num": body = f"\"{k}\": <number>" + (", \"unit\": \"<unit>\"" if spec.get("json_unit") else "")
    elif a == "mc": body = f"\"{k}\": \"<letter>\""
    elif a in ("yesno", "tf") and spec.get("json_bool"): body = f"\"{k}\": true | false"
    elif a in VOCAB: body = f"\"{k}\": " + " | ".join(f"\"{x}\"" for x in spec["vocab"])
    elif a == "list": body = f"\"{k}\": [\"...\", ...]"
    else: body = f"\"{k}\": \"...\""
    return "{" + ("\"reasoning\": \"<brief explanation>\", " if spec.get("json_reason") else "") + body + "}"
