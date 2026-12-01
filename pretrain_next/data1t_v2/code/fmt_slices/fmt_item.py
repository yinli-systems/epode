#!/usr/bin/env python3
"""fmt_item.py - the Item contract shared by every task source of the fmt_follow / concise_reason slices (2026-12-01).

A task source (programmatic generator or HF train-split adapter) yields Items. An Item carries ONLY the task and its verified gold
answer plus (optionally) a concise derivation. It never contains an answer-format instruction: the builder (build_fmt_slices.py)
adds the instruction, renders the reply in the requested format and re-parses it with the format-specific parser.

Item fields
  task        "<family>.<subtask>", e.g. "logic.kinship", "math.percent", "code.output"   (stable identifiers, ascii)
  family      one of FAMILIES (task-type breakdown in the report)
  lang        "en" | "zh"   (language of question, choices and steps; zh items are written natively in Chinese)
  question    full task text: context / passage / table / code + the question itself. NO format instruction ("answer with a
              letter", "put it in a box", "give a number only", "Answer:"), no "Let's think step by step", no trailing "Answer:".
  choices     None, or a list of 2-10 option texts WITHOUT labels (the builder adds "(A)" / "A." / "A)" labels in many styles).
              When choices is set, atype must be "mc" and gold is the 0-based index of the correct option.
  atype       "num"      gold = canonical number string: "42", "-7", "3.25", "1200" (no thousands separators); fractions -> use "math"
              "math"     gold = LaTeX / plain expression string checked by math_verify ("\\frac{7}{2}", "2\\sqrt{3}", "x=4", "(1,2)")
              "mc"       gold = int index into choices
              "yesno"    gold = bool
              "tf"       gold = bool (True/False statement verdict)
              "tfu"      gold = "True" | "False" | "Unknown"   (open-world deduction, FOLIO / ProofWriter style)
              "text"     gold = short string (<= 60 chars, single line); compared after normalisation; extra accepted strings in aliases
              "list"     gold = list of short strings; list_ordered says whether order matters
              "json"     gold = dict with str keys and scalar / list values (the builder states the schema in the instruction)
              "table"    gold = {"columns": [...], "rows": [[...], ...]}  (cell values str or number)
              "code_out" gold = exact text a program prints (may be multi-line; trailing whitespace stripped per line)
  gold        see atype
  aliases     optional list of alternative accepted strings for "text" (e.g. ["mother's brother"] for "uncle")
  list_ordered bool, only for "list"
  unit        optional unit of a "num" answer ("km", "dollars", "cm^2", "元", "千米", "个"); gold itself has no unit
  steps       list of concise reasoning steps in `lang` that derive the answer (may be empty when no derivation is available).
              Rules: each step <= ~45 words (zh <= ~90 chars), at most 12 steps, no filler ("Let's think", "Wait", "Hmm",
              "let me double-check", "我们来想一想"), no self-correction loops, no restating the whole question. The final
              step may mention the answer value in words, but never uses final-answer scaffolding ("The answer is", "Answer:",
              "\\boxed", "答案是", "答案：") - the builder appends the formatted final answer.
  difficulty  "easy" (one-line answer is the right behaviour) | "medium" | "hard"
  source      dataset / generator name ("gen_logic", "gsm8k_train", ...)
  license     licence string of the source ("generated" for programmatic items)
  meta        free dict (parameters, original id, ...). Must be JSON-serialisable.

Generator module contract (gen_*.py):
  GENERATORS = {"<task>": dict(fn=callable(rng: random.Random, lang: str) -> Item | None, langs=("en", "zh"), weight=float)}
  - fn must use only the rng it is given (no global random state) so worker processes can seed independently;
  - return None to reject an instance (ambiguous, degenerate); the caller retries;
  - every gold answer is computed by program and the instance is checked for uniqueness where relevant.
"""
import json, re

FAMILIES = ("math_grade", "math_comp", "mc_knowledge", "mc_science", "logic_deduction", "kinship", "reading", "commonsense_yesno",
            "algorithmic", "code_io", "table", "puzzle", "string")
ATYPES = ("num", "math", "mc", "yesno", "tf", "tfu", "text", "list", "json", "table", "code_out")
BANNED_STEP = re.compile(r"(?i)\b(wait|hmm+|let me (re)?check|let me reconsider|let's think|actually, no|double-check)\b|让我们想一想|等一下|嗯，|再检查一下|\\boxed|"
                         r"\bthe (final )?answer is\b|^answer\s*:|答案是|答案：|<think>|</think>|<\|")
HAN = re.compile(r"[一-鿿]")


def item(task, family, lang, question, atype, gold, steps=(), choices=None, difficulty="medium", source="gen", license="generated",
         unit=None, aliases=None, list_ordered=None, meta=None):
    """convenience constructor; returns a plain dict"""
    d = dict(task=task, family=family, lang=lang, question=question, atype=atype, gold=gold, steps=list(steps), choices=choices,
             difficulty=difficulty, source=source, license=license, meta=meta or {})
    if unit: d["unit"] = unit
    if aliases: d["aliases"] = list(aliases)
    if list_ordered is not None: d["list_ordered"] = bool(list_ordered)
    return d


def validate(it):
    """return '' if the Item satisfies the contract, else the reason"""
    try:
        if it["family"] not in FAMILIES: return "family"
        if it["atype"] not in ATYPES: return "atype"
        if it["lang"] not in ("en", "zh"): return "lang"
        q = it["question"]
        if not isinstance(q, str) or len(q.strip()) < 8: return "question"
        if re.search(r"<\|[a-zA-Z_0-9/]+\|>", q): return "special_token"
        if it["lang"] == "zh" and len(HAN.findall(q)) < 4: return "zh_question_not_chinese"
        a, g = it["atype"], it["gold"]
        if it.get("choices") is not None:
            if a != "mc" or not (2 <= len(it["choices"]) <= 10) or not isinstance(g, int) or not (0 <= g < len(it["choices"])): return "choices"
            if len(set(map(str, it["choices"]))) != len(it["choices"]): return "dup_choices"
        elif a == "mc": return "mc_without_choices"
        if a in ("yesno", "tf") and not isinstance(g, bool): return "gold_bool"
        if a == "tfu" and g not in ("True", "False", "Unknown"): return "gold_tfu"
        if a == "num":
            if not isinstance(g, str) or not re.fullmatch(r"-?\d+(\.\d+)?", g): return "gold_num"
        if a == "text" and (not isinstance(g, str) or not g.strip() or "\n" in g or len(g) > 60): return "gold_text"
        if a == "list" and (not isinstance(g, list) or not g or "list_ordered" not in it): return "gold_list"
        if a == "json" and not isinstance(g, dict): return "gold_json"
        if a == "table" and not (isinstance(g, dict) and g.get("columns") and isinstance(g.get("rows"), list)): return "gold_table"
        if a == "code_out" and not isinstance(g, str): return "gold_code_out"
        st = it.get("steps") or []
        if len(st) > 14: return "too_many_steps"
        for s in st:
            if not isinstance(s, str) or not s.strip(): return "empty_step"
            if BANNED_STEP.search(s): return "banned_step_phrase"
            if len(s) > (200 if it["lang"] == "zh" else 400): return "long_step"
        json.dumps(it, ensure_ascii=False)
    except Exception as e:  # noqa
        return "exception:" + type(e).__name__
    return ""
