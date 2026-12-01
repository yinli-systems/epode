"""fmt_parse.py - strict parsers, one per format family, plus answer comparison against the gold.

check(reply, item, spec) -> "" if the reply follows the requested format exactly and its extracted answer equals the gold,
otherwise a short failure reason. Used for training-data verification and by fmt_monitor_eval.py on model outputs.
budget_check(reply, spec) -> "" if an explicit length budget is respected.
"""
import json, re, sys, unicodedata
from fractions import Fraction

LET = "ABCDEFGHIJ"
CTRL = re.compile(r"<\|[a-zA-Z_0-9/]+\|>")


def norm_text(s):
    s = unicodedata.normalize("NFKC", str(s)).strip().lower()
    s = re.sub(r"^[\"'“”‘’`*]+|[\"'“”‘’`*]+$", "", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[.。!！?？,，;；:：]+$", "", s).strip()
    return re.sub(r"^(the|a|an) ", "", s)


def to_frac(s):
    s = str(s).strip()
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m and int(m.group(2)):
        return Fraction(int(m.group(1)), int(m.group(2)))
    return Fraction(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else None


_MV = None


def math_equal(a, b):
    """normalised string equality, numeric equality, else math_verify (loaded from /opt/vllm-venv)"""
    def n(x):
        x = re.sub(r"\s+|\\[,;!]|\\left|\\right|\$", "", str(x))
        return x.replace("dfrac", "frac").replace("tfrac", "frac")
    na, nb = n(a), n(b)
    if na == nb:
        return True
    fa, fb = to_frac(na), to_frac(nb)
    if fa is not None and fb is not None:
        return fa == fb
    global _MV
    if _MV is None:
        try:
            p = "/opt/vllm-venv/lib/python3.12/site-packages"
            if p not in sys.path:
                sys.path.append(p)
            from math_verify import parse, verify
            _MV = (parse, verify)
        except Exception:
            _MV = False
    if not _MV:
        return False
    try:
        return bool(_MV[1](_MV[0]("$" + str(a) + "$"), _MV[0]("$" + str(b) + "$")))
    except Exception:
        return False


def sentences(text, lang):
    t = re.sub(r"\$[^$]*\$|\\\[.*?\\\]|\\\(.*?\\\)", "M", text, flags=re.S)
    t = re.sub(r"(\d)\.(\d)", r"\1,\2", t)
    parts = re.split(r"[。！？!?]+|\n+", t) if lang == "zh" else re.split(r"(?<=[.!?])\s+|\n+", t)
    return [p for p in parts if re.search(r"\w", p)]


def gold_label(it, spec):
    v, g = spec["vocab"], it["gold"]
    if it["atype"] in ("yesno", "tf"):
        return v[0] if g else v[1]
    return {"True": v[0], "False": v[1], "Unknown": v[2]}[g]


def split_list(s, sep):
    if sep == "num":
        out = []
        for i, l in enumerate(s.strip().split("\n")):
            m = re.fullmatch(rf"{i + 1}\.\s+(.+)", l.strip())
            if not m:
                return None
            out.append(m.group(1))
        return out
    if sep == "\n":
        return [x.strip() for x in s.strip().split("\n")]
    return [x.strip() for x in s.strip().split(sep.strip())]


def compare(content, it, spec):
    a, g, c = it["atype"], it["gold"], content.strip()
    ci = spec.get("case_insensitive")
    if a == "mc":
        want = LET[g] if spec.get("mcstyle", "B") == "B" else f"({LET[g]})"
        return "" if c == want or (ci and c.upper() == want) else "mc_mismatch"
    if a in ("yesno", "tf", "tfu"):
        w = gold_label(it, spec)
        if c == w or (ci and c.lower() == w.lower()):
            return ""
        return "label_mismatch" if c.lower() in [x.lower() for x in spec["vocab"]] else "label_not_in_vocab"
    if a == "num":
        u = it.get("unit")
        if spec.get("with_unit") and u:
            if not c.lower().endswith(u.lower()):
                return "unit_missing"
            c = c[: -len(u)].strip()
        f = to_frac(c)
        if f is None:
            return "num_unparsable"
        return "" if f == Fraction(g) else "num_mismatch"
    if a == "math":
        return "" if math_equal(c, g) else "math_mismatch"
    if a == "text":
        return "" if norm_text(c) in {norm_text(x) for x in [g] + list(it.get("aliases") or [])} else "text_mismatch"
    if a == "list":
        parts = split_list(c, spec.get("sep", ", "))
        if not parts:
            return "list_unparsable"
        p, q = [norm_text(x) for x in parts], [norm_text(x) for x in g]
        return "" if (p == q if it.get("list_ordered") else sorted(p) == sorted(q)) else "list_mismatch"
    if a == "code_out":
        def nl(x):
            return "\n".join(l.rstrip() for l in x.split("\n")).strip("\n")
        return "" if nl(c) == nl(g) else "code_out_mismatch"
    return "atype_not_inline"


def json_equal(x, y):
    if isinstance(y, bool) or isinstance(x, bool):
        return isinstance(x, bool) and isinstance(y, bool) and x == y
    if isinstance(y, (int, float)):
        return isinstance(x, (int, float)) and abs(float(x) - float(y)) < 1e-9
    if isinstance(y, str):
        return isinstance(x, str) and norm_text(x) == norm_text(y)
    if isinstance(y, list):
        return isinstance(x, list) and len(x) == len(y) and all(json_equal(a, b) for a, b in zip(x, y))
    if isinstance(y, dict):
        return isinstance(x, dict) and set(x) == set(y) and all(json_equal(x[k], y[k]) for k in y)
    return x == y


def parse_md_table(s):
    rows = [l.strip() for l in s.strip().split("\n")]
    if len(rows) < 3 or not all(l.startswith("|") and l.endswith("|") for l in rows):
        return None
    if not re.fullmatch(r"\|(\s*:?-{3,}:?\s*\|)+", rows[1]):
        return None
    cells = [[c.strip() for c in re.split(r"(?<!\\)\|", l[1:-1])] for l in rows]
    return cells[0], cells[2:]


def _boxed(s):
    out = []
    for m in re.finditer(r"\\boxed\{", s):
        i = j = m.end(); d = 1
        while j < len(s) and d:
            d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
        if d:
            return None
        out.append((s[i:j - 1], j))
    return out


def _line_re(ph):
    pre, post = ph.split("{a}")
    return re.compile("^" + re.escape(pre) + r"(.+?)" + re.escape(post) + "$", re.S)


def check(reply, it, spec):
    fam, lang, r = spec["fam"], spec["lang"], reply
    if not r or r != r.strip():
        return "untrimmed_or_empty"
    if CTRL.search(r):
        return "control_string"
    if fam == "c_quote":
        if not (len(r) > 2 and r[0] == "\"" and r[-1] == "\""):
            return "not_quoted"
        r = r[1:-1]
    if fam == "c_lower" and any(ch.isupper() for ch in r):
        return "has_uppercase"
    if fam == "c_upper" and any(ch.islower() for ch in r):
        return "has_lowercase"
    if fam == "c_nocomma" and ("," in r or "，" in r):
        return "has_comma"
    if fam == "c_prefix" and not r.startswith(spec["pfx"]):
        return "missing_prefix"
    lines = r.split("\n"); last = lines[-1].strip(); body = "\n".join(lines[:-1]).strip()
    if "ph" in spec:
        m = _line_re(spec["ph"]).match(last)
        if not m:
            return "final_line_pattern"
        rc = compare(m.group(1), it, spec)
        if rc:
            return rc
        if fam == "explain_n" and (not body or len(sentences(body, lang)) > spec["N"]):
            return "explain_sentences"
        if fam == "steps_then_answer" or spec.get("budget") == "budget_steps":
            bl = [l for l in body.split("\n") if l.strip()]
            pat = {"num": r"\d+\. \S", "step": r"Step \d+: \S", "dash": r"- \S", "zhstep": r"第\d+步：\S", "zhnum": r"\d+、\S"}[spec["mark"]]
            if len(bl) < (2 if fam == "steps_then_answer" else 1) or not all(re.match(pat, l) for l in bl):
                return "step_marker"
        return ""
    if fam == "boxed":
        bc = _boxed(r)
        if not bc or len(bc) != 1:
            return "boxed_count"
        content, end = bc[0]
        if not re.fullmatch(r"[$.。]*", r[end:]):
            return "text_after_boxed"
        return compare(content, it, spec)
    if fam == "tags":
        o, c = spec["open"], spec["close"]
        if r.count(o) != 1 or r.count(c) != 1 or not r.endswith(c):
            return "tag_form"
        return compare(r[r.index(o) + len(o): -len(c)], it, spec)
    if fam == "letter":
        if not re.fullmatch(r"[A-J]" if spec.get("mcstyle", "B") == "B" else r"\([A-J]\)", r):
            return "not_single_letter"
        return compare(r, it, spec)
    if fam == "label":
        return compare(r, it, spec) if r in spec["vocab"] else "label_not_in_vocab"
    if fam == "label_first":
        m = re.match("(" + "|".join(re.escape(x) for x in sorted(spec["vocab"], key=len, reverse=True)) + r")(?:[.:]\s|[。：])\S", r)
        return compare(m.group(1), it, spec) if m else "label_not_first"
    if fam in ("number", "number_unit", "answer_only", "list"):
        if fam != "list" and "\n" in r:
            return "not_single_line"
        if fam in ("number", "number_unit") and not re.fullmatch(r"-?\d+(\.\d+)?(\s?\S+)?", r):
            return "not_a_number"
        return compare(r, it, spec)
    if fam in ("code_block", "code_block_reason"):
        blocks = re.findall(r"```[a-z]*\n(.*?)\n```", r, flags=re.S)
        if len(blocks) != 1 or r.count("```") != 2 or not r.endswith("```"):
            return "code_block_form"
        if fam == "code_block" and not r.startswith("```"):
            return "text_outside_block"
        return compare(blocks[0], it, spec)
    if fam == "md_table":
        t = parse_md_table(r)
        if not t:
            return "not_md_table"
        head, rows = t
        if head != spec["cols"]:
            return "table_header"
        a, g = it["atype"], it["gold"]
        want = g["rows"] if a == "table" else [[k, v] for k, v in g.items()] if a == "json" else \
            ([[i + 1, x] for i, x in enumerate(g)] if len(spec["cols"]) == 2 else [[x] for x in g])
        ok = len(rows) == len(want) and all(len(x) == len(y) and all(norm_text(p.replace("\\|", "|")) == norm_text(q) for p, q in zip(x, y))
                                            for x, y in zip(rows, want))
        return "" if ok else "table_mismatch"
    if fam == "json":
        try:
            o = json.loads(r)
        except Exception:
            return "json_invalid"
        from fmt_render import json_obj
        want = json_obj(it, spec)
        if spec.get("json_reason"):
            if not isinstance(o, dict) or not str(o.get("reasoning", "")).strip():
                return "json_no_reasoning"
            o = {k: v for k, v in o.items() if k != "reasoning"}; want = {k: v for k, v in want.items() if k != "reasoning"}
        return "" if json_equal(o, want) else "json_mismatch"
    return "unknown_family"


def budget_check(reply, spec):
    """explicit budgets of concise_reason prompts: words (en) / non-space characters (zh) / numbered steps / sentences"""
    b, N = spec.get("budget"), spec.get("N")
    if b in (None, "brief"):
        return ""
    if b == "budget_words":
        return "" if len(reply.split()) <= N else "over_word_budget"
    if b == "budget_chars":
        return "" if len(re.sub(r"\s", "", reply)) <= N else "over_char_budget"
    if b == "budget_steps":
        k = sum(1 for l in reply.split("\n") if re.match(r"(\d+\. |Step \d+: |第\d+步：)", l.strip()))
        return "" if 1 <= k <= N else "over_step_budget"
    if b == "budget_sent":
        return "" if len(sentences(reply, spec["lang"])) <= N else "over_sentence_budget"
    return "unknown_budget"
