"""fmt_render.py - render a verified Item answer (and optional short reasoning) into the reply text for a spec.

render(item, spec, rng) -> reply string. The reply always ends with the requested final-answer form and nothing after it.
"""
import json, re

LET = "ABCDEFGHIJ"


def gold_label(it, spec):
    v, g = spec["vocab"], it["gold"]
    if it["atype"] in ("yesno", "tf"):
        return v[0] if g else v[1]
    return {"True": v[0], "False": v[1], "Unknown": v[2]}[g]


def join_list(items, sep):
    if sep == "num":
        return "\n".join(f"{i + 1}. {x}" for i, x in enumerate(items))
    return sep.join(str(x) for x in items)


def inline_answer(it, spec):
    a, g, lang = it["atype"], it["gold"], spec["lang"]
    if a == "num":
        u = it.get("unit")
        if spec.get("with_unit") and u:
            return f"{g}{u}" if (lang == "zh" or u in ("%", "°")) else f"{g} {u}"
        return g
    if a == "mc":
        return LET[g] if spec.get("mcstyle", "B") == "B" else f"({LET[g]})"
    if a in ("yesno", "tf", "tfu"):
        return gold_label(it, spec)
    if a == "list":
        return join_list(g, spec.get("sep", ", "))
    return str(g)                                   # math, text, code_out


MARK_PRE = {"num": lambda i: f"{i}. ", "step": lambda i: f"Step {i}: ", "dash": lambda i: "- ",
            "zhstep": lambda i: f"第{i}步：", "zhnum": lambda i: f"{i}、"}


def reasoning_text(it, spec, style=None):
    lang, steps = spec["lang"], it.get("steps") or []
    style = style or spec.get("rstyle", "prose")
    if not steps:
        return (it.get("rationale") or "").strip()
    st = [s.strip() for s in steps]
    if style == "prose":                         # dataset steps (GSM8K lines) often lack final punctuation: add it before joining
        st = [x if re.search(r"[.!?。！？:：;；)\]$]$", x) else x + ("。" if lang == "zh" else ".") for x in st]
        return ("" if lang == "zh" else " ").join(st)
    if style == "lines":
        return "\n".join(st)
    pre = MARK_PRE[spec.get("mark", "num")]
    return "\n".join(pre(i + 1) + s for i, s in enumerate(st))


def json_obj(it, spec):
    a, g = it["atype"], it["gold"]
    if a == "json":
        return g
    if a == "table":
        return {"rows": [dict(zip(g["columns"], r)) for r in g["rows"]]}
    k = spec["key"]
    if a == "num":
        o = {k: int(g) if re.fullmatch(r"-?\d+", g) else float(g)}
        if spec.get("json_unit"):
            o["unit"] = it["unit"]
    elif a == "mc":
        o = {k: LET[g]}
    elif a in ("yesno", "tf") and spec.get("json_bool"):
        o = {k: bool(g)}
    elif a in ("yesno", "tf", "tfu"):
        o = {k: gold_label(it, spec)}
    elif a == "list":
        o = {k: list(g)}
    else:
        o = {k: g}
    if spec.get("json_reason"):
        o = {"reasoning": reasoning_text(it, spec, "prose").replace("\n", " "), **o}
    return o


def md_table(it, spec):
    a, g, cols = it["atype"], it["gold"], spec["cols"]
    if a == "table":
        rows = g["rows"]
    elif a == "json":
        rows = [[k, v] for k, v in g.items()]
    else:
        rows = [[i + 1, x] for i, x in enumerate(g)] if len(cols) == 2 else [[x] for x in g]

    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ")
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    out += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def final_text(it, spec):
    fam = spec["fam"]
    if "ph" in spec:
        return spec["ph"].replace("{a}", inline_answer(it, spec))
    if fam == "boxed":
        bl = spec["boxline"]
        if not spec.get("reason") and bl.startswith("Therefore"):
            bl = "The answer is $\\boxed{%s}$."                  # nothing precedes it, so no "Therefore"
        return bl % inline_answer(it, spec)
    if fam == "tags":
        return spec["open"] + inline_answer(it, spec) + spec["close"]
    if fam == "label":
        return gold_label(it, spec)
    if fam in ("letter", "number", "number_unit", "answer_only"):
        return inline_answer(it, spec)
    if fam == "list":
        return join_list(it["gold"], spec["sep"])
    if fam in ("code_block", "code_block_reason"):
        body = it["gold"] if it["atype"] == "code_out" else inline_answer(it, spec)
        return f"{spec['fence']}\n{body}\n```"
    if fam == "md_table":
        return md_table(it, spec)
    if fam == "json":
        return json.dumps(json_obj(it, spec), ensure_ascii=False)
    raise ValueError(fam)


def _pick(rng, xs):
    return xs[rng.randrange(len(xs))]


def render(it, spec, rng):
    fam, lang = spec["fam"], spec["lang"]
    if fam == "label_first":
        lab = gold_label(it, spec)
        r = reasoning_text(it, spec, "prose")
        return lab + (_pick(rng, [". ", ": "]) if lang == "en" else _pick(rng, ["。", "："])) + r
    fin = final_text(it, spec)
    if fam == "json":
        return fin
    reason = reasoning_text(it, spec) if spec.get("reason") else ""
    if fam.startswith("c_"):
        body = (reason + "\n" + fin) if reason else fin
        if fam == "c_prefix":
            body = spec["pfx"] + ("\n" if not reason or rng.random() < 0.5 else " ") + body
        elif fam == "c_lower":
            body = body.lower()
        elif fam == "c_upper":
            body = body.upper()
        elif fam == "c_quote":
            body = "\"" + body + "\""
        return body
    if not reason:
        return fin
    if spec.get("one_line"):
        return reason + (" " if lang == "en" else "") + fin
    return reason + _pick(rng, ["\n\n", "\n"]) + fin
