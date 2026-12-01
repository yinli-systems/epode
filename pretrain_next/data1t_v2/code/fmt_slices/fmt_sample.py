"""fmt_sample.py - turn an Item into one training sample (chat or plain text) for fmt_follow / concise_reason, with hard filters.

make_sample(item, slice_name, rng, partner=None) -> (sample dict, "") or (None, reason)
  sample = {"messages": [...]} (chat) or {"text": "..."} (plain), plus "checks" (per assistant turn: spec + gold) and "info".
Hard filters on every assistant turn: strict format parse + gold match (fmt_parse.check), explicit budget (budget_check),
clean stop (answer form is the last thing, reasoning not cut, token cap), repetition (zlib ratio, repeated lines/phrases),
language purity, no control strings.
"""
import re, zlib
import fmt_families as F
from fmt_render import render, reasoning_text
from fmt_parse import check, budget_check, sentences, CTRL

FOLLOW, PERSONA, PLAIN = F.TPL["follow"], F.TPL["persona"], F.TPL["plain"]
CHOICE = dict(en=[("({L}) {t}", "\n"), ("{L}. {t}", "\n"), ("{L}) {t}", "\n"), ("({L}) {t}", "  ")], zh=[("{L}. {t}", "\n"), ("{L}．{t}", "\n"), ("({L}) {t}", "\n"), ("{L}、{t}", "\n")])
CHEAD = dict(en=["", "", "Options:\n", "Choices:\n", "Answer choices:\n"], zh=["", "", "选项：\n", "可选答案：\n"])
A_W = dict(boxed=12, answer_is=8, answer_line=10, letter=8, json=10, label=7, label_first=4, number=7, list=5, explain_n=6, answer_only=7,
           steps_then_answer=6, md_table=4, code_block=3, tags=6, constraint=7)
B_W = dict(boxed=30, answer_line=25, answer_is=20, tags=7, json=5, explain_n=5, steps_then_answer=5, label_first=2, code_block=2, constraint=4)
CAP_REPLY = dict(fmt_follow=1000, concise_reason=700)
TOK = None


def ntok(s):
    global TOK
    if TOK is None:
        from tokenizers import Tokenizer
        TOK = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
    return len(TOK.encode(s, add_special_tokens=False).ids)


def question_text(it, rng):
    q = it["question"].strip()
    if not it.get("choices"):
        return q
    lang = it["lang"]; fmt, sep = F.pick(rng, CHOICE[lang])
    opts = sep.join(fmt.format(L="ABCDEFGHIJ"[i], t=str(c).strip()) for i, c in enumerate(it["choices"]))
    return q + "\n" + F.pick(rng, CHEAD[lang]) + opts


def weighted_order(rng, w):
    keys = list(w); out = []
    while keys:
        tot = sum(w[k] for k in keys); x = rng.random() * tot
        for k in keys:
            x -= w[k]
            if x <= 0: break
        out.append(k); keys.remove(k)
    return out


def pick_spec(it, slice_name, rng):
    for fam in weighted_order(rng, A_W if slice_name == "fmt_follow" else B_W):
        sp = F.choose_spec(it, fam, rng, slice_name)
        if sp:
            if sp["fam"] == "json": sp["_schema"] = F.json_schema_text(it, sp)
            return sp
    return None


def _first_ge(c, xs, rng):
    ok = [x for x in xs if x >= c]
    return None if not ok else (ok[0] if rng.random() < 0.6 or len(ok) == 1 else ok[1])


def attach_budget(it, sp, reply, rng):
    """concise_reason: ~30% explicit budgets (verified by counting), ~30% 'brief' lead-ins. Returns (spec, budget instruction or '')."""
    if sp["fam"] not in ("boxed", "answer_is", "answer_line", "tags") or not sp.get("reason"):
        return sp, ""
    x = rng.random(); lang = it["lang"]
    if x < 0.30:
        kinds = ["budget_words" if lang == "en" else "budget_chars", "budget_sent"] + (["budget_steps"] if len(it.get("steps") or []) >= 2 else [])
        k = F.pick(rng, kinds); s = F.budget_spec(sp, k, rng)
        if k == "budget_steps":
            s["N"] = min(12, len(it["steps"]) + F.pick(rng, [0, 0, 1, 2]))
        else:
            r2 = render(it, s, rng)
            if k == "budget_words": s["N"] = _first_ge(len(r2.split()), [30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300], rng)
            elif k == "budget_chars": s["N"] = _first_ge(len(re.sub(r"\s", "", r2)), [30, 50, 80, 100, 150, 200, 300, 400, 500], rng)
            else:
                n = len(sentences(r2, lang)); s["N"] = n + F.pick(rng, [0, 0, 1]) if n <= 9 else None
        if s.get("N") is None:
            return sp, ""
        return s, F.instruction(s, rng, k)[0]
    if x < 0.60:
        s = dict(sp, budget="brief"); return s, F.instruction(s, rng, "brief")[0]
    return sp, ""


def lang_ok(reply, lang, question):
    """checked on the reasoning text only (answer scaffolding such as JSON keys or tags is format, not language);
    zh items whose question is itself mostly Latin (sorting English words, code) are exempt"""
    t = re.sub(r"```.*?```|\$[^$]*\$|\\\[.*?\\\]|\\\(.*?\\\)", " ", reply, flags=re.S)
    qh = len(re.findall(r"[\u4e00-\u9fff]", question)); ql = len(re.findall(r"[A-Za-z]", question))
    if lang == "zh" and ql >= 0.3 * (ql + qh):
        return True
    han = len(re.findall(r"[一-鿿]", t)); lat = len(re.findall(r"[A-Za-z]", t))
    if lang == "en":
        return han == 0 or bool(re.search(r"[一-鿿]", question))
    return han + lat < 12 or han >= 0.5 * (han + lat)


def rep_reason(text, prompt=False):
    b = text.encode()
    if not prompt and len(b) > 400 and len(zlib.compress(b)) / len(b) < 0.20:
        return "low_zlib"
    lines = [l.strip() for l in text.split("\n") if len(l.strip()) >= 15 and not re.fullmatch(r"[|\-: ]+", l.strip())]
    lim = 4 if prompt else 3
    if lines and max(lines.count(l) for l in set(lines)) >= lim:
        return "repeated_line"
    if not prompt:
        han = len(re.findall(r"[一-鿿]", text))
        toks = list(re.sub(r"\s", "", text)) if han > len(text) * 0.3 else text.split()
        n = 12 if han > len(text) * 0.3 else 6
        if len(toks) >= n * 4:
            c = {}
            for i in range(len(toks) - n + 1):
                k = tuple(toks[i:i + n]); c[k] = c.get(k, 0) + 1
            if max(c.values()) >= 4:
                return "repeated_phrase"
    return ""


def verify_turn(it, sp, reply, slice_name):
    r = check(reply, it, sp) or budget_check(reply, sp)
    if r:
        return "format:" + r
    if reply.endswith(("...", "…", ",", "，", ":", "：", "(", ";")):
        return "unclean_stop"
    if sp.get("reason") and not it.get("steps") and (it.get("rationale") or "") and not re.search(r"[.。!?！？)\]}$\d]$", it["rationale"].strip()):
        return "unclean_stop"
    if ntok(reply) > CAP_REPLY[slice_name]:
        return "too_long"
    if not lang_ok(reasoning_text(it, sp) if sp.get("reason") else "", it["lang"], it["question"]):
        return "lang_purity"
    rr = rep_reason(reply)
    return ("repetition:" + rr) if rr else ""


def place(instr, q, rng, lang, allow_system=True):
    x = rng.random()
    if allow_system and x < 0.15:
        per = F.pick(rng, PERSONA[lang]); sysm = (per + (" " if lang == "en" and per else "") + instr).strip()
        return [{"role": "system", "content": sysm}, {"role": "user", "content": q}], "system"
    if x < 0.50: return [{"role": "user", "content": instr + F.pick(rng, ["\n\n", "\n"]) + q}], "before"
    if x < 0.88 or "\n" in q[-200:]: return [{"role": "user", "content": q + F.pick(rng, ["\n\n", "\n"]) + instr}], "after"
    return [{"role": "user", "content": q + (" " if lang == "en" else "") + instr}], "inline"


def one_turn(it, slice_name, rng):
    sp = pick_spec(it, slice_name, rng)
    if not sp:
        return None, "no_family"
    if slice_name == "concise_reason" and it.get("difficulty") == "easy" and sp["fam"] in ("boxed", "tags", "answer_is", "answer_line"):
        st = it.get("steps") or []
        if len(st) <= 1 and rng.random() < 0.5:
            sp["reason"] = bool(st) and sp["fam"] in ("boxed", "tags"); sp["one_line"] = sp["reason"]
    if sp["fam"] == "explain_n":
        n = len(sentences(reasoning_text(it, sp, "prose"), it["lang"]))
        if not 1 <= n <= 6:
            return None, "explain_n_len"
        sp["N"] = n + F.pick(rng, [0, 0, 1, 1, 2])
    instr, tid = F.instruction(sp, rng)
    binstr = ""
    if slice_name == "concise_reason":
        sp, binstr = attach_budget(it, sp, render(it, sp, rng), rng)
    reply = render(it, sp, rng)
    why = verify_turn(it, sp, reply, slice_name)
    if why:
        return None, why
    if binstr:
        instr = (binstr + (" " if it["lang"] == "en" else "") + instr) if rng.random() < 0.5 else (instr + (" " if it["lang"] == "en" else "") + binstr)
    return dict(spec=sp, instr=instr, tid=tid, reply=reply), ""


def ck(it, sp):
    keep = {k: v for k, v in sp.items() if not k.startswith("_")}
    return dict(spec=keep, gold=dict((k, it[k]) for k in ("atype", "gold", "aliases", "unit", "list_ordered", "lang") if k in it))


def make_sample(it, slice_name, rng, partner=None, plain_p=0.30, multi_p=0.10):
    lang = it["lang"]; q = question_text(it, rng)
    if CTRL.search(q):
        return None, "control_string_prompt"
    if rep_reason(q, prompt=True):
        return None, "prompt_repetition"
    t1, why = one_turn(it, slice_name, rng)
    if not t1:
        return None, why
    info = dict(fam=F.REPORT_FAMILY.get(t1["spec"]["fam"], t1["spec"]["fam"]), fam_key=t1["spec"]["fam"], tmpl=[t1["tid"]],
                budget=t1["spec"].get("budget"), turns=1, reason=bool(t1["spec"].get("reason")))
    x = rng.random()
    if x < plain_p:
        hq, ha = F.pick(rng, PLAIN[lang]); pos = "before" if rng.random() < 0.5 else "after"
        body = (t1["instr"] + "\n" + q) if pos == "before" else (q + "\n" + t1["instr"])
        text = hq + body + ("\n\n" if ha.endswith("\n") or "\n" in t1["reply"] else "\n") + ha + t1["reply"]
        info.update(variant="plain", pos=pos, reply_len=len(t1["reply"]))
        return dict(text=text, checks=[ck(it, t1["spec"])], info=info), ""
    msgs, pos = place(t1["instr"], q, rng, lang)
    msgs.append({"role": "assistant", "content": t1["reply"]}); checks = [ck(it, t1["spec"])]
    info.update(variant="chat", pos=pos)
    if slice_name == "fmt_follow" and x < plain_p + multi_p:
        kind = F.pick(rng, ["reformat", "reformat", "newq", "pref"] if partner else ["reformat"])
        if kind == "reformat":
            sp2 = None
            for fam in weighted_order(rng, dict(letter=3, label=3, number=3, json=3, answer_only=2, boxed=2, tags=2, answer_line=2, list=2, md_table=1)):
                if fam == t1["spec"]["fam"]: continue
                sp2 = F.choose_spec(it, fam, rng, "fmt_follow")
                if sp2: break
            if sp2:
                sp2["reason"] = False; sp2.pop("json_reason", None); sp2.pop("one_line", None)
                if sp2["fam"] == "json": sp2["_schema"] = F.json_schema_text(it, sp2)
                r2 = render(it, sp2, rng); i2, tid2 = F.instruction(sp2, rng)
                if not verify_turn(it, sp2, r2, "fmt_follow"):
                    msgs += [{"role": "user", "content": F.pick(rng, FOLLOW["reformat"][lang]) + (" " if lang == "en" else "") + i2},
                             {"role": "assistant", "content": r2}]
                    checks.append(ck(it, sp2)); info["tmpl"].append(tid2); info.update(turns=2, multi="reformat")
        elif partner and partner["lang"] == lang:
            t2, _ = one_turn(partner, "fmt_follow", rng)
            if t2 and t2["spec"]["fam"] != t1["spec"]["fam"]:
                q2 = question_text(partner, rng); jn = " " if lang == "en" else ""
                if kind == "pref" and pos != "system":
                    u2 = F.pick(rng, FOLLOW["override"][lang]) + jn + t2["instr"] + "\n\n" + q2
                else:
                    lead = F.pick(rng, FOLLOW["newq"][lang])
                    u2 = (lead + "\n" if lead else "") + (q2 + "\n\n" + t2["instr"] if rng.random() < 0.6 else t2["instr"] + "\n\n" + q2)
                msgs += [{"role": "user", "content": u2}, {"role": "assistant", "content": t2["reply"]}]
                checks.append(ck(partner, t2["spec"])); info["tmpl"].append(t2["tid"]); info.update(turns=2, multi=kind, partner=partner.get("id"))
    return dict(messages=msgs, checks=checks, info=info), ""
