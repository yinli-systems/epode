"""src_items.py - HF train splits + verified pool summaries -> Items (fmt_item contract) for the fmt slices.

usage: src_items.py SRC [SRC ...]   (or "all")  -> /opt/fd1t/synth/_work/items/<src>.jsonl.zst + <src>.stats.json
Sources (train splits only): gsm8k, math, numina, arc, obqa, csqa, mmlu_aux, boolq, squad, drop, strategyqa, folio, cmrc2018,
ape210k, math23k, pool_math (clean post-reasoning summaries of verified rows). Excluded by decision: SciQ (NC), C3, LogiQA,
ProofWriter, the code pool.
Solutions keep their content; only the final \\boxed{...} is unwrapped so the builder can append the requested answer form.
"""
import fmt_env  # noqa: F401  (forces /opt cache paths)
import ast, collections, glob, io, json, os, re, sys
import pyarrow.parquet as pq
import zstandard as zstd
from fmt_parse import math_equal, to_frac

H = "/opt/fd1t/synth/_src/hf"; S = "/opt/saga_math/hf_src"; OUT = "/opt/fd1t/synth/_work/items"
WAITY = re.compile(r"(?i)\bwait\b|\bhmm+\b|let me (re)?(check|think|consider)|let's re-?check|I think|I'm not sure|<think>|</think>")
NUM = re.compile(r"-?\d+(\.\d+)?")


def rows(path):
    return pq.read_table(path).to_pylist()


def gold_type(g):
    g = g.strip().strip("$")
    if NUM.fullmatch(g):
        return "num", (str(int(float(g))) if re.fullmatch(r"-?\d+\.0+", g) else g)
    return "math", g


def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j = i + 7; d = 1
    while j < len(s) and d:
        d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return None if d else (s[i + 7:j - 1], i, j)


def unbox(sol):
    """replace the last \\boxed{X} by X; drop trailing lines that only restate the answer or a 'Final Answer' heading"""
    b = last_boxed(sol)
    if not b or sol.count("\\boxed{") != 1:
        return None, None
    x, i, j = b
    t = sol[:i] + x + sol[j:]
    lines = t.rstrip().split("\n")
    while lines and (re.fullmatch(r"\s*(\\\[|\\\]|\$\$|\\\(|\\\)|#+\s*Final Answer:?|\*\*Final Answer:?\*\*:?|Final Answer:?)?\s*", lines[-1])
                     or re.sub(r"[\s$\\\[\]().]", "", lines[-1]) == re.sub(r"[\s$\\\[\]().]", "", x)):
        lines.pop()
    t = "\n".join(lines).strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    return x.strip(), "\n".join(tidy(l) if l.strip() else "" for l in t.split("\n"))


def tidy(q):
    """cosmetic whitespace repair of crawled source text (RACE / SQuAD passages): runs of spaces, space before punctuation"""
    q = re.sub(r"[ \t\u3000]{2,}", " ", q.replace("\r", ""))
    q = re.sub(r"(?<=[\w$]) +(?=[.,;:!?](\s|$))", "", q)
    return re.sub(r"(?<=[a-z]) ([.,;:!?])(?=[A-Z][a-z])", r"\1 ", q).strip()


def mk(task, fam, lang, q, atype, gold, src, lic, **kw):
    d = dict(task=task, family=fam, lang=lang, question=tidy(q), atype=atype, gold=gold, steps=kw.pop("steps", []), choices=kw.pop("choices", None),
             difficulty=kw.pop("difficulty", "medium"), source=src, license=lic, meta=kw.pop("meta", {}))
    d.update(kw)
    return d


def math_like(task, src, lic, problem, solution, answer=None, lang="en", fam="math_comp"):
    if not problem or not solution or "[asy]" in problem + solution or "![" in problem + solution or "http" in problem:
        return None, "figure_or_link"
    if len(solution) > 1800 or len(problem) > 1500:
        return None, "too_long"
    if WAITY.search(solution):
        return None, "rambling"
    x, rat = unbox(solution)
    if x is None or not rat or len(rat) < 20:
        return None, "no_single_boxed"
    if answer is not None and not math_equal(answer, x):
        return None, "answer_mismatch"
    if not re.search(r"[.。!?！？)\]}$\d]$", rat):
        return None, "rationale_cut"
    at, g = gold_type(x)
    if len(g) > 60:
        return None, "gold_too_long"
    problem = re.sub(r"^\s*(Problem\s*)?\d{1,3}[.)]\s+", "", problem.strip())
    return mk(task, fam, lang, problem, at, g, src, lic, rationale=rat), ""


def gen_gsm8k():
    for r in rows(f"{S}/gsm8k/main/train-00000-of-00001.parquet"):
        body, _, g = r["answer"].rpartition("####")
        g = g.strip().replace(",", "")
        steps = [re.sub(r"<<[^>]*>>", "", l).strip() for l in body.strip().split("\n") if l.strip()]
        if not NUM.fullmatch(g) or not steps:
            yield None, "bad"; continue
        yield mk("math.gsm8k", "math_grade", "en", r["question"], "num", g, "gsm8k_train", "MIT", steps=steps), ""


def gen_math():
    for f in sorted(glob.glob(f"{S}/hendrycks_math/*/train-*.parquet")):
        for r in rows(f):
            fam = "math_grade" if r["level"] in ("Level 1", "Level 2") else "math_comp"
            yield math_like("math.hendrycks", "math_train", "MIT", r["problem"], r["solution"], fam=fam)


def gen_numina():
    for f in sorted(glob.glob(f"{S}/numina15/data/train-*.parquet")):
        for r in rows(f):
            if r["question_type"] != "math-word-problem" or r["problem_is_valid"] != "Yes" or r["solution_is_valid"] != "Yes":
                yield None, "not_valid_word_problem"; continue
            if r["source"] in ("amc_aime", "olympiads_ref") or not (r["answer"] or "").strip():
                yield None, "excluded_source_or_no_answer"; continue
            yield math_like(f"math.numina_{r['source']}", "numina15", "apache-2.0", r["problem"], r["solution"], answer=r["answer"])


def mc(task, fam, src, lic, q, choices, gold, **kw):
    if len(set(choices)) != len(choices) or not (2 <= len(choices) <= 10) or not (0 <= gold < len(choices)):
        return None, "bad_choices"
    return mk(task, fam, "en", q, "mc", gold, src, lic, choices=choices, **kw), ""


def gen_arc():
    for f in glob.glob(f"{H}/arc/ARC-*/train-*.parquet"):
        for r in rows(f):
            lab = r["choices"]["label"]
            yield mc("mc.arc", "mc_science", "arc_train", "cc-by-sa-4.0", r["question"], r["choices"]["text"],
                     lab.index(r["answerKey"]) if r["answerKey"] in lab else -1)


def gen_obqa():
    for r in rows(glob.glob(f"{H}/obqa/additional/train-*.parquet")[0]):
        f1 = (r["fact1"] or "").strip()
        st = [f1[0].upper() + f1[1:] + ("" if f1.endswith(".") else ".")] if f1 else []
        lab = r["choices"]["label"]
        yield mc("mc.obqa", "mc_science", "obqa_train", "apache-2.0", r["question_stem"], r["choices"]["text"], lab.index(r["answerKey"]), steps=st)


def gen_csqa():
    for r in rows(glob.glob(f"{H}/csqa/data/train-*.parquet")[0]):
        lab = r["choices"]["label"]
        yield mc("mc.csqa", "mc_knowledge", "csqa_train", "MIT", r["question"], r["choices"]["text"], lab.index(r["answerKey"]))


def gen_mmlu_aux():
    for r in rows(glob.glob(f"{H}/mmlu_aux/auxiliary_train/train-*.parquet")[0]):
        x = r["train"]
        yield mc("mc.mmlu_aux", "mc_knowledge", "mmlu_aux_train", "MIT", x["question"], [tidy(c) for c in x["choices"]], int(x["answer"]))


def passage_q(rng_key, passage, question, lang):
    heads = [("Passage:\n", "\n\nQuestion: "), ("Read the text below.\n\n", "\n\n"), ("Text: ", "\nQ: "), ("", "\n\nBased on the passage above: ")] if lang == "en" else \
        [("阅读下面的文字：\n", "\n\n问题："), ("材料：", "\n问："), ("", "\n\n根据上文回答：")]
    h = heads[rng_key % len(heads)]
    return h[0] + passage.strip() + h[1] + question.strip()


def gen_boolq():
    for i, r in enumerate(rows(glob.glob(f"{H}/boolq/data/train-*.parquet")[0])):
        q = r["question"].strip(); q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
        yield mk("reading.boolq", "reading", "en", passage_q(i, r["passage"], q, "en"), "yesno", bool(r["answer"]), "boolq_train", "cc-by-sa-3.0"), ""


def gen_squad():
    for i, r in enumerate(rows(glob.glob(f"{H}/squad/plain_text/train-*.parquet")[0])):
        a = r["answers"]["text"][0].strip()
        if not a or len(a) > 60 or "\n" in a:
            yield None, "span_too_long"; continue
        yield mk("reading.squad", "reading", "en", passage_q(i, r["context"], r["question"], "en"), "text", a, "squad_train", "cc-by-sa-4.0"), ""


def gen_drop():
    for i, r in enumerate(rows(glob.glob(f"{H}/drop/data/train-*.parquet")[0])):
        sp, ty = [s.strip() for s in r["answers_spans"]["spans"]], r["answers_spans"]["types"]
        q = passage_q(i, r["passage"], r["question"], "en")
        if not sp or any(not s or len(s) > 60 for s in sp):
            yield None, "bad_span"; continue
        if len(sp) == 1 and ty[0] == "number" and NUM.fullmatch(sp[0].replace(",", "")):
            yield mk("reading.drop_num", "reading", "en", q, "num", sp[0].replace(",", ""), "drop_train", "cc-by-sa-4.0"), ""
        elif len(sp) == 1:
            yield mk("reading.drop_span", "reading", "en", q, "text", sp[0], "drop_train", "cc-by-sa-4.0"), ""
        elif len(set(map(str.lower, sp))) == len(sp) and len(sp) <= 8:
            yield mk("reading.drop_spans", "reading", "en", q, "list", sp, "drop_train", "cc-by-sa-4.0", list_ordered=False), ""
        else:
            yield None, "dup_spans"


def gen_strategyqa():
    for r in json.load(open(f"{H}/strategyqa/train.json")):
        yield mk("commonsense.strategyqa", "commonsense_yesno", "en", r["question"], "yesno", bool(r["answer"]), "strategyqa_train", "MIT"), ""


def gen_folio():
    heads = [("Premises:\n", "\nConclusion: "), ("Consider the following statements.\n", "\nDoes it follow that: "),
             ("Facts:\n", "\nStatement to evaluate: "), ("Given:\n", "\nClaim: ")]
    for i, l in enumerate(open(glob.glob(f"{H}/folio/*train*")[0])):
        r = json.loads(l); lab = {"True": "True", "False": "False", "Uncertain": "Unknown"}.get(r.get("label"))
        if not lab:
            yield None, "label"; continue
        h = heads[i % len(heads)]
        prem = "\n".join(x.strip() for x in r["premises"].split("\n") if x.strip())
        yield mk("logic.folio", "logic_deduction", "en", h[0] + prem + h[1] + r["conclusion"].strip(), "tfu", lab, "folio_train", "cc-by-sa-4.0"), ""


def gen_cmrc2018():
    for i, r in enumerate(rows(glob.glob(f"{H}/cmrc2018/data/train-*.parquet")[0])):
        a = r["answers"]["text"][0].strip()
        if not a or len(a) > 60:
            yield None, "span"; continue
        yield mk("reading.cmrc2018", "reading", "zh", passage_q(i, r["context"], r["question"], "zh"), "text", a, "cmrc2018_train", "cc-by-sa-4.0"), ""


ZH_LEAD = ["先算：", "再算：", "然后：", "接着：", "最后："]


def gen_ape210k():
    for r in rows(glob.glob(f"{S}/ape210k/original-splits/train-*.parquet")[0]):
        q = re.sub(r"[（(][^（）()]*(请|方法|解题|用方程)[^（）()]*[)）]\s*$", "", r["question_chinese"]).strip()
        res = str(r["result"]).strip(); f = to_frac(res)
        calc = re.findall(r'<gadget id="calculator">(.*?)</gadget>\s*<output>(.*?)</output>', r["chain"], flags=re.S)
        if f is None or not calc or len(calc) > 8 or "%" in q[-3:]:
            yield None, "bad_result_or_chain"; continue
        steps = []
        for k, (e, o) in enumerate(calc):
            o = o.split("=")[0].strip()
            if len(e) > 60 or "around" in o or "ERROR" in o:
                steps = None; break
            if re.sub(r"\s", "", e) == re.sub(r"\s", "", o) or re.fullmatch(r"\(?-?\d+/\d+\)?", e.strip()):
                continue                                            # "3/5 = 3/5": not a computation
            e = e.replace("*", " × ").replace("/", " ÷ ").replace("  ", " ")
            steps.append((e.strip(), o))
        if steps:
            steps = [(ZH_LEAD[0] if k == 0 else ZH_LEAD[-1] if k == len(steps) - 1 else ZH_LEAD[1 + k % 3]) + f"{e} = {o}。" for k, (e, o) in enumerate(steps)]
        if not steps or to_frac(calc[-1][1].split("=")[0].strip()) != f:
            yield None, "chain_mismatch"; continue
        if f.denominator == 1 or (f * 10000).denominator == 1:
            g = str(int(f)) if f.denominator == 1 else str(float(f)).rstrip("0").rstrip(".")
            at = "num"
        else:
            g, at = f"\\frac{{{abs(f.numerator)}}}{{{f.denominator}}}" if f > 0 else f"-\\frac{{{abs(f.numerator)}}}{{{f.denominator}}}", "math"
        yield mk("math.ape210k", "math_grade", "zh", q, at, g, "ape210k_train", "MIT", steps=steps), ""


def gen_math23k():
    for r in json.load(open(f"{S}/math23k/math23k-reborn.json")):
        m = r["messages"]; ref = str((r.get("metadata") or {}).get("reference", "")).strip()
        q, sol = m[0]["content"].strip(), m[-1]["content"].strip()
        f = to_frac(ref)
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", sol[-200:]))
        if f is None or not nums or to_frac(nums[-1]) != f or len(sol) > 1200 or WAITY.search(sol) or "boxed" in sol:
            yield None, "unverified_or_long"; continue
        at, g = gold_type(ref)
        if at != "num":
            yield None, "non_numeric"; continue
        yield mk("math.math23k", "math_grade", "zh", q, "num", g, "math23k_reborn", "MIT", rationale=tidy(sol)), ""


FA = re.compile(r"\*\*Final Answer\*\*\s*\n+\s*(?:\\\[\s*)?\\boxed\{[^\n]*\}\s*(?:\\\]\s*)?\n\n", re.S)
PROMPT_JUNK = [r"Solve the following math problem\. Make sure to put the answer \(and only answer\) inside \\boxed\{\}\.\s*",
               r"Return your final response within \\boxed\{\}\.?\s*", r"Please reason step by step,? and put your final answer within \\boxed\{\}\.?\s*",
               r"Put your final answer (with|in)in \\boxed\{\}\.?\s*", r"Let's think step by step and output the final answer within \\boxed\{\}\.?\s*"]
POOL_LIC = {"deepmath": "MIT", "mixture_of_thoughts": "apache-2.0", "omr": "cc-by-4.0"}


def gen_pool_math():
    for l in open("/opt/pubdata_posttrain/final/sft_short_math.jsonl"):
        r = json.loads(l)
        if str(r["verified"]) != "True" or r["source"] not in POOL_LIC:
            yield None, "unverified_or_source"; continue
        m = r["messages"]; m = ast.literal_eval(m) if isinstance(m, str) else m
        hit = list(FA.finditer(m[-1]["content"]))
        if not hit:
            yield None, "no_clean_summary"; continue
        summ = m[-1]["content"][hit[-1].end():].strip(); q = m[0]["content"]
        for p in PROMPT_JUNK:
            q = re.sub(p, "", q)
        if re.search(r"boxed|final answer", q, re.I):
            yield None, "format_instruction_left"; continue
        if re.match(r"(so|thus|therefore|as|from|using)\b", summ, re.I) or summ[:1].islower():
            yield None, "summary_starts_mid"; continue
        it, why = math_like(f"math.pool_{r['source']}", f"pool_{r['source']}", POOL_LIC[r["source"]], q, summ)
        if it and re.fullmatch(r"[A-J]", it["gold"]):
            yield None, "mc_letter_without_choices"; continue
        yield it, why


GENS = {k[4:]: v for k, v in globals().items() if k.startswith("gen_")}


def main():
    os.makedirs(OUT, exist_ok=True)
    names = list(GENS) if sys.argv[1:] in (["all"], []) else sys.argv[1:]
    for n in names:
        st = collections.Counter(); seen = set()
        with open(f"{OUT}/{n}.jsonl.zst.tmp", "wb") as fh:
            w = zstd.ZstdCompressor(level=6).stream_writer(fh)
            for it, why in GENS[n]():
                st["read"] += 1
                if it is None:
                    st["drop:" + why] += 1; continue
                key = re.sub(r"\s+", " ", it["question"].lower()) + "|" + json.dumps(it.get("choices"), ensure_ascii=False)
                if key in seen:
                    st["drop:dup_question"] += 1; continue
                seen.add(key); it["id"] = f"{n}:{len(seen)}"; st["kept"] += 1
                w.write((json.dumps(it, ensure_ascii=False) + "\n").encode())
            w.close()
        os.replace(f"{OUT}/{n}.jsonl.zst.tmp", f"{OUT}/{n}.jsonl.zst")
        json.dump(st, open(f"{OUT}/{n}.stats.json", "w"), indent=1)
        print(n, dict(st), flush=True)


if __name__ == "__main__":
    main()
