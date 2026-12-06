#!/usr/bin/env python3
"""qform_build.py OUT_DIR (EVAL pod, CPU + network; 2026-12-06 13:45 Dubai). Multi-format question data v1 (SPEC_zh.md), modelled on Saga's
v12/build_bench17.py (train splits only, 13-gram decontamination, 1-5 items per document) and extended on request

  * sources: commonsense, science (incl. ScienceQA social / language science with lectures), medicine, reading, MMLU auxiliary train, math,
    logic (ProofWriter, ANLI train, LogiQA if loadable), Chinese (C3, CMRC2018, OCNLI train); train splits only
  * every item is rendered in ONE format family chosen by hash (MC-OLMES, MC-MMLU, MC-variant labels, cloze, open QA, explained, true/false,
    plain knowledge statement); option order is reshuffled so the key is uniform over letters; yes/no and True/False exactly balanced
  * anti-format: knowledge statements with no question/answer markers; SQuAD v2 unanswerable -> "The passage does not say."; mixed-format docs
  * 13-gram decontamination against every eval file on this pod (same index as k4_synth_build.py); items repeated at most once
Output: OUT_DIR/docs.jsonl ({text, src, fmt}) + STATS.json + samples."""
import signal
import collections, glob, hashlib, json, os, random, re, sys, time
import pyarrow as pa, pyarrow.parquet as pq
O = sys.argv[1]; os.makedirs(O, exist_ok=True)
from datasets import load_dataset
CAP = int(os.environ.get("CAP", "40000")); rng = random.Random(1206)
L = "ABCDEFGHIJ"
H = lambda *a: int(hashlib.sha256("|".join(map(str, a)).encode()).hexdigest()[:12], 16)
card = collections.Counter(); t0 = time.time()
def log(*a): print(f"{time.time() - t0:7.0f}s", *a, flush=True)


RT_LOST = re.compile(r"\b(aery|aeries|aerial|aerioles|hea|impoant|poion|poions|suppoive|shoness|staed|staing|pas of|pa of|sho|sho-term|aicle|aicles|repoed|fouh|thiy|foy|ceain|ceainly)\b", re.I)


def ds(repo, config=None, split="train"):
    try:
        d = load_dataset(repo, config, split=split, trust_remote_code=False)
        log("LOADED", repo, config, split, len(d)); return d
    except Exception as e:
        err = e; signal.alarm(0)   # datasets' remote-code prompt arms SIGALRM; disarm it
    try:   # script-based repos: HF's automatic parquet conversion (refs/convert/parquet)
        d = load_dataset("parquet", data_files={split: f"hf://datasets/{repo}@refs%2Fconvert%2Fparquet/{config or 'default'}/{split}/*.parquet"}, split=split)
        signal.alarm(0); log("LOADED(parquet)", repo, config, split, len(d)); return d
    except Exception as e2:
        signal.alarm(0)
        log("SKIP", repo, config, split, type(err).__name__, str(err)[:100], "| parquet:", type(e2).__name__, str(e2)[:80]); return []


def take(d, cap=CAP):
    d = list(d); rng.shuffle(d); return d[:cap]


# ---------------------------------------------------------------- item = (src, subject, question, options|None, gold_idx|None, answer_text,
#                                                                          explanation|None, fact|None, passage|None, lang, kind)
def items():
    for r in take(ds("baber/piqa")):
        o = [r["sol1"], r["sol2"]]; g = int(r["label"]); yield ("piqa", "physical commonsense", r["goal"], o, g, o[g], None, None, None, "en", "mc")
    for r in take(ds("allenai/social_i_qa")):
        o = [r["answerA"], r["answerB"], r["answerC"]]; g = int(r["label"]) - 1
        yield ("siqa", "social commonsense", r["question"], o, g, o[g], None, None, r["context"], "en", "mc")
    ecqa = {}
    for r in ds("yangdong/ecqa"):
        ecqa[r["q_text"].strip()] = r.get("taskB") or r.get("taskA_pos")
    for r in take(ds("tau/commonsense_qa")):
        o = r["choices"]["text"]; g = r["choices"]["label"].index(r["answerKey"])
        yield ("csqa", "commonsense", r["question"], o, g, o[g], ecqa.get(r["question"].strip()), None, None, "en", "mc")
    for r in take(ds("Rowan/hellaswag")):
        WH = lambda x: re.sub(r"\s*\[(header|title|step|substeps)\]\s*", " ", x).strip()   # v1.1: strip WikiHow markup
        ctx = WH(r["ctx_a"] + " " + r["ctx_b"].capitalize()); g = int(r["label"]); en_ = [WH(e) for e in r["endings"]]
        yield ("hellaswag", r["activity_label"], ctx, en_, g, en_[g], None, None, None, "en", "continuation")
    for r in take(ds("allenai/winogrande", "winogrande_xl")):
        g = int(r["answer"]) - 1; o = [r["option1"], r["option2"]]
        yield ("winogrande", "coreference", r["sentence"], o, g, o[g], None, r["sentence"].replace("_", o[g]), None, "en", "fill")
    for cfg in ("ARC-Easy", "ARC-Challenge"):
        for r in take(ds("allenai/ai2_arc", cfg, "train")):
            if r["answerKey"] not in r["choices"]["label"]: continue
            o = r["choices"]["text"]; g = r["choices"]["label"].index(r["answerKey"])
            yield ("arc", "science", r["question"], o, g, o[g], None, None, None, "en", "mc")
    for r in take(ds("allenai/openbookqa", "additional")):
        o = r["choices"]["text"]; g = r["choices"]["label"].index(r["answerKey"])
        yield ("obqa", "science", r["question_stem"], o, g, o[g], None, r.get("fact1"), None, "en", "mc")
    for r in take(ds("allenai/sciq")):
        o = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]
        yield ("sciq", "science", r["question"], o, 3, r["correct_answer"], None, None, r["support"] or None, "en", "mc")
    for r in take(ds("allenai/qasc")):
        if r["answerKey"] not in r["choices"]["label"]: continue
        o = r["choices"]["text"]; g = r["choices"]["label"].index(r["answerKey"])
        yield ("qasc", "science", r["question"], o, g, o[g], None, (r.get("fact1", "") + " " + r.get("fact2", "")).strip() or None, None, "en", "mc")
    for r in take(ds("derek-thomas/ScienceQA")):
        if r.get("image") is not None: continue
        o = r["choices"]; g = int(r["answer"])
        exp = ((r.get("lecture") or "") + " " + (r.get("solution") or "")).strip() or None
        yield ("scienceqa", f"{r['subject']} / {r['topic']}", r["question"], o, g, o[g], exp, None, r.get("hint") or None, "en", "mc")
    for r in take(ds("openlifescienceai/medmcqa")):
        o = [r["opa"], r["opb"], r["opc"], r["opd"]]; g = int(r["cop"])
        e_ = (r.get("exp") or "")[:1500]
        if RT_LOST.search(e_): card["medmcqa_exp_rt_corrupt"] += 1; e_ = ""   # v1.1: MedMCQA explanations with every "rt" deleted (aery, hea, impoant) are dropped
        yield ("medmcqa", f"medicine / {r.get('subject_name') or ''}".strip(" /"), r["question"], o, g, o[g], e_ or None, None, None, "en", "mc")
    for r in take(ds("GBaker/MedQA-USMLE-4-options")):
        keys = sorted(r["options"]); o = [r["options"][k] for k in keys]; g = keys.index(r["answer_idx"])
        yield ("medqa", "clinical medicine", r["question"], o, g, o[g], None, None, None, "en", "mc")
    # v2 (12-06 15:20): RACE and MMLU auxiliary_train removed — fmt_follow v4.1 (0.5% of s1, chat MC) already holds 78k RACE + 44k aux
    # questions and bench_train holds both again; CSQA stays only in reasoning (ECQA) / statement form, see pick_family.
    for r in take(ds("deepmind/aqua_rat", "raw")):
        o = [re.sub(r"^[A-E]\)", "", x).strip() for x in r["options"]]; g = L.index(r["correct"])
        yield ("aqua", "mathematics", r["question"], o, g, o[g], r["rationale"], None, None, "en", "mc")
    # v3.2: MathQA dropped (space-tokenised lowercase text "8 days . after 3 days"; AQuA covers the same problem family)
    for r in take(ds("openai/gsm8k", "main")):
        ans = r["answer"].split("####")[-1].strip(); sol = re.sub(r"<<.*?>>", "", r["answer"].split("####")[0]).strip()
        yield ("gsm8k", "math word problems", r["question"], None, None, ans, sol, None, None, "en", "open")
    for r in take(ds("ucinlp/drop")):
        sp = r["answers_spans"]["spans"]
        if sp: yield ("drop", "reading comprehension", r["question"], None, None, sp[0], None, None, r["passage"], "en", "open")
    for r in take(ds("rajpurkar/squad_v2")):
        a = r["answers"]["text"]
        yield ("squad2", r["title"].replace("_", " "), r["question"], None, None, a[0] if a else "The passage does not say.", None, None, r["context"], "en", "open")
    for r in take(ds("ChilleD/StrategyQA")):
        yield ("strategyqa", r.get("term") or "general knowledge", r["question"], None, None, "Yes" if r["answer"] else "No", r.get("facts"), None, None, "en", "yesno")
    for r in take(ds("google/boolq")):
        yield ("boolq", "reading comprehension", r["question"].rstrip("?") + "?", None, None, "yes" if r["answer"] else "no", None, None, r["passage"], "en", "yesno")
    for r in take(ds("tasksource/proofwriter"), 20000):
        if r["answer"] in ("True", "False") and len(r["theory"]) < 1500:
            der = [m.group(2).strip() for m in re.finditer(r"@(\d+):\s*([^\[]+?)\[", r.get("allProofs") or "") if int(m.group(1)) >= 1]
            ex = ("From the facts and rules we can derive: " + " ".join(der[:8])) if der else None   # v2: multi-step deduction made explicit
            yield ("proofwriter", "deductive logic", r["question"], None, None, r["answer"], ex, None, r["theory"], "en", "truefalse")
    for split in ("train_r1", "train_r2", "train_r3"):
        for r in take(ds("facebook/anli", None, split), 12000):
            lab = ["entailment", "neutral", "contradiction"][int(r["label"])]
            yield ("anli", "natural language inference", r["hypothesis"], ["entailment", "neutral", "contradiction"], int(r["label"]), lab, None, None, r["premise"], "en", "nli")   # v2.1: ANLI "reason" is annotator commentary on the adversarial model, not reasoning
    for cfg in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
        for r in take(ds("EleutherAI/hendrycks_math", cfg)):                      # v2: replaces bench_train's MATH part; concise solutions only
            sol = r["solution"]; m = re.search(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", sol)
            if m and len(sol) <= 1500: yield ("math", f"mathematics / {r['type']}", r["problem"], None, None, m.group(1), sol, None, None, "en", "open")
    for r in take(ds("esnli"), 30000):                                            # v2: NLI with human-written explanations (SNLI train)
        if int(r["label"]) in (0, 1, 2) and r.get("explanation_1"):
            lab = ["entailment", "neutral", "contradiction"][int(r["label"])]
            yield ("esnli", "natural language inference", r["hypothesis"], ["entailment", "neutral", "contradiction"], int(r["label"]), lab, r["explanation_1"], None, r["premise"], "en", "nli")
    for repo in ("lucasmccabe/logiqa", "jiacheng-ye/logiqa-zh"):
        for r in take(ds(repo)):
            o = r.get("options"); g = r.get("correct_option")
            if o and g is not None:
                yield ("logiqa", "logical reasoning", r.get("query") or r.get("question"), o, int(g), o[int(g)], None, None, r.get("context"), "zh" if "zh" in repo else "en", "mc")
    for cfg in ("dialog", "mixed"):
        for r in take(ds("dataset-org/c3", cfg)):
            doc = "\n".join(r["documents"])
            for q, a, ch in zip(r["questions"]["question"], r["questions"]["answer"], r["questions"]["choice"]):
                if a in ch: yield ("c3", "中文阅读", q, ch, ch.index(a), a, None, None, doc, "zh", "mc")
    for r in take(ds("hfl/cmrc2018")):
        a = r["answers"]["text"]
        if a: yield ("cmrc2018", "中文阅读", r["question"], None, None, a[0], None, None, r["context"], "zh", "open")
    for r in take(ds("clue/clue", "ocnli")):
        if int(r["label"]) in (0, 1, 2):
            lab = ["蕴含", "中立", "矛盾"][int(r["label"])]
            yield ("ocnli", "中文推理", r["sentence2"], ["蕴含", "中立", "矛盾"], int(r["label"]), lab, None, None, r["sentence1"], "zh", "nli")
    # ---------------- v3: TRAIN splits only
    import ast as _ast
    for r in take(ds("MU-NLPC/Calc-ape210k"), 60000):                         # Chinese grade-school word problems with the equation
        eq = (r.get("equation") or "").replace("x=", "", 1).strip(); res = str(r.get("result") or "").strip()
        if not re.search(r"[-+*/]", eq) or not re.fullmatch(r"-?[0-9./()%]+", res) or len(r["question_chinese"]) < 12: card["ape_skip"] += 1; continue
        yield ("ape210k", "小学数学应用题", r["question_chinese"], None, None, res, f"列式：{eq}={res}", None, None, "zh", "open")
    for r in take(ds("math-eval/TAL-SCQ5K")):
        if "test" in str(r.get("dataset_name", "")): continue
        try: opts = [o[0]["content"].strip() for o in _ast.literal_eval(r["answer_option_list"])]; g = "ABCDE".index(r["answer_value"])
        except Exception: card["tal_skip"] += 1; continue
        ana = " ".join(_ast.literal_eval(r["answer_analysis"])) if r.get("answer_analysis") else None
        lang = "zh" if "_ch_" in str(r.get("dataset_name")) else "en"
        yield ("tal_scq", "数学竞赛" if lang == "zh" else "competition mathematics", r["problem"].strip(), opts, g, opts[g], ana, None, None, lang, "mc")
    pq_yes, pq_no = [], []
    for r in ds("qiaojin/PubMedQA", "pqa_artificial"):                          # abstract + yes/no; balanced 1:1 below (labels are ~90% yes)
        if r["final_decision"] in ("yes", "no"):
            ctx = " ".join(r["context"]["contexts"]) if isinstance(r["context"], dict) else str(r["context"])
            (pq_yes if r["final_decision"] == "yes" else pq_no).append((r["question"], ctx[:2500], r["final_decision"], r.get("long_answer")))
    rng.shuffle(pq_yes); m_ = min(len(pq_no), 15000)
    for q, c_, a_, la in pq_yes[:m_] + pq_no[:m_]:
        yield ("pubmedqa", "biomedical research", q, None, None, a_, la, None, c_, "en", "yesno")
    # v3.1: HEAD-QA dropped (machine-translated Spanish: "twenty%.", "automodelado")
    for r in take(ds("fzkuji/CMExam"), 60000):                                  # Chinese medical licensing exam, with explanations
        try: op = _ast.literal_eval(r["Options"]) if isinstance(r["Options"], str) else r["Options"]
        except Exception: continue
        keys = [x["key"] for x in op]; o = [x["value"] for x in op]
        if not r.get("Answer") or len(r["Answer"]) != 1 or r["Answer"] not in keys: card["cmexam_multi"] += 1; continue
        g = keys.index(r["Answer"]); ex_ = re.sub(r"[（(]\s*[A-E]\s*[对错]\s*[)）]", "", r.get("Explanation") or "").strip()   # "（B对）" markers cite letters
        yield ("cmexam", "临床医学", r["Question"], o, g, o[g], ex_ or None, None, None, "zh", "mc")
    for r in take(ds("coastalcph/lex_glue", "case_hold"), 45000):              # US case law: pick the holding that fits the citing context
        o = list(r["endings"]); g = int(r["label"])
        yield ("casehold", "law / case holdings", "Which holding best completes the citation in the passage?", o, g, o[g], None, None, r["context"], "en", "mc")
    def detok(x):                                                              # v3.1: Cosmos QA is space-tokenised ("I ' m", "ca n't", "day 's")
        x = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", x); x = re.sub(r"(\w) ' (\w)", r"\1'\2", x)
        return re.sub(r" ([,.;:!?)])", r"\1", re.sub(r"\( ", "(", x)).strip()
    for r in take(ds("allenai/cosmos_qa")):
        o = [detok(r[f"answer{i}"]) for i in range(4)]; g = int(r["label"])
        yield ("cosmosqa", "commonsense reading", detok(r["question"]), o, g, o[g], None, None, detok(r["context"]), "en", "mc")
    for r in take(ds("allenai/quartz")):
        o = list(r["choices"]["text"]); g = list(r["choices"]["label"]).index(r["answerKey"])
        yield ("quartz", "qualitative science", r["question"], o, g, o[g], None, r.get("para"), None, "en", "mc")
    for r in take(ds("allenai/ropes")):
        a_ = r["answers"]["text"]
        if a_: yield ("ropes", "science reasoning", r["question"], None, None, a_[0], None, None, r["background"].strip() + "\n\n" + r["situation"].strip(), "en", "open")
    # v3.1: WIQA dropped (templated, ungrammatical stems: "suppose above standard filter happens, how will it affect ...")
    try:                                                                       # concise worked solutions (Llama-3.1-405B), CC-BY-4.0; 2 of 32 files only (disk)
        om = load_dataset("parquet", data_files={"train": [f"hf://datasets/nvidia/OpenMathInstruct-2/data/train-0000{k}-of-00032.parquet" for k in (0, 1)]}, split="train")
        log("LOADED omi2 files 0-1", len(om)); om = om.shuffle(seed=1206)
    except Exception as e: log("SKIP omi2", type(e).__name__, str(e)[:100]); om = []
    n_om = 0
    for r in om:
        if n_om >= 150000: break
        sol = r["generated_solution"]
        if len(sol) > 1200 or not r.get("expected_answer"): continue
        n_om += 1; yield ("omi2", "mathematics", r["problem"], None, None, str(r["expected_answer"]), sol, None, None, "en", "open")


# ---------------------------------------------------------------- rendering
FAM = [("mc_olmes", 18), ("mc_mmlu", 15), ("mc_variant", 12), ("cloze", 14), ("open", 10), ("explain", 10), ("truefalse", 8), ("statement", 13)]
def pick_family(key, it):
    src, subj, q, opts, g, ans, exp, fact, psg, lang, kind = it
    if src == "omi2": return "explain"                                       # v3.1: never a bare answer for OMI-2 augmented problems
    if exp and H("exf", key) % 100 < 50: return "explain"                    # v2: reasoning-bearing renders for half of the explained items
    if src == "csqa": return "explain" if exp and H("cs", key) % 2 else "statement"   # v2: CSQA MC already in fmt_follow / bench_train
    r = H("fam", key) % 100; acc = 0; fam = "cloze"
    for f, w in FAM:
        acc += w
        if r < acc: fam = f; break
    if kind in ("open",) and fam.startswith("mc"): fam = "open"
    if kind in ("yesno", "truefalse") and fam not in ("statement",): fam = kind
    if fam == "explain" and not exp: fam = "mc_olmes" if opts else "open"
    if fam == "statement" and not (fact or exp or psg or kind in ("fill",)): fam = "cloze" if opts or ans else "open"
    if fam == "truefalse" and not opts: fam = "open"
    if not opts and fam.startswith("mc"): fam = "open"
    return fam


def shuffled(key, opts, g):
    """reorder options so the key sits on a uniformly drawn letter (exact balance over many items via the hash)"""
    k = len(opts); tgt = H("pos", key) % k; rest = [o for i, o in enumerate(opts) if i != g]
    rr = random.Random(H("shuf", key)); rr.shuffle(rest); out = rest[:tgt] + [opts[g]] + rest[tgt:]
    return out, tgt


LETTER_EXP = {"aqua", "medmcqa", "cmexam", "tal_scq"}


def zh(lang, en, cn): return cn if lang == "zh" else en


def render(it, fam, key):
    src, subj, q, opts, g, ans, exp, fact, psg, lang, kind = it
    q = (q or "").strip(); ctx = (psg.strip() + "\n\n") if psg else ""
    if kind == "fill": q = q.replace("_", "___")
    if fam in ("mc_olmes", "mc_mmlu", "mc_variant", "explain") and opts:
        o, t = shuffled(key, opts, g)
        if fam == "explain" and src in LETTER_EXP: o, t = list(opts), g     # v2.1: explanation cites original letters ("Ans. D", "answer is d")
        if fam == "mc_olmes":
            return ctx + zh(lang, "Question: ", "问题：") + q + "\n" + "\n".join(f" {L[i]}. {x}" for i, x in enumerate(o)) + zh(lang, f"\nAnswer: {L[t]}", f"\n答案：{L[t]}")
        if fam == "mc_mmlu":
            head = zh(lang, f"The following are multiple choice questions (with answers) about {subj}.\n\n", f"以下是关于{subj}的单项选择题。\n\n") if H("hd", key) % 2 else ""
            return head + ctx + q + "\n" + "\n".join(f"{L[i]}. {x}" for i, x in enumerate(o)) + zh(lang, f"\nAnswer: {L[t]}", f"\n答案：{L[t]}")
        if fam == "mc_variant":
            v = H("var", key) % 4
            lab = [lambda i: f"({L[i]})", lambda i: f"{L[i]})", lambda i: f"{i + 1}.", lambda i: f"{L[i].lower()}."][v]
            key_s = [f"({L[t]})", f"{L[t]}", f"{t + 1}", f"{L[t].lower()}"][v]
            tail = [zh(lang, f"The answer is {key_s}.", f"正确答案是{key_s}。"), zh(lang, f"Correct answer: {key_s}", f"答案：{key_s}")][H("tl", key) % 2]
            return ctx + q + "\n" + "\n".join(f"{lab(i)} {x}" for i, x in enumerate(o)) + "\n" + tail
        e = (exp or "").strip().replace("\n", " ")[:1200]
        e = re.sub(r"(?i)[\s.;,]*(so\s+)?(the\s+)?(correct\s+)?(answer|ans|option)\s*(is|:|=)?\s*\(?[a-e]\)?\s*\.?\s*$", ".", e).strip()   # v2.1
        if H("ex", key) % 10 < 7:
            return ctx + zh(lang, "Question: ", "问题：") + q + "\n" + "\n".join(f"{L[i]}. {x}" for i, x in enumerate(o)) + zh(lang, f"\nAnswer: Let's think step by step. {e} So the answer is ({L[t]}).", f"\n解答：{e} 所以答案是（{L[t]}）。")
        return ctx + zh(lang, "Question: ", "问题：") + q + "\n" + "\n".join(f"{L[i]}. {x}" for i, x in enumerate(o)) + zh(lang, f"\nAnswer: {L[t]}\nExplanation: {e}", f"\n答案：{L[t]}\n解析：{e}")
    if fam == "cloze":
        if kind == "continuation": return ctx + q + " " + ans.strip()
        if kind == "fill": return q.replace("___", ans)
        return ctx + zh(lang, "Question: ", "问题：") + q + zh(lang, "\nAnswer: ", "\n答案：") + ans.strip()
    if fam == "explain" and not opts:                                         # v2: worked solution, then the short answer
        e = (exp or "").strip()[:1500]
        if kind == "truefalse": return ctx + f"Statement: {q}\nReasoning: {e}\nSo the statement is {ans}."
        if kind == "yesno": return zh(lang, f"Question: {q}\nReasoning: {e}\nSo the answer is {ans}.", f"问题：{q}\n推理：{e}\n所以答案是{ans}。")
        return zh(lang, f"Problem: {q}\nSolution: {e}\nThe answer is {ans}.", f"题目：{q}\n解答：{e}\n答案是{ans}。")
    if fam == "open":
        if kind == "open" and exp and src == "gsm8k": return f"Question: {q}\nAnswer: {exp}\nThe answer is {ans}."
        return ctx + zh(lang, "Q: ", "问：") + q + zh(lang, "\nA: ", "\n答：") + ans.strip()
    if fam == "yesno":
        return ctx + zh(lang, "Question: ", "问题：") + q + zh(lang, "\nAnswer: ", "\n答案：") + ans
    if fam == "truefalse" and kind == "truefalse":
        return ctx + zh(lang, f"Statement: {q}\nTrue or False? Answer: {ans}", f"陈述：{q}\n对还是错？答案：{'对' if ans == 'True' else '错'}")
    if fam == "truefalse" and opts:
        want_true = H("tf", key) % 2 == 0; wrong = [o for i, o in enumerate(opts) if i != g]
        cand = opts[g] if want_true or not wrong else wrong[H("tw", key) % len(wrong)]
        card["tf_true" if want_true or not wrong else "tf_false"] += 1
        return ctx + zh(lang, f"Question: {q}\nProposed answer: {cand}\nIs the proposed answer correct? Answer: {'Yes' if cand == opts[g] else 'No'}",
                        f"问题：{q}\n给出的答案：{cand}\n这个答案正确吗？答案：{'是' if cand == opts[g] else '否'}")
    if fam == "statement":   # anti-format: knowledge as plain text, no question / answer markers
        parts = []
        if psg and kind in ("open", "mc") and src in ("sciq",): parts.append(psg.strip())
        if fact: parts.append(fact.strip())
        if exp: parts.append(exp.strip()[:1500])
        if kind == "fill": parts.append(q.replace("___", ans))
        if kind == "continuation": parts.append(q + " " + ans.strip())
        if not parts: return ctx + zh(lang, "Question: ", "问题：") + q + zh(lang, "\nAnswer: ", "\n答案：") + ans.strip()
        return "\n".join(dict.fromkeys(p for p in parts if p))
    return ctx + zh(lang, "Question: ", "问题：") + q + zh(lang, "\nAnswer: ", "\n答案：") + str(ans)


# ---------------------------------------------------------------- decontamination (same eval index as k4_synth_build.py)
def words(t): return re.findall(r"[a-z0-9]+", t.lower())
def grams(t, n=13):
    w = words(t); return {hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}
def cgrams(t, n=13):
    s = re.sub(r"\s", "", t); return {hash(s[i:i + n]) for i in range(len(s) - n + 1)}
def strings(v):
    if isinstance(v, str): yield v
    elif isinstance(v, dict):
        for x in v.values(): yield from strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v: yield from strings(x)
EVAL13, ZH13 = set(), set()
for root in ["/opt/flag_eval/raw_evals", "/opt/flag_eval/lm_tasks", "/opt/flag_eval/ueval_v1/data", "/opt/flag_eval/tasks_epodecode", "/opt/flag_eval/gpqa_local",
             "/opt/flag_eval/epodebench_full", "/opt/hf_eval/datasets"]:
    for p in glob.glob(f"{root}/**/*", recursive=True):
        if os.path.isdir(p) or os.path.getsize(p) > 2_000_000_000: continue
        b_ = os.path.basename(p).lower()
        if "train" in b_ or b_.startswith("cache-"): continue   # v1.1 fix: the HF eval cache also holds train splits (they emptied GSM8K/BoolQ/WinoGrande); index eval splits only
        try:
            if p.endswith(".parquet"): rows = pq.read_table(p).to_pylist()
            elif p.endswith(".arrow"):
                with pa.memory_map(p) as s_:
                    try: rows = pa.ipc.open_stream(s_).read_all().to_pylist()
                    except Exception: rows = pa.ipc.open_file(s_).read_all().to_pylist()
            elif p.endswith((".jsonl", ".json")):
                txt = open(p, errors="ignore").read()
                try: rows = [json.loads(txt)]
                except Exception: rows = [json.loads(l) for l in txt.splitlines() if l.strip().startswith(("{", "["))]
            else: continue
        except Exception: continue
        for row in rows:
            for s in strings(row):
                if len(s) > 40: EVAL13 |= grams(s)
                if len(s) > 20 and re.search(r"[一-鿿]", s): ZH13 |= cgrams(s)
log("EVAL13", len(EVAL13), "ZH13", len(ZH13))
def dirty(it):
    src, subj, q, opts, g, ans, exp, fact, psg, lang, kind = it
    body = " ".join(str(x) for x in [psg or "", q or "", " ".join(str(o) for o in (opts or [])), ans] if x)
    if lang == "zh": return bool(cgrams(body) & ZH13)
    return bool(grams(body) & EVAL13)


# ---------------------------------------------------------------- build
# v2.1: MedMCQA lost every "rt" in parts of its text (aery, hea, Hamaomatous). Build a vocabulary from clean English sources and drop any
# MedMCQA item with a token that is not a word but becomes one when "rt" is inserted somewhere.
ALL = list(items()); VOC = collections.Counter()
for it in ALL:
    if it[0] in ("medqa", "squad2", "drop", "sciq", "scienceqa", "arc", "obqa", "qasc", "csqa", "strategyqa"):
        VOC.update(re.findall(r"[a-z]{3,}", " ".join(str(x) for x in [it[2], " ".join(map(str, it[3] or [])), it[6] or "", it[8] or ""]).lower()))
VOCS = {w for w, c in VOC.items() if c >= 2}
def rt_lost(text):
    for w in set(re.findall(r"[a-z]{3,}", text.lower())):
        if w in VOCS: continue
        for i in range(1, len(w)):
            if (w[:i] + "rt" + w[i:]) in VOCS: return True
    return False
def en_norm(x):                                                             # v3.2: source texts carry " , " / " 's" / " n't" tokenisation spaces
    if not isinstance(x, str) or not x: return x
    x = re.sub(r"(\w) n't\b", r"\1n't", x); x = re.sub(r"(\w) '(s|m|re|ve|ll|d)\b", r"\1'\2", x)
    x = re.sub(r"(?<=\S) ([,;:!?])(?=\s|$)", r"\1", x); x = re.sub(r"(?<=[A-Za-z0-9)\]]) \.(?=\s+[A-Za-z]|$)", ".", x)
    return re.sub(r"\( (?=\S)", "(", re.sub(r"(?<=\S) \)", ")", x))
def norm_item(it):
    if it[9] != "en": return it
    return (it[0], it[1], en_norm(it[2]), [en_norm(o) for o in it[3]] if it[3] else it[3], it[4], en_norm(it[5]), en_norm(it[6]), en_norm(it[7]), en_norm(it[8]), it[9], it[10])
ALL = [norm_item(it) for it in ALL]
LETTER_CITE = re.compile(r"(?i)\b(?:ans(?:wer)?\.?\s*(?:is|:)?\s*['\"(]?)([a-e])\b")
by = collections.defaultdict(list); seen = set()
for it in ALL:
    if it[0] == "medmcqa" and rt_lost(" ".join(str(x) for x in [it[2], " ".join(map(str, it[3] or [])), it[6] or ""])): card["medmcqa_rt_lost_item"] += 1; continue
    if it[6] and it[0] in ("aqua", "medmcqa", "cmexam", "tal_scq") and it[4] is not None:
        cites = [c.lower() for c in LETTER_CITE.findall(str(it[6]))]
        if cites and any(c != "abcde"[it[4]] for c in cites): it = it[:6] + (None,) + it[7:]; card["exp_letter_conflict_dropped"] += 1
    if it[3] is not None: it = it[:3] + ([str(o) for o in it[3]],) + it[4:]
    it = it[:5] + (str(it[5]),) + it[6:]
    src = it[0]; key = f"{src}|{it[2]}|{it[5]}|{(str(it[8] or ''))[:200]}"
    if key in seen: card["dup"] += 1; continue
    seen.add(key); card[f"read_{src}"] += 1
    if not it[2] or not str(it[5]).strip(): card["empty"] += 1; continue
    if dirty(it): card[f"decon_{src}"] += 1; continue
    fam = pick_family(key, it)
    if src == "qasc" and fam in ("cloze", "open"): fam = "statement" if it[7] else "mc_olmes"   # v1.1: QASC answers are odd without options
    t = render(it, fam, key)
    if not t or len(t) < 20: card["render_empty"] += 1; continue
    by[src].append((fam, t, str(it[5]) if it[10] == "yesno" else None)); card[f"fmt_{fam}"] += 1
for src in list(by):                                  # yes/no sources: exactly balanced (BoolQ train is 62% yes)
    yn = [x for x in by[src] if x[2] is not None]
    if yn:
        ys = [x for x in yn if x[2].lower() == "yes"]; ns = [x for x in yn if x[2].lower() == "no"]; m = min(len(ys), len(ns))
        by[src] = [x for x in by[src] if x[2] is None] + ys[:m] + ns[:m]; card[f"yn_balanced_{src}"] = 2 * m
by = {k: [(f, t) for f, t, _ in v] for k, v in by.items()}
log("items", sum(len(v) for v in by.values()), {k: len(v) for k, v in by.items()})
docs = []
for src, lst in by.items():
    rr = random.Random(H("pack", src)); rr.shuffle(lst)
    same = collections.defaultdict(list)
    for fam, t in lst: same[fam].append(t)
    for fam, ts in same.items():                     # 60%: documents of 1-5 items of one source and one format (few-shot-like)
        cut = int(len(ts) * 0.6); i = 0
        while i < cut:
            k = rr.randint(1, 5); docs.append(dict(text="\n\n".join(ts[i:i + k]), src=src, fmt=fam)); i += k
        for t in ts[cut:]: docs.append(dict(text=t, src=src, fmt="mixed:" + fam))
mixed = [d for d in docs if d["fmt"].startswith("mixed:")]; docs = [d for d in docs if not d["fmt"].startswith("mixed:")]
rr = random.Random(7); rr.shuffle(mixed); i = 0
while i < len(mixed):                                # 40%: mixed-source, mixed-format documents
    k = rr.randint(1, 4); grp = mixed[i:i + k]; i += k
    docs.append(dict(text="\n\n".join(g["text"] for g in grp), src="+".join(sorted({g["src"] for g in grp})), fmt="mixed"))
rr.shuffle(docs)
with open(f"{O}/docs.jsonl", "w") as f:
    for d in docs: f.write(json.dumps(d, ensure_ascii=False) + "\n")
json.dump(dict(card=dict(card), docs=len(docs), per_src={k: len(v) for k, v in by.items()}), open(f"{O}/STATS.json", "w"), indent=1, ensure_ascii=False)
log("QFORM_BUILD_DONE docs", len(docs))
