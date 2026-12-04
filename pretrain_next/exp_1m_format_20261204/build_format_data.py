#!/usr/bin/env python3
"""build_format_data.py OUT_DIR   [v2 12-04 21:00 Dubai: stricter evidence + paired MC/open renderings]\n (experiment pod, CPU; 2026-12-04


Goal: teach WHEN and HOW to answer multiple-choice questions, without making the model turn open questions into option lists.
Sources (training splits only, already on the shared volume, no download): RACE train (exam reading comprehension, 87,866 q) and
CommonsenseQA train (9,741 q). Deliberately NOT ARC / OBQA / SciQ / HellaSwag / WinoGrande / MMLU-aux: their test sets are in our eval
suite, so any gain there could be in-distribution training instead of format learning. Gains on MMLU / CMMLU / BBH letters then measure
transfer of the FORMAT skill.

Quality and bias controls (all reported in DATA_CARD.json):
  * text cleanup: whitespace runs collapsed, space before punctuation removed; items with empty / duplicate options dropped
  * order-dependent options ("all of the above", "none of the above", "both A and B", "A and B", ...) -> item dropped (cannot be shuffled)
  * correct-letter balance: options are re-permuted so the correct letter cycles exactly evenly over the positions (RACE's original
    letters are skewed: C 27%, A 22%)
  * length bias: RACE's correct option is the longest one 30.7% of the time (chance 25%); such items are kept with probability 0.752 so
    the final share is ~25%
  * decontamination: any item sharing a word 13-gram with an eval set (MMLU, MMLU-Pro, ARC, OBQA, SciQ, HellaSwag, CSQA val, RACE test,
    BoolQ, PIQA, WinoGrande, AGIEval, BBH, LogiQA, TruthfulQA, SIQA, GPQA) is dropped
  * no generated facts: every answer and explanation comes from the source item or is quoted from its own passage
Document types (one per rendering of an item; an item can appear as several types, which is what teaches the condition):
  T1 exam text: passage, question, lettered options, answer line (styles vary; 10% of RACE articles as a multi-question test with the
     answer key at the end)
  T2 explained answer: as T1 plus an evidence explanation quoted from the passage ("The passage says: ...") before the answer; only when one
     sentence clearly supports the correct option and not a distractor (educational, verifiable)
  T3 open question: NO options; blanks are filled to a statement, "?" questions answered with the option text; "which of the following"
     questions are never used open
  T4 chat MC: the user gives options and asks to choose -> the assistant answers with the letter (+ option text, sometimes the quoted
     evidence), ends with END
  T5 chat open: the user asks without options -> the assistant answers in plain words, never with letters or option lists, ends with END
Chat format = the flagship chat slice: EOT <|user|>(4) "\\n"+user <|assistant|>(5) "\\n"+reply END(9). Text docs = EOT + text.
Rows: one token stream packed into rows of 4097 tokens (EOT-separated), written to rows.u16; samples of every type in SAMPLES.md."""
import collections, glob, hashlib, json, os, random, re, sys
import pyarrow.parquet as pq
from tokenizers import Tokenizer
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
RAW = "/opt/exp/fmt/raw"; DECON = "/opt/exp/fmt/decon_raw"
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
EOT, USER, ASSIST, END = 0, 4, 5, 9
SEQ = 4097
card = collections.defaultdict(collections.Counter)

def H(*xs):
    return int(hashlib.sha256("|".join(map(str, xs)).encode()).hexdigest()[:12], 16)

def clean(t):
    t = t.replace("\r", "")
    t = re.sub(r"[ \t ]+", " ", t)
    t = re.sub(r" +([,.;:!?])", r"\1", t)
    t = "\n".join(l.strip() for l in t.split("\n"))
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

ORDER_DEP = re.compile(r"\b(all|none|both|neither) of (the )?(above|them|these)\b|\b(both|either|neither) [a-d] (and|or|nor) [a-d]\b|^[a-d] (and|or) [a-d]$|"
                       r"\ball (the )?above\b|^(a|b|c|d)\s*,", re.I)

# ---------------- decontamination: word 13-grams of the eval sets
def words(t):
    return re.findall(r"[a-z0-9]+", t.lower())
def grams(t, n=13):
    w = words(t)
    return {hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}
def strings(v):
    if isinstance(v, str): yield v
    elif isinstance(v, dict):
        for x in v.values(): yield from strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v: yield from strings(x)
EVAL13 = set(); nfiles = 0
for p in sorted(glob.glob(f"{DECON}/**/*.parquet", recursive=True)):
    for row in pq.read_table(p).to_pylist():
        for s in strings(row):
            if len(s) > 40: EVAL13 |= grams(s)
    nfiles += 1
card["decon"]["eval_files"] = nfiles; card["decon"]["eval_13grams"] = len(EVAL13)
def contaminated(*texts):
    return any(g in EVAL13 for t in texts for g in grams(t))

# ---------------- items
LET = "ABCDE"
items = []
for r in pq.read_table(f"{RAW}/race_train.parquet").to_pylist():
    opts = [clean(o) for o in r["options"]]; q = clean(r["question"]); art = clean(r["article"]); a = "ABCD".index(r["answer"])
    card["race"]["read"] += 1
    if not q or not art or any(not o for o in opts) or len({o.lower() for o in opts}) < 4: card["race"]["drop_bad_options"] += 1; continue
    if any(ORDER_DEP.search(o) for o in opts): card["race"]["drop_order_dependent"] += 1; continue
    if not (300 <= len(art) <= 5000): card["race"]["drop_article_length"] += 1; continue
    items.append(dict(src="race", id=r["example_id"] + "|" + q[:40], art=art, q=q, opts=opts, a=a))
for r in pq.read_table(f"{RAW}/csqa_train.parquet").to_pylist():
    opts = [clean(o) for o in r["choices"]["text"]]; q = clean(r["question"]); a = r["choices"]["label"].index(r["answerKey"])
    card["csqa"]["read"] += 1
    if not q or any(not o for o in opts) or len({o.lower() for o in opts}) < len(opts): card["csqa"]["drop_bad_options"] += 1; continue
    items.append(dict(src="csqa", id=r["id"], art="", q=q, opts=opts, a=a))
# length bias (RACE): keep correct-is-strictly-longest items with p = 0.752
kept = []
for it in items:
    L = [len(o) for o in it["opts"]]; longest = L[it["a"]] == max(L) and L.count(max(L)) == 1
    card[it["src"]]["correct_longest_before"] += longest
    if it["src"] == "race" and longest and (H("len", it["id"]) % 1000) / 1000 >= 0.752:
        card["race"]["drop_length_bias"] += 1; continue
    card[it["src"]]["correct_longest_after"] += longest
    kept.append(it)
items = kept
# decontamination
kept = []
for it in items:
    if contaminated(it["art"], it["q"] + " " + " ".join(it["opts"])): card[it["src"]]["drop_decon"] += 1; continue
    kept.append(it)
items = kept
for it in items: card[it["src"]]["kept"] += 1
# balanced letters: within each source and option count, sort by hash and give the correct answer position i % k
by = collections.defaultdict(list)
for it in items: by[(it["src"], len(it["opts"]))].append(it)
for (src, k), group in by.items():
    group.sort(key=lambda it: H("order", it["id"]))
    for i, it in enumerate(group):
        t = i % k; rng = random.Random(H("perm", it["id"]))
        others = [o for j, o in enumerate(it["opts"]) if j != it["a"]]; rng.shuffle(others)
        it["opts"] = others[:t] + [it["opts"][it["a"]]] + others[t:]; it["a"] = t
        card["letters"][f"{src}_k{k}_{LET[t]}"] += 1

# ---------------- evidence (T2 / some T4): a passage sentence that clearly supports the correct option and not a distractor
STOP = set("a an the of to in on at for and or but is are was were be been it its this that these those he she they we you i his her their our "
           "your my me him them as by with from into about than then so not no yes do does did can could will would should may might must "
           "have has had what which who whom whose why how when where because if".split())
def content(t):
    return {w for w in words(t) if w not in STOP and len(w) > 2}
INFER = re.compile(r"main idea|mainly|best title|purpose|attitude|infer|we can (learn|know|conclude)|implies|suggest|probably|"
                   r"author (wants|wrote|thinks|feels)|\bnot true\b|\bexcept\b|which of the following", re.I)
def evidence(it):
    """v2 (12-04 21:00 Dubai): one complete passage sentence that contains BOTH the question's key words and the correct option's key words,
    and supports no distractor as well. Inference questions (main idea, title, purpose, attitude, 'which of the following', NOT/EXCEPT)
    never get a quoted explanation: one sentence does not explain them."""
    if not it["art"] or INFER.search(it["q"]): return None
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", it["art"]) if 40 <= len(s.strip()) <= 300 and s.strip()[-1] in ".!?\"'"]
    ca = content(it["opts"][it["a"]]); cq = content(it["q"])
    if len(ca) < 2 or len(cq) < 2: return None
    best, bs = None, 0.0
    for s in sents:
        cs = content(s); sa = len(ca & cs) / len(ca); sq = len(cq & cs) / len(cq)
        if sa >= 0.6 and sq >= 0.4 and sa + sq > bs: best, bs = s, sa + sq
    if not best: return None
    cs = content(best); sa = len(ca & cs) / len(ca)
    for j, o in enumerate(it["opts"]):
        if j != it["a"] and content(o) and len(content(o) & cs) / len(content(o)) >= sa - 0.1: return None
    return best

# ---------------- renderings
STYLE = [("{L}. {o}", 40), ("({L}) {o}", 25), ("{L}) {o}", 20), ("{L}: {o}", 15)]
def pick(rng, choices):
    tot = sum(w for _, w in choices); x = rng.random() * tot
    for c, w in choices:
        x -= w
        if x < 0: return c
    return choices[-1][0]
def opt_block(it, style):
    return "\n".join(style.format(L=LET[j], o=o) for j, o in enumerate(it["opts"]))
def answer_line(it, rng):
    L, o = LET[it["a"]], it["opts"][it["a"]]
    return pick(rng, [(f"Answer: {L}", 45), (f"Answer: {L}. {o}", 25), (f"The answer is ({L}).", 15), (f"Correct answer: {L}", 15)])
HEAD_MC = [("", 40), ("Read the passage and choose the best answer.\n\n", 20), ("Choose the correct answer.\n\n", 15),
           ("Reading comprehension. Select the option that best answers each question.\n\n", 15), ("Multiple choice.\n\n", 10)]
def statement(it):
    """open answer: fill a single blank with the answer text, or answer a '?' question with it; None if not usable open"""
    q, o = it["q"], it["opts"][it["a"]]
    if re.search(r"which of the following|following (is|are|statements)|according to the (passage|text), which|\bnot true\b|\bexcept\b|"
                 r"\bbest title\b|\bmain idea\b|\bfrom the passage we (can|know)|we can (learn|infer|know)", q, re.I):
        return None
    if q.count("_") >= 1:
        parts = re.split(r"_+", q)
        if len(parts) != 2: return None
        s = (parts[0] + o + parts[1]).strip()
        s = re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"\s+", " ", s))
        if not s.endswith((".", "!", "?")): s += "."
        return ("fill", s[0].upper() + s[1:])
    if q.endswith("?"):
        return ("qa", o if o.endswith((".", "!", "?")) else o + ".")
    return None
def text_doc(s):
    return [EOT] + tok.encode(s, add_special_tokens=False).ids
def chat_doc(user, reply):
    return [EOT, USER] + tok.encode("\n" + user, add_special_tokens=False).ids + [ASSIST] + tok.encode("\n" + reply, add_special_tokens=False).ids + [END]
CHAT_MC_ASK = [("Choose the correct answer.", 25), ("Which option is correct?", 20), ("Pick one option and give its letter.", 15),
               ("Select the best answer from the options above.", 20), ("Answer with the correct option.", 20)]
docs = []; samples = collections.defaultdict(list)
def add(kind, ids, preview):
    docs.append(ids); card["types"][kind] += 1; card["type_tokens"][kind] += len(ids)
    if len(samples[kind]) < 4: samples[kind].append(preview)
race_by_art = collections.defaultdict(list)
for it in items:
    if it["src"] == "race": race_by_art[it["art"]].append(it)
# RACE: per article. 10% of articles -> one multi-question test with an answer key at the end; the rest per question
for art, group in sorted(race_by_art.items(), key=lambda kv: H("art", kv[0][:200])):
    rng = random.Random(H("artr", art[:200]))
    if rng.random() < 0.10 and len(group) >= 2:
        style = pick(rng, STYLE); body = pick(rng, HEAD_MC) + art + "\n\n"
        for n, it in enumerate(group, 1): body += f"{n}. {it['q']}\n{opt_block(it, style)}\n\n"
        key = "Answer key: " + " ".join(f"{n}. {LET[it['a']]}" for n, it in enumerate(group, 1))
        add("T1_exam_key", text_doc(body + key), body[-300:] + key); continue
    for it in group:
        # v2: every item gets ONE multiple-choice rendering (T1 text / T2 explained / T4 chat, letters only because options are shown) and,
        # when the question can be asked without options, ALSO one open rendering of the same question (T3 text / T5 chat, answered in
        # words). Seeing the same question both ways is what teaches: options shown -> letter; no options -> plain answer.
        r = random.Random(H("type", it["id"])); ev = evidence(it); st = statement(it); style = pick(r, STYLE); L, o = LET[it["a"]], it["opts"][it["a"]]
        x = r.random()
        if ev and x < 0.35:
            add("T2_mc_explained", text_doc(f"{art}\n\nQuestion: {it['q']}\n{opt_block(it, style)}\nExplanation: The passage says: \"{ev}\" "
                                             f"So the answer is {L}."),
                f"...Question: {it['q']}\n{opt_block(it, style)}\nExplanation: The passage says: \"{ev}\" So the answer is {L}.")
        elif x < 0.65:
            add("T1_mc_text", text_doc(pick(r, HEAD_MC) + f"{art}\n\nQuestion: {it['q']}\n{opt_block(it, style)}\n{answer_line(it, r)}"),
                f"...Question: {it['q']}\n{opt_block(it, style)}\n{answer_line(it, r)}")
        else:
            ask = pick(r, CHAT_MC_ASK)
            reply = pick(r, [(f"{L}", 20), (f"{L}. {o}", 40), (f"The correct answer is {L}: {o}", 20)] + ([(f"{L}. {o}\n\nThe passage says: \"{ev}\"", 30)] if ev else []))
            add("T4_chat_mc", chat_doc(f"{art}\n\n{it['q']}\n{opt_block(it, style)}\n\n{ask}", reply), f"[user] ...{it['q']}\n{opt_block(it, style)}\n{ask}\n[assistant] {reply}")
        if st:
            q_open = it["q"].replace("_", "___") if st[0] == "fill" else it["q"]
            if r.random() < 0.5:
                add("T3_open_text", text_doc(f"{art}\n\nQuestion: {q_open}\nAnswer: {st[1]}"), f"...Question: {q_open}\nAnswer: {st[1]}")
            else:
                reply = st[1] if st[0] == "fill" else st[1][0].upper() + st[1][1:]
                user = it["q"] if st[0] == "qa" else "Complete the sentence: " + q_open
                add("T5_chat_open", chat_doc(f"{art}\n\n{user}", reply), f"[user] ...{user}\n[assistant] {reply}")
# CommonsenseQA: no passage, short options; MC text 55%, chat MC 30%, chat open 15% (open answers kept short and plain)
for it in sorted((i for i in items if i["src"] == "csqa"), key=lambda i: H("c", i["id"])):
    r = random.Random(H("ctype", it["id"])); x = r.random(); style = pick(r, STYLE); L, o = LET[it["a"]], it["opts"][it["a"]]
    if x < 0.55:
        add("T1_mc_text", text_doc(pick(r, [("", 50), ("Commonsense question.\n\n", 25), ("Choose the most sensible answer.\n\n", 25)]) +
                                   f"Question: {it['q']}\n{opt_block(it, style)}\n{answer_line(it, r)}"), f"Question: {it['q']}\n{opt_block(it, style)}\n{answer_line(it, r)}")
    elif x < 0.85:
        reply = pick(r, [(f"{L}", 25), (f"{L}. {o}", 50), (f"The most sensible answer is {L}: {o}", 25)])
        add("T4_chat_mc", chat_doc(f"{it['q']}\n{opt_block(it, style)}\n\n{pick(r, CHAT_MC_ASK)}", reply), f"[user] {it['q']}\n{opt_block(it, style)}\n[assistant] {reply}")
    else:
        reply = f"Most likely: {o}." if r.random() < 0.5 else f"{o[0].upper() + o[1:]}."
        add("T5_chat_open", chat_doc(it["q"], reply), f"[user] {it['q']}\n[assistant] {reply}")

# ---------------- checks on the rendered docs: letters/options only where options were shown. An open reply that LOOKS like an option
# answer (starts with "A." / "(B)" or says "the correct answer is C") is dropped with its example recorded: open answers must never
# teach letter answering.
bad_examples = []; keep_docs = []
for ids in docs:
    if ids[:2] == [EOT, USER]:
        a = ids.index(ASSIST); user = tok.decode(ids[2:a]); reply = tok.decode(ids[a + 1:-1])
        has_opts = bool(re.search(r"(?m)^\(?[A-E][.):]\s", user)) and bool(re.search(r"(?m)^\(?B[.):]\s", user))
        if not has_opts and re.search(r"(?m)^\s*\(?[A-E][.):]\s|\b[Tt]he (correct|most sensible) answer is [A-E]\b", reply):
            card["check"]["open_reply_with_letter_dropped"] += 1
            if len(bad_examples) < 8: bad_examples.append(reply[:200])
            continue
        card["check"]["chat_with_options" if has_opts else "chat_without_options"] += 1
    keep_docs.append(ids)
docs = keep_docs; card["check_examples"] = {str(i): e for i, e in enumerate(bad_examples)}
assert card["check"]["open_reply_with_letter_dropped"] <= 100, card["check"]
# ---------------- pack
order = sorted(range(len(docs)), key=lambda i: H("pack", i)); stream = []
for i in order: stream.extend(docs[i])
n = len(stream) // SEQ
import numpy as np
arr = np.asarray(stream[:n * SEQ], dtype=np.uint16).reshape(n, SEQ); arr.tofile(f"{OUT}/rows.u16")
card["pack"].update(docs=len(docs), tokens=len(stream), rows=n, dropped_tail_tokens=len(stream) - n * SEQ)
json.dump({k: dict(v) for k, v in card.items()}, open(f"{OUT}/DATA_CARD.json", "w"), indent=1)
with open(f"{OUT}/SAMPLES.md", "w") as f:
    for k, v in sorted(samples.items()):
        f.write(f"## {k}\n\n" + "\n\n---\n\n".join("```\n" + s + "\n```" for s in v) + "\n\n")
print("FORMAT_DATA", json.dumps({k: dict(card[k]) for k in ("types", "pack", "check")}), flush=True)
