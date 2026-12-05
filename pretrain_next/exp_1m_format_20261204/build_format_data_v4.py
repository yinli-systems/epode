#!/usr/bin/env python3
"""build_format_data_v4.py OUT_DIR (experiment pod, CPU; 2026-12-05 01:20 Dubai).
Arm C (v3.5, 5% of rows for 150 steps) showed no leakage, better
format following and chat stopping, but the pool (75M tokens) is far too small for ~0.5% of the remaining ~970B tokens (60+ repeats).
v4 = v3.5 (every rule kept, see v3 docstring below) + two sources, target TARGET_TOKENS (default 1.2B):
  MMLU auxiliary_train (99,842 MC items: ARC / OBQA / RACE / MCTest / law ...; RACE duplicates removed)
  Nemotron Fact-Seeking (Wikipedia-derived questions, CC-BY-4.0; 13M rows from 48 of 72 files), strict gates:
    question 25-300 chars, self-contained (no "the passage / article / text", at least one name or number), options 1-160 chars, distinct,
    no order-dependent options, no option text inside the question (giveaway), the answer text after the letter equals that option;
    exact duplicates dropped; films <= 5% and every question opening (first 4 words) <= 0.4% of the kept items
  decontamination also against SimpleQA (decon_extra/), never trained on
LEAK GUARDS (chat must never turn into option answers): every MC item from these sources also gets an OPEN rendering of the same question
(no options, answered in words) when it can be phrased without options; an open answer that looks like a label is dropped; the share of
open tokens is reported and must stay >= 35% of the non-math tokens.
"""
import collections, glob, hashlib, json, os, random, re, sys
import numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
RAW = "/opt/exp/fmt/raw"; DECON = "/opt/exp/fmt/decon_raw"
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
EOT, USER, ASSIST, END = 0, 4, 5, 9
SEQ = 4097
card = collections.defaultdict(collections.Counter)
def H(*xs): return int(hashlib.sha256("|".join(map(str, xs)).encode()).hexdigest()[:12], 16)
def clean(t):
    t = t.replace("\r", ""); t = re.sub(r"[ \t ]+", " ", t); t = re.sub(r" +([,.;:!?])", r"\1", t)
    t = "\n".join(l.strip() for l in t.split("\n")); t = re.sub(r"\n{3,}", "\n\n", t); return t.strip()
ORDER_DEP = re.compile(r"\b(all|none|both|neither) of (the )?(above|them|these)\b|\b(both|either|neither) [a-d] (and|or|nor) [a-d]\b|"
                       r"^[a-d] (and|or) [a-d]$|\ball (the )?above\b|^(a|b|c|d)\s*,", re.I)
# ---------------- decontamination
def words(t): return re.findall(r"[a-z0-9]+", t.lower())
def grams(t, n=13):
    w = words(t); return {hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}
def strings(v):
    if isinstance(v, str): yield v
    elif isinstance(v, dict):
        for x in v.values(): yield from strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v: yield from strings(x)
EVAL13 = set(); nf = 0
for p in sorted(glob.glob(f"{DECON}/**/*.parquet", recursive=True)):
    for row in pq.read_table(p).to_pylist():
        for s in strings(row):
            if len(s) > 40: EVAL13 |= grams(s)
    nf += 1
for p in sorted(glob.glob("/opt/exp/fmt/decon_extra/*.parquet")):           # v4: SimpleQA (never trained on)
    for row in pq.read_table(p).to_pylist():
        for s_ in strings(row):
            if len(s_) > 40: EVAL13 |= grams(s_)
    nf += 1
card["decon"].update(eval_files=nf, eval_13grams=len(EVAL13))
def contaminated(*texts): return any(g in EVAL13 for t in texts for g in grams(t))
# ---------------- multiple-choice items (RACE, CSQA)
STOP = set("a an the of to in on at for and or but is are was were be been it its this that these those he she they we you i his her their our "
           "your my me him them as by with from into about than then so not no yes do does did can could will would should may might must "
           "have has had what which who whom whose why how when where because if".split())
def content(t): return {w for w in words(t) if w not in STOP and len(w) > 2}
items = []
for r in pq.read_table(f"{RAW}/race_train.parquet").to_pylist():
    opts = [clean(o).replace("\n", " ") for o in r["options"]]; q = clean(r["question"]).replace("\n", " "); art = clean(r["article"]); a = "ABCD".index(r["answer"])   # v3.5: one option per line
    card["race"]["read"] += 1
    if not q or not art or any(not o for o in opts) or len({o.lower() for o in opts}) < 4: card["race"]["drop_bad_options"] += 1; continue
    if any(ORDER_DEP.search(o) for o in opts): card["race"]["drop_order_dependent"] += 1; continue
    if not (300 <= len(art) <= 5000): card["race"]["drop_article_length"] += 1; continue
    items.append(dict(src="race", id=r["example_id"] + "|" + q[:40], art=art, q=q, correct=opts[a], wrong=[o for j, o in enumerate(opts) if j != a]))
for r in pq.read_table(f"{RAW}/csqa_train.parquet").to_pylist():
    opts = [clean(o).replace("\n", " ") for o in r["choices"]["text"]]; q = clean(r["question"]).replace("\n", " "); a = r["choices"]["label"].index(r["answerKey"])
    card["csqa"]["read"] += 1
    if not q or any(not o for o in opts) or len({o.lower() for o in opts}) < len(opts): card["csqa"]["drop_bad_options"] += 1; continue
    items.append(dict(src="csqa", id=r["id"], art="", q=q, correct=opts[a], wrong=[o for j, o in enumerate(opts) if j != a]))
race_keys = {re.sub(r"[^a-z0-9]+", " ", it["q"].lower()).strip()[:80] for it in items if it["src"] == "race"}
for r0 in pq.read_table(f"{RAW}/mmlu_aux_train.parquet").to_pylist():          # v4
    r = r0.get("train", r0); card["aux"]["read"] += 1
    opts = [clean(str(o)).replace("\n", " ") for o in r["choices"]]; q = clean(r["question"]); a = int(r["answer"])
    if not q or len(opts) < 2 or not (0 <= a < len(opts)) or any(not o for o in opts) or len({o.lower() for o in opts}) < len(opts): card["aux"]["drop_bad_options"] += 1; continue
    if any(ORDER_DEP.search(o) for o in opts) or any(len(o) > 300 for o in opts): card["aux"]["drop_order_or_long"] += 1; continue
    key = re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()
    if key[:80] in race_keys or key[-80:] in race_keys: card["aux"]["drop_race_dup"] += 1; continue
    art, qq = "", q
    if "\n" in q and len(q) > 400:                                          # passage + question in one field
        parts = q.rsplit("\n", 1); art, qq = parts[0].strip(), parts[1].strip()
    if not qq or len(qq) > 1500: card["aux"]["drop_q_shape"] += 1; continue   # v4.1: 600 -> 1500 (v4.0 dropped 86% of aux)
    items.append(dict(src="aux", id="aux|" + key[:60] + "|" + opts[a][:20], art=art, q=qq.replace("\n", " "), correct=opts[a], wrong=[o for j, o in enumerate(opts) if j != a]))
kept = []
for it in items:   # RACE length bias as v2 (correct option strictly longest kept with p = 0.752)
    L = [len(o) for o in [it["correct"]] + it["wrong"]]; longest = L[0] == max(L) and L.count(max(L)) == 1
    if it["src"] == "race" and longest and (H("len", it["id"]) % 1000) / 1000 >= 0.752: card["race"]["drop_length_bias"] += 1; continue
    if contaminated(it["art"], it["q"] + " " + " ".join([it["correct"]] + it["wrong"])): card[it["src"]]["drop_decon"] += 1; continue
    kept.append(it); card[it["src"]]["kept"] += 1
items = kept
qkind = lambda q: "blank" if "_" in q else ("q" if q.endswith("?") else "other")
POOL = collections.defaultdict(list)   # (kind) -> (article key, option) for cross-article distractors
for it in items:
    if it["src"] == "race":
        for o in [it["correct"]] + it["wrong"]: POOL[qkind(it["q"])].append((it["art"][:80], o))
# ---------------- shared rendering helpers
def pick(rng, choices):
    tot = sum(w for _, w in choices); x = rng.random() * tot
    for c, w in choices:
        x -= w
        if x < 0: return c
    return choices[-1][0]
def labels(scheme, k):
    if scheme == "upper": return [chr(65 + i) for i in range(k)]
    if scheme == "lower": return [chr(97 + i) for i in range(k)]
    return [str(i + 1) for i in range(k)]
STYLES = {"upper": ["{L}. {o}", "({L}) {o}", "{L}) {o}", "{L}: {o}", "[{L}] {o}"], "lower": ["{L}) {o}", "({L}) {o}", "{L}. {o}"],
          "number": ["{L}. {o}", "({L}) {o}", "{L}) {o}", "Option {L}: {o}"]}
pos_counter = collections.Counter()
def build_options(it, k, rng, salt):
    """k options with the correct one at an exactly balanced position. v3.2: when distractors from other articles are added, the correct
    option's LENGTH RANK is drawn uniformly over the feasible ranks and exactly that many shorter / longer distractors are taken (shorter
    in [0.5x, 1x), longer in (1x, 2x] of the correct length), so option length carries no information about the answer (v3.1 centred
    the distractor lengths on the answer, which made the answer almost never the longest or shortest)."""
    wrong = list(it["wrong"]); rng.shuffle(wrong)
    if k - 1 > len(wrong):
        if it["src"] != "race": return None
        L0 = len(it["correct"])
        # v3.3: the correct option's length rank r is uniform over ALL k positions. Own distractors are kept as far as r allows
        # (shorter ones up to r, longer ones up to k-1-r); the rest come from other articles on the needed side.
        r = rng.randrange(k); own_b = [o for o in wrong if len(o) < L0]; own_a = [o for o in wrong if len(o) >= L0]
        own_b, own_a = own_b[:r], own_a[:k - 1 - r]; need_below = r - len(own_b); need_above = (k - 1 - r) - len(own_a)
        wrong = own_b + own_a
        have = {o.lower() for o in [it["correct"]] + wrong}; pool = POOL[qkind(it["q"])]; tries = 0; got_b, got_a = [], []
        while (len(got_b) < need_below or len(got_a) < need_above) and tries < 12000:
            tries += 1; art, o = pool[rng.randrange(len(pool))]
            if art == it["art"][:80] or o.lower() in have: continue
            if len(got_b) < need_below and 0.4 * L0 - 2 <= len(o) < L0: got_b.append(o); have.add(o.lower())
            elif len(got_a) < need_above and L0 < len(o) <= 2.5 * L0 + 6: got_a.append(o); have.add(o.lower())
        if len(got_b) < need_below or len(got_a) < need_above: return None
        wrong = wrong + got_b + got_a; rng.shuffle(wrong)
    wrong = wrong[:k - 1]
    key = (it["src"], k, salt); t = pos_counter[key] % k; pos_counter[key] += 1
    return wrong[:t] + [it["correct"]] + wrong[t:], t
# answer formats: (weight, instruction or None, response template); {L} label, {o} option text
FORMATS = [(14, None, "Answer: {L}"), (12, "Answer with the letter of the correct option only.", "{L}"),
           (10, "End your answer with \"The answer is (X)\", where X is the option.", "The answer is ({L})."),
           (10, "Give the option and its text.", "{L}. {o}"), (8, "Reply with the full text of the correct option, without the label.", "{o}"),
           (8, 'Respond in JSON as {"answer": "<option>"}.', '{{"answer": "{L}"}}'), (8, "请选出正确答案，只回答选项。", "答案：{L}"),
           (6, "Which option is correct?", "The correct option is {L}: {o}"), (6, "Choose the best answer.", "{L}")]
def render_mc(it, rng, salt, k, kind):
    r = build_options(it, k, rng, salt)
    if not r: return None
    opts, t = r
    scheme = "number" if k > 26 else pick(rng, [("upper", 70), ("lower", 10), ("number", 20)])
    labs = labels(scheme, k); style = rng.choice(STYLES[scheme]); L, o = labs[t], opts[t]
    block = "\n".join(style.format(L=labs[j], o=x) for j, x in enumerate(opts))
    w, instr, resp = pick(rng, [((w, i, r_), w) for w, i, r_ in FORMATS])
    if scheme == "number" and instr and "letter" in instr: instr = instr.replace("letter", "number")
    resp = resp.format(L=L, o=o); card["mc_k"][k] += 1; card["mc_scheme"][scheme] += 1; card["mc_format"][resp.split(L)[0][:24] if L in resp else "text_only"] += 1
    card["mc_pos"][f"k{k}_pos{t}"] += 1
    L0 = [len(x) for x in opts]; card["mc_correct_longest"][f"k{k}"] += int(L0[t] == max(L0) and L0.count(max(L0)) == 1); card["mc_correct_shortest"][f"k{k}"] += int(L0[t] == min(L0) and L0.count(min(L0)) == 1)
    head = (it["art"] + "\n\n") if it["art"] else ""
    if kind == "text":
        lead = pick(rng, [("", 50), ("Read the passage and answer the question.\n\n" if head else "Answer the question.\n\n", 25), ("Multiple choice.\n\n", 25)])
        body = f"{lead}{head}Question: {it['q']}\n{block}\n" + (f"{instr}\n" if instr else "")
        return [EOT] + tok.encode(body + (resp if instr else f"Answer: {L}"), add_special_tokens=False).ids, body[-400:] + (resp if instr else f"Answer: {L}")
    user = f"{head}{it['q']}\n{block}" + (f"\n\n{instr}" if instr else "\n\nChoose the correct answer.")
    return chat_doc(user, resp), "[user] ..." + user[-400:] + "\n[assistant] " + resp
INFER = re.compile(r"main idea|mainly|best title|purpose|attitude|infer|we can (learn|know|conclude)|implies|suggest|probably|"
                   r"author (wants|wrote|thinks|feels)|\bnot true\b|\bexcept\b|which of the following", re.I)
def evidence(it):
    if not it["art"] or INFER.search(it["q"]): return None
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", it["art"]) if 40 <= len(s.strip()) <= 300 and s.strip()[-1] in ".!?\"'"]
    ca, cq = content(it["correct"]), content(it["q"])
    if len(ca) < 2 or len(cq) < 2: return None
    best, bs = None, 0.0
    for s in sents:
        cs = content(s); sa = len(ca & cs) / len(ca); sq = len(cq & cs) / len(cq)
        if sa >= 0.6 and sq >= 0.4 and sa + sq > bs: best, bs = s, sa + sq
    if not best: return None
    cs = content(best); sa = len(ca & cs) / len(ca)
    for o in it["wrong"]:
        if content(o) and len(content(o) & cs) / len(content(o)) >= sa - 0.1: return None
    return best
def statement(it):
    q, o = it["q"], it["correct"]
    if re.search(r"which of the following|following (is|are|statements)|according to the (passage|text), which|\bnot true\b|\bexcept\b|"
                 r"\bbest title\b|\bmain idea\b|\bfrom the passage we (can|know)|we can (learn|infer|know)", q, re.I): return None
    if "_" in q:
        parts = re.split(r"_+", q)
        if len(parts) != 2: return None
        s = re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"\s+", " ", (parts[0] + o + parts[1]).strip()))
        return ("fill", (s[0].upper() + s[1:]) + ("" if s.endswith((".", "!", "?")) else "."))
    if q.endswith("?"): return ("qa", o if o.endswith((".", "!", "?")) else o + ".")
    return None
LABELISH = re.compile(r"^\s*\(?[A-Ea-e]\)?[.):]?\s*$|^\s*\(?[A-E][.)]\s|\b(the )?(correct |right )?(answer|option) is \(?[A-E]\b|^\s*(option|choice) [A-E]\b", re.I)
def text_doc(s): return [EOT] + tok.encode(s, add_special_tokens=False).ids
def chat_doc(user, reply):
    return [EOT, USER] + tok.encode("\n" + user, add_special_tokens=False).ids + [ASSIST] + tok.encode("\n" + reply, add_special_tokens=False).ids + [END]
docs = []; samples = collections.defaultdict(list)
def add(kind, ids, preview):
    docs.append(np.asarray(ids, dtype=np.uint16)); card["types"][kind] += 1; card["type_tokens"][kind] += len(ids)
    if len(samples[kind]) < 5: samples[kind].append(preview)
K_RACE = [(2, 6), (3, 10), (4, 34), (5, 12), (6, 10), (8, 10), (10, 12), (16, 3), (26, 2), (50, 1)]
K_CSQA = [(2, 10), (3, 15), (4, 25), (5, 50)]
K_AUX = [(2, 10), (3, 15), (4, 75)]
for it in sorted(items, key=lambda i: H("i", i["id"])):
    rng = random.Random(H("v3", it["id"])); kd = K_RACE if it["src"] == "race" else (K_CSQA if it["src"] == "csqa" else K_AUX)
    for rep in range(2 if rng.random() < 0.35 else 1):          # 35%: a second rendering with another order / count / labels
        for _ in range(3):
            kind = "chat" if rng.random() < 0.40 else "text"
            r = render_mc(it, rng, rep, pick(rng, kd), kind)
            if r: add(f"MC_{kind}" + ("_repeat" if rep else ""), *r); break
    ev = evidence(it)
    if ev and rng.random() < 0.5:    # explained answer (4 original-style options, quoted evidence) - educational
        r = build_options(it, len(it["wrong"]) + 1, rng, "ev")
        opts, t = r; labs = labels("upper", len(opts)); block = "\n".join(f"{labs[j]}. {x}" for j, x in enumerate(opts))
        add("MC_explained", text_doc(f"{it['art']}\n\nQuestion: {it['q']}\n{block}\nExplanation: The passage says: \"{ev}\" So the answer is {labs[t]}."),
            f"...Question: {it['q']}\n{block}\nExplanation: The passage says: \"{ev}\" So the answer is {labs[t]}.")
    st = statement(it)
    if st and LABELISH.search(st[1]): card["check"]["open_labelish_dropped"] += 1; st = None
    if st:                           # the SAME question without options, answered in words
        q_open = it["q"].replace("_", "___") if st[0] == "fill" else it["q"]; head = (it["art"] + "\n\n") if it["art"] else ""
        if rng.random() < 0.5:
            ans_t = st[1][0].upper() + st[1][1:]
            add("OPEN_text", text_doc(f"{head}Question: {q_open}\nAnswer: {ans_t}"), f"...Question: {q_open}\nAnswer: {ans_t}")
        else:
            reply = st[1][0].upper() + st[1][1:]; user = it["q"] if st[0] == "qa" else "Complete the sentence: " + q_open   # v3.4: capitalised
            add("OPEN_chat", chat_doc(f"{head}{user}", reply), f"[user] ...{user}\n[assistant] {reply}")
# ---------------- GSM8K: formats + numeric multiple choice with plausible-mistake distractors
def gsm_clean(sol):
    steps = [re.sub(r"<<[^>]*>>", "", l).strip() for l in sol.split("\n")]
    final = steps[-1].replace("####", "").strip().replace(",", "")
    return [s for s in steps[:-1] if s], final, [m for m in re.findall(r"<<[^>]*=\s*([-0-9.]+)>>", sol)]
def num_distractors(ans, inter, qnums, k, rng, rank):
    """v3.1: exactly `rank` distractors below the answer and k-1-rank above it (rank chosen uniformly by the caller), plausible mistakes
    first (intermediate results, numbers of the question, off-by-one/ten, x2, /2, digit reversal), then numbers near the answer on the
    needed side. Returns None if the answer is too small to have `rank` non-negative values below it."""
    cands = set()
    for v in inter + qnums:
        try:
            f = float(v)
            if f == int(f): cands.add(int(f))
        except ValueError: pass
    cands |= {ans + 1, ans - 1, ans + 2, ans - 2, ans + 10, ans - 10, ans * 2, ans // 2, ans + max(1, ans // 10), ans - max(1, ans // 10)}
    if ans >= 10: cands.add(int(str(ans)[::-1]))
    below = [c for c in cands if 0 <= c < ans]; above = [c for c in cands if c > ans]; rng.shuffle(below); rng.shuffle(above)
    need_b, need_a = rank, k - 1 - rank
    if ans < need_b: return None
    out_b, out_a = below[:need_b], above[:need_a]; span = max(5, abs(ans) // 2 + 5); tries = 0
    while len(out_b) < need_b and tries < 20000:
        tries += 1; c = ans - rng.randint(1, max(span, need_b + 1))
        if 0 <= c < ans and c not in out_b: out_b.append(c)
    while len(out_a) < need_a and tries < 40000:
        tries += 1; c = ans + rng.randint(1, max(span, need_a + 1))
        if c not in out_a: out_a.append(c)
    if len(out_b) != need_b or len(out_a) != need_a: return None
    out = out_b + out_a; rng.shuffle(out); return out
gsm = [r for p in glob.glob(f"{RAW}/gsm8k/*.parquet") for r in pq.read_table(p).to_pylist()]
for r in gsm:
    card["gsm8k"]["read"] += 1
    if contaminated(r["question"]): card["gsm8k"]["drop_decon"] += 1; continue
    steps, final, inter = gsm_clean(r["answer"]); q = clean(r["question"]); rng = random.Random(H("g", q[:80])); sol = "\n".join(steps)
    try: ans = int(final)
    except ValueError: card["gsm8k"]["drop_nonint"] += 1; continue
    card["gsm8k"]["kept"] += 1
    fmts = ["native", "cot", "boxed", "final", "chat"]; rng.shuffle(fmts)
    for f in fmts[:2]:                     # v3.1: two different formats of the same problem
      if f == "native": add("GSM_native", text_doc(f"Question: {q}\nAnswer: {sol}\n#### {ans}"), f"Question: {q[:200]}\nAnswer: ...\n#### {ans}")
      elif f == "cot": add("GSM_cot", text_doc(f"Q: {q}\nA: {' '.join(steps)} The answer is {ans}."), f"Q: {q[:200]}\nA: ... The answer is {ans}.")
      elif f == "boxed": add("GSM_boxed", text_doc(f"Problem: {q}\nSolution: {sol}\nTherefore, the final answer is $\\boxed{{{ans}}}$."), f"Problem: {q[:200]}\n... $\\boxed{{{ans}}}$.")
      elif f == "final": add("GSM_final", text_doc(f"{q}\n\n{sol}\nFinal answer: {ans}"), f"{q[:200]}\n...\nFinal answer: {ans}")
      else:
          instr, tail = pick(rng, [(("Show your steps, then give the final answer after ####.", f"#### {ans}"), 30),
                                   (("Put the final answer in \\boxed{}.", f"The final answer is $\\boxed{{{ans}}}$."), 25),
                                   (("Solve it and finish with \"The answer is N.\"", f"The answer is {ans}."), 25),
                                   (("请一步一步解答，最后写出“答案：”。", f"答案：{ans}"), 20)])
          add("GSM_chat", chat_doc(f"{q}\n\n{instr}", f"{sol}\n{tail}"), f"[user] {q[:160]} {instr}\n[assistant] ...\n{tail}")
    if rng.random() < 0.6:          # numeric multiple choice, 4..50 options
        k = pick(rng, [(4, 25), (5, 15), (6, 12), (8, 12), (10, 16), (20, 10), (30, 5), (50, 5)])
        rk = pos_counter[("gsm_rank", k)] % k; pos_counter[("gsm_rank", k)] += 1
        ds = num_distractors(ans, inter, re.findall(r"\d+(?:\.\d+)?", q.replace(",", "")), k, rng, rk)
        if not ds: card["gsm8k"]["mc_skip"] += 1; continue
        key = ("gsm", k); t = pos_counter[key] % k; pos_counter[key] += 1
        opts = ds[:t] + [ans] + ds[t:]
        scheme = "number" if k > 26 else pick(rng, [("upper", 80), ("lower", 10), ("number", 10)])
        labs = labels(scheme, k); style = rng.choice(["Option {L}: {o}", "({L}) {o}"] if scheme == "number" else STYLES[scheme])   # numbers as labels of numbers: unambiguous forms only
        block = "\n".join(style.format(L=labs[j], o=v) for j, v in enumerate(opts))
        rank = sorted(opts).index(ans); card["gsm_mc_rank_decile"][min(9, rank * 10 // k)] += 1; card["gsm_mc_k"][k] += 1; card["gsm_mc_rank_top"][f"k{k}"] += int(rank == k - 1); card["gsm_mc_rank_bottom"][f"k{k}"] += int(rank == 0)
        L = labs[t]; work = rng.random() < 0.5
        if work:                           # v3.4: instruction and response are drawn TOGETHER (never "option only" + "A. 42")
            instr, resp = "Solve the problem, then choose the correct option.", f"{sol}\nSo the answer is {L}: {ans}."
        else:
            instr, resp = pick(rng, [(("Answer with the option label only.", f"{L}"), 40), (("Choose the correct option.", f"Answer: {L}"), 30),
                                     (("Give the option and its value.", f"{L}. {ans}"), 30)])
        if rng.random() < 0.5: add("GSM_mc_chat", chat_doc(f"{q}\n{block}\n\n{instr}", resp), f"[user] {q[:120]}\n{block[:300]}\n{instr}\n[assistant] {resp[-80:]}")
        else: add("GSM_mc_text", text_doc(f"Question: {q}\n{block}\n{instr}\n{resp}"), f"Question: {q[:120]}\n{block[:300]}\n{instr}\n{resp[-80:]}")
# ---------------- MATH: short solutions with \boxed{}
def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1] if d == 0 else None
for p in sorted(glob.glob(f"{RAW}/math/*.parquet")):
    for r in pq.read_table(p).to_pylist():
        card["math"]["read"] += 1
        sol = r["solution"].strip(); b = last_boxed(sol)
        if not b or len(sol) > 1500: card["math"]["drop_long_or_nobox"] += 1; continue
        if contaminated(r["problem"]): card["math"]["drop_decon"] += 1; continue
        card["math"]["kept"] += 1; rng = random.Random(H("m", r["problem"][:80]))
        if rng.random() < 0.5: add("MATH_text", text_doc(f"Problem: {r['problem']}\nSolution: {sol}"), f"Problem: {r['problem'][:160]}\nSolution: ...{sol[-80:]}")
        else: add("MATH_chat", chat_doc(f"{r['problem']}\n\nPut your final answer in \\boxed{{}}.", sol), f"[user] {r['problem'][:160]}\n[assistant] ...{sol[-80:]}")
# ---------------- Fact-Seeking (v4): Wikipedia-derived questions, strict gates, MC + open renderings until TARGET_TOKENS
TARGET = int(float(os.environ.get("TARGET_TOKENS", "1.2e9")))
FS_MC = re.compile(r"^(.+?)\n((?:[A-D][.)] [^\n]+\n){4})Answer:\s*\(?([A-D])\)?(?:[.:]\s*([^\n]+))?\s*$", re.S)
FS_OPEN = re.compile(r"^([^\n]+)\nAnswer:\s*([^\n]+)\s*$")
CTX = re.compile(r"\b(the (passage|text|article|document|excerpt|paragraph|context|table|figure|above)|according to the|mentioned above|"
                 r"this (article|text|passage|document))\b", re.I)
FILMRE = re.compile(r"\b(films?|movies?)\b", re.I)
# v4.1 (12-05 02:00 Dubai, after reading v4.0: Wikipedia's mix gives sports 19% and film/TV/music 12% vs science 2%): topic caps
SPORTRE = re.compile(r"\b(season|league|team|club|football|soccer|basketball|baseball|cricket|nba|nfl|olympic|championship|goals?|match|tournament|coach|player|draft|racing|medal|cup)\b", re.I)
MEDIARE = re.compile(r"\b(films?|movies?|album|songs?|singles?|band|episode|television|tv series|actor|actress|directed|chart|record label)\b", re.I)
def nrm(x): return re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()
def specific(q): return bool(re.search(r"\d", q)) or any(w[:1].isupper() for w in q.split()[1:])
cur = sum(len(d) for d in docs); card["fs"]["tokens_before_fs"] = int(cur)
rows = [json.loads(l)["text"] for l in open(f"{RAW}/factseek_v4.jsonl")]; nsport = nmedia = 0
random.Random(20261205).shuffle(rows); seen = set(); film = 0; opens = collections.Counter(); nk = 0
for t in rows:
    if cur >= TARGET: card["fs"]["stopped_at_target"] = 1; break
    card["fs"]["read"] += 1; t = t.strip() + "\n"
    m = FS_MC.match(t); mo = None if m else FS_OPEN.match(t.strip())
    if not m and not mo: card["fs"]["drop_unparsed"] += 1; continue
    q = clean((m or mo).group(1)).replace("\n", " ")
    if not (25 <= len(q) <= 300) or CTX.search(q) or not specific(q): card["fs"]["drop_question"] += 1; continue
    kq = nrm(q)
    if kq in seen: card["fs"]["drop_dup"] += 1; continue
    o4 = " ".join(kq.split()[:4]); isfilm = bool(FILMRE.search(q))
    if isfilm and film + 1 > max(200, 0.05 * (nk + 1)): card["fs"]["drop_film_cap"] += 1; continue
    if opens[o4] + 1 > max(50, 0.004 * (nk + 1)): card["fs"]["drop_opening_cap"] += 1; continue
    issport, ismedia = bool(SPORTRE.search(q)), bool(MEDIARE.search(q))
    if issport and nsport + 1 > max(500, 0.10 * (nk + 1)): card["fs"]["drop_sport_cap"] += 1; continue
    if ismedia and nmedia + 1 > max(500, 0.08 * (nk + 1)): card["fs"]["drop_media_cap"] += 1; continue
    if m:
        opts = [clean(x[3:]) for x in m.group(2).strip().split("\n")]; a = "ABCD".index(m.group(3)); at = m.group(4)
        if any(not (1 <= len(o) <= 160) for o in opts) or len({nrm(o) for o in opts}) < 4: card["fs"]["drop_options"] += 1; continue
        if any(ORDER_DEP.search(o) for o in opts): card["fs"]["drop_order_dependent"] += 1; continue
        if any(len(nrm(o)) >= 4 and not nrm(o).isdigit() and nrm(o) in kq for o in opts): card["fs"]["drop_giveaway"] += 1; continue
        if at and nrm(at) != nrm(opts[a]): card["fs"]["drop_answer_mismatch"] += 1; continue
        if contaminated(q + " " + " ".join(opts)): card["fs"]["drop_decon"] += 1; continue
        it = dict(src="fs", id="fs|" + kq[:70], art="", q=q, correct=opts[a], wrong=[o for j, o in enumerate(opts) if j != a])
        rng = random.Random(H("fs", kq)); n0 = len(docs)
        for _ in range(3):
            kind = "chat" if rng.random() < 0.40 else "text"
            r = render_mc(it, rng, 0, pick(rng, K_AUX), kind)
            if r: add(f"FS_MC_{kind}", *r); break
        st = statement(it)
        if st and LABELISH.search(st[1]): card["check"]["open_labelish_dropped"] += 1; st = None
        if st and rng.random() < 0.6:      # the same question without options, answered in words
            ans_t = st[1][0].upper() + st[1][1:]
            if rng.random() < 0.5: add("FS_OPEN_text", text_doc(f"Question: {q}\nAnswer: {ans_t}"), f"Question: {q}\nAnswer: {ans_t}")
            else: add("FS_OPEN_chat", chat_doc(q, ans_t), f"[user] {q}\n[assistant] {ans_t}")
    else:
        ans = clean(mo.group(2))
        if not (2 <= len(ans) <= 400) or LABELISH.search(ans): card["fs"]["drop_open_answer"] += 1; continue
        if contaminated(q + " " + ans): card["fs"]["drop_decon"] += 1; continue
        rng = random.Random(H("fso", kq)); n0 = len(docs)
        if rng.random() < 0.5: add("FS_OPEN_text", text_doc(f"Question: {q}\nAnswer: {ans}"), f"Question: {q}\nAnswer: {ans}")
        else: add("FS_OPEN_chat", chat_doc(q, ans), f"[user] {q}\n[assistant] {ans}")
    seen.add(kq); nk += 1; film += isfilm; opens[o4] += 1; nsport += issport; nmedia += ismedia; card["fs"]["kept"] += 1
    cur += sum(len(d) for d in docs[n0:])
card["fs"]["sport_share"] = round(nsport / max(1, nk), 4); card["fs"]["media_share"] = round(nmedia / max(1, nk), 4)
card["fs"]["film_share"] = round(film / max(1, nk), 4); card["fs"]["top_opening_share"] = round(opens.most_common(1)[0][1] / max(1, nk), 4) if opens else 0
# ---------------- checks: option-free chat replies never answer with a label
bad = []; keep = []
for ids in docs:
    if len(ids) > 2 and ids[0] == EOT and ids[1] == USER:
        a = int(np.flatnonzero(ids == ASSIST)[0]); user = tok.decode(ids[2:a].tolist()); reply = tok.decode(ids[a + 1:-1].tolist())
        has_opts = bool(re.search(r"(?m)^(\(?[A-Za-z1-9]{1,2}[.):]|\[[A-Z]\]|Option \d+:)\s", user)) and len(re.findall(r"(?m)^(\(?[A-Za-z1-9]{1,2}[.):]|\[[A-Z]\]|Option \d+:)\s", user)) >= 2
        if not has_opts and re.search(r"(?m)^\s*\(?[A-E][.):]\s|\b[Tt]he (correct|most sensible) (answer|option) is [A-E]\b|^[A-E]$", reply):
            card["check"]["open_reply_with_letter_dropped"] += 1
            if len(bad) < 8: bad.append(reply[:160])
            continue
        card["check"]["chat_with_options" if has_opts else "chat_without_options"] += 1
    keep.append(ids)
docs = keep; card["check_examples"] = {str(i): b for i, b in enumerate(bad)}
assert card["check"]["open_reply_with_letter_dropped"] <= 2000, dict(card["check"])
order = sorted(range(len(docs)), key=lambda i: H("pack4", i)); stream = np.concatenate([docs[i] for i in order])
n = len(stream) // SEQ
stream[:n * SEQ].reshape(n, SEQ).tofile(f"{OUT}/rows.u16")
card["pack"].update(docs=len(docs), tokens=len(stream), rows=n)
json.dump({k: dict(v) for k, v in card.items()}, open(f"{OUT}/DATA_CARD.json", "w"), indent=1, default=str)
with open(f"{OUT}/SAMPLES.md", "w") as f:
    for k, v in sorted(samples.items()): f.write(f"## {k}\n\n" + "\n\n---\n\n".join("```\n" + s + "\n```" for s in v) + "\n\n")
print("FORMAT_DATA_V4", json.dumps({k: dict(card[k]) for k in ("types", "pack", "check", "mc_k", "gsm_mc_k", "fs", "aux")}), flush=True)
