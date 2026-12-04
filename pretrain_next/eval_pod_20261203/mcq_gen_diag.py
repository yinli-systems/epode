#!/usr/bin/env python3
"""mcq_gen_diag.py CKPT CFG OUT_JSON  (eval pod; 2026-12-04 21:20 Dubai
Looks at what the model actually WRITES on MMLU-style questions and separates the possible causes:
knowledge (does it know the answer?), format (does it emit a letter at all?), binding (does the letter point at the content it means?)
and habits (letter prior, copying the examples' letters).
Eval set: 200 MMLU test questions (index % 70 == 3, all subjects). Few-shot examples come from the probe pool (index % 14 == 7),
same subject first. Every prompt and output is saved.
  std5  lm-eval 5-shot letter prompt: next-token top-10, mass on " A".." D", letter accuracy; greedy 24 tokens (what it writes)
  rot5  same with the options rotated by one -> content consistency (picks the same CONTENT in both orders?)
  null5 the question's option TEXTS blanked ("...") -> letter prior; TV(std5, null5) = how far the option content moves the letter
  allA5 / allD5  examples reordered so their answers are all A / all D -> does it copy the examples' letter?
  txt5  examples answer "Answer: X. <option text>" -> greedy 48 tokens, parsed into letter + text: is the TEXT right, is the LETTER
        right, and does the letter point at the text it wrote (binding)?
  open0 "Question: <q>\\nAnswer:" without options, greedy 40 tokens (free-form knowledge: contains the right option text?)
  chat0 chat format, options + "Answer with the letter (A, B, C or D) of the correct option.", greedy 64 tokens
  point5 trivial pointing, no knowledge needed: "Which of the following is a fruit?" (1 fruit + 3 words of other categories), 160 items,
        position balanced, 5-shot; + rotated; + cloze (score the option words) = does it know which one is the fruit?
  copy5 pure symbol lookup: 'Which option is the word "harp"?', 160 items, 5-shot; + rotated
Prints MCQGEN {...}."""
import collections, difflib, json, random, re, sys, time, torch
sys.path.insert(0, "/opt/flag_eval")
from flag_eval_build import build
import pyarrow.parquet as pq
from tokenizers import Tokenizer
ck, cfgp, out = sys.argv[1:4]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
EOT, USER, ASSIST, END = 0, 4, 5, 9
rows = pq.read_table("/opt/flag_eval/raw_evals/mmlu/main/all/test-00000-of-00001.parquet").to_pylist()
EV = [i for i in range(len(rows)) if i % 70 == 3][:200]
POOL = [i for i in range(len(rows)) if i % 14 == 7]
L = ["A", "B", "C", "D"]
LID = [enc(" " + x) for x in L]; assert all(len(x) == 1 for x in LID), LID; LID = [x[0] for x in LID]
by_subj = collections.defaultdict(list)
for j in POOL: by_subj[rows[j]["subject"]].append(j)
S = lambda x: re.sub(r"\s+", " ", str(x)).strip()
norm = lambda s: re.sub(r"[^0-9a-z]+", " ", str(s).lower()).strip()


def shots(i, k=5):
    r = random.Random(i); same = by_subj[rows[i]["subject"]][:]; r.shuffle(same)
    rest = [j for j in POOL if rows[j]["subject"] != rows[i]["subject"]]; r.shuffle(rest)
    return (same + rest)[:k]


def block(q, ch, ans=None, txt=False):
    s = q.strip() + "\n" + "".join(f"{L[j]}. {S(ch[j])}\n" for j in range(4)) + "Answer:"
    if ans is None: return s
    return s + (f" {L[ans]}. {S(ch[ans])}\n\n" if txt else f" {L[ans]}\n\n")


def move(ch, a, to):
    c = ch[a]; o = [x for j, x in enumerate(ch) if j != a]; o.insert(to, c); return o


def mmlu_prompt(i, mode):
    r = rows[i]; ch = list(r["choices"])
    h = f"The following are multiple choice questions (with answers) about {r['subject'].replace('_', ' ')}.\n\n"
    for j in shots(i):
        q, c, a = rows[j]["question"], list(rows[j]["choices"]), rows[j]["answer"]
        if mode == "allA": h += block(q, move(c, a, 0), 0)
        elif mode == "allD": h += block(q, move(c, a, 3), 3)
        else: h += block(q, c, a, txt=(mode == "txt"))
    if mode == "rot": ch = ch[1:] + ch[:1]
    if mode == "null": ch = ["..."] * 4
    return h + block(r["question"], ch)


m = build(ck, cfgp)
t0 = time.time()


@torch.no_grad()
def nextdist(seqs, budget=12288):
    order = sorted(range(len(seqs)), key=lambda j: -len(seqs[j])); res = [None] * len(seqs); b = 0
    while b < len(order):
        n = max(1, budget // len(seqs[order[b]])); grp = order[b:b + n]; b += n; T = len(seqs[grp[0]])
        x = torch.zeros(len(grp), T, dtype=torch.long)
        for j, s in enumerate(grp): x[j, :len(seqs[s])] = torch.tensor(seqs[s])
        lg = m(x.cuda()).logits
        for j, s in enumerate(grp):
            p = torch.softmax(lg[j, len(seqs[s]) - 1].float(), -1); lp = p[LID]; tv, ti = torch.topk(p, 10)
            res[s] = dict(lp=[round(float(v), 5) for v in (lp / lp.sum())], mass=round(float(lp.sum()), 5),
                          top=[(tok.decode([int(t)]), round(float(v), 4)) for v, t in zip(tv, ti)])
        del lg
    return res


@torch.no_grad()
def seqscore(pairs, budget=12288):
    """(context ids, target ids) -> summed log-prob of the target (right padding, causal: padding never seen)."""
    order = sorted(range(len(pairs)), key=lambda j: -(len(pairs[j][0]) + len(pairs[j][1]))); res = [0.0] * len(pairs); b = 0
    while b < len(order):
        T = len(pairs[order[b]][0]) + len(pairs[order[b]][1]); n = max(1, budget // T); grp = order[b:b + n]; b += n
        x = torch.zeros(len(grp), T, dtype=torch.long)
        for j, s in enumerate(grp): c, t = pairs[s]; x[j, :len(c) + len(t)] = torch.tensor(c + t)
        lg = m(x.cuda()).logits
        for j, s in enumerate(grp):
            c, t = pairs[s]; lp = torch.log_softmax(lg[j, len(c) - 1:len(c) + len(t) - 1].float(), -1)
            res[s] = float(lp.gather(1, torch.tensor(t, device="cuda")[:, None]).sum())
        del lg
    return res


@torch.no_grad()
def gen(prompts, n_new, bs=12):
    outs = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; P = [prompts[i] for i in idx]; Lm = max(len(x) for x in P)
        ids = torch.tensor([[0] * (Lm - len(x)) + x for x in P], device="cuda")
        am = torch.tensor([[0] * (Lm - len(x)) + [1] * len(x) for x in P], device="cuda")
        o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=n_new, do_sample=False, eos_token_id=[EOT, END], pad_token_id=0)
        for j, i in enumerate(idx):
            g = o[j, Lm:].tolist(); g = g[:next((k for k, t in enumerate(g) if t in (EOT, END)), len(g))]; outs[i] = tok.decode(g)
    return outs


def match_opt(text, ch):
    t = norm(text)
    if not t: return -1
    for j, c in enumerate(ch):
        if norm(c) == t: return j
    for j, c in enumerate(ch):
        nc = norm(c)
        if nc and len(nc) >= 3 and (t.startswith(nc) or (len(t) >= 8 and nc.startswith(t))): return j
    r = [difflib.SequenceMatcher(None, t, norm(c)).ratio() for c in ch]; b = max(range(4), key=lambda j: r[j])
    return b if r[b] >= 0.8 else -1


def first_letter(s):
    mm = re.match(r"\s*\(?([A-D])\b", s)
    return L.index(mm.group(1)) if mm else -1


R = dict(ckpt=ck, n=len(EV))
# ---------------- token check: how do the examples' answers tokenize? ----------------
p0 = enc(mmlu_prompt(EV[0], "std")); ans_tok = []
toks = tok.encode(mmlu_prompt(EV[0], "std"), add_special_tokens=False).tokens
for k in range(len(toks) - 2):
    if toks[k].endswith("Answer") and toks[k + 1] == ":": ans_tok.append(toks[k + 2:k + 4])
cnt = collections.Counter()
for i in EV:
    ids = enc(mmlu_prompt(i, "std")); tk = tok.encode(mmlu_prompt(i, "std"), add_special_tokens=False).tokens
    for k in range(len(tk) - 2):
        if tk[k].endswith("Answer") and tk[k + 1] == ":": cnt["letter_is_LID" if ids[k + 2] in LID else "other:" + tk[k + 2]] += 1
R["tokcheck"] = dict(example_answer_tokens=ans_tok, after_answer_colon=dict(cnt.most_common(8)), prompt_end=toks[-4:])
print("TOKCHECK", json.dumps(R["tokcheck"], ensure_ascii=False), flush=True)

# ---------------- MMLU letter conditions ----------------
gold = [rows[i]["answer"] for i in EV]
D = {}
for mode in ("std", "rot", "null", "allA", "allD"):
    D[mode] = nextdist([[EOT] + enc(mmlu_prompt(i, mode)) for i in EV])
pick = {k: [max(range(4), key=lambda j: d["lp"][j]) for d in v] for k, v in D.items()}
acc = lambda p, g: round(100 * sum(a == b for a, b in zip(p, g)) / len(g), 1)
dist = lambda p: {L[j]: round(100 * p.count(j) / len(p), 1) for j in range(4)}
cons = [pick["std"][n] == (pick["rot"][n] + 1) % 4 for n in range(len(EV))]
tvd = [0.5 * sum(abs(a - b) for a, b in zip(D["std"][n]["lp"], D["null"][n]["lp"])) for n in range(len(EV))]
p_gold = [D["std"][n]["lp"][gold[n]] for n in range(len(EV))]
top1 = collections.Counter(D["std"][n]["top"][0][0] for n in range(len(EV)))
R["letter"] = dict(acc_std=acc(pick["std"], gold), acc_rot=acc(pick["rot"], [(g - 1) % 4 for g in gold]), dist_std=dist(pick["std"]),
                   dist_null=dist(pick["null"]), dist_allA=dist(pick["allA"]), dist_allD=dist(pick["allD"]),
                   acc_allA=acc(pick["allA"], gold), acc_allD=acc(pick["allD"], gold),
                   content_consistency=round(100 * sum(cons) / len(cons), 1), tv_std_vs_null=round(sum(tvd) / len(tvd), 4),
                   mean_p_gold=round(sum(p_gold) / len(p_gold), 4), mean_letter_mass=round(sum(d["mass"] for d in D["std"]) / len(EV), 4),
                   top1_token=dict(top1.most_common(6)),
                   mean_lp_std=[round(sum(d["lp"][j] for d in D["std"]) / len(EV), 4) for j in range(4)],
                   mean_lp_null=[round(sum(d["lp"][j] for d in D["null"]) / len(EV), 4) for j in range(4)])
print("LETTER", json.dumps(R["letter"], ensure_ascii=False), flush=True)

# ---------------- generations ----------------
G = {}
G["std"] = gen([[EOT] + enc(mmlu_prompt(i, "std")) for i in EV], 24)
G["txt"] = gen([[EOT] + enc(mmlu_prompt(i, "txt")) for i in EV], 48)
G["open"] = gen([[EOT] + enc(f"Question: {rows[i]['question'].strip()}\nAnswer:") for i in EV], 40)
chat = lambda u: [EOT, USER] + enc("\n" + u) + [ASSIST] + enc("\n")
G["chat"] = gen([chat(rows[i]["question"].strip() + "\n" + "".join(f"{L[j]}. {S(rows[i]['choices'][j])}\n" for j in range(4)) +
                      "Answer with the letter (A, B, C or D) of the correct option.") for i in EV], 64)
fl = lambda s: s.split("\n\n")[0].strip()
std_first = [first_letter(g) for g in G["std"]]
tx = []
for n, i in enumerate(EV):
    ch = [S(c) for c in rows[i]["choices"]]; line = G["txt"][n].strip().split("\n")[0]
    mm = re.match(r"\(?([A-D])\b\)?[.):]?\s*(.*)$", line)
    let, text = (L.index(mm.group(1)), mm.group(2)) if mm else (-1, line)
    mo = match_opt(text, ch); tx.append(dict(letter=let, text=text, text_opt=mo))
g_ = lambda n: gold[n]
both = [t for t in tx if t["letter"] >= 0 and t["text_opt"] >= 0]
R["gen_std"] = dict(starts_with_letter=round(100 * sum(x >= 0 for x in std_first) / len(EV), 1), acc=acc(std_first, gold),
                    dist=dist([x for x in std_first if x >= 0]) if any(x >= 0 for x in std_first) else {})
R["gen_txt"] = dict(has_letter=round(100 * sum(t["letter"] >= 0 for t in tx) / len(EV), 1),
                    text_is_option=round(100 * sum(t["text_opt"] >= 0 for t in tx) / len(EV), 1),
                    letter_acc=acc([t["letter"] for t in tx], gold), text_acc=acc([t["text_opt"] for t in tx], gold),
                    bound=round(100 * sum(t["letter"] == t["text_opt"] for t in both) / max(1, len(both)), 1), n_both=len(both),
                    text_right_letter_wrong=sum(t["text_opt"] == gold[n] and t["letter"] != gold[n] for n, t in enumerate(tx)),
                    letter_right_text_wrong=sum(t["letter"] == gold[n] and t["text_opt"] != gold[n] for n, t in enumerate(tx)),
                    letter_dist=dist([t["letter"] for t in tx if t["letter"] >= 0]) if any(t["letter"] >= 0 for t in tx) else {},
                    text_pos_dist=dist([t["text_opt"] for t in tx if t["text_opt"] >= 0]) if any(t["text_opt"] >= 0 for t in tx) else {})
BAD = {"true", "false", "yes", "no", "all of the above", "none of the above", "both", "neither"}
elig = []
for n, i in enumerate(EV):
    c = norm(rows[i]["choices"][gold[n]])
    if len(c) >= 3 and c not in BAD and c not in norm(rows[i]["question"]): elig.append(n)
R["gen_open"] = dict(n_eligible=len(elig),
                     contains_gold=round(100 * sum(norm(rows[EV[n]]["choices"][gold[n]]) in norm(G["open"][n]) for n in elig) / max(1, len(elig)), 1),
                     contains_wrong=round(100 * sum(any(norm(c) in norm(G["open"][n]) for j, c in enumerate(rows[EV[n]]["choices"])
                                                       if j != gold[n] and len(norm(c)) >= 3) for n in elig) / max(1, len(elig)), 1))
CL = re.compile(r"^\s*\(?([A-D])[).:\s]|^\s*\(?([A-D])\)?$|answer is:? \(?([A-D])\b|[Oo]ption \(?([A-D])\b|^\s*\*\*([A-D])")
cl = []
for g in G["chat"]:
    mm = CL.search(g.strip()); cl.append(L.index(next(x for x in mm.groups() if x)) if mm else -1)
R["gen_chat"] = dict(parsed_letter=round(100 * sum(x >= 0 for x in cl) / len(EV), 1), acc=acc(cl, gold),
                     dist=dist([x for x in cl if x >= 0]) if any(x >= 0 for x in cl) else {},
                     reply_has_gold_text=round(100 * sum(len(norm(rows[i]["choices"][gold[n]])) >= 3 and norm(rows[i]["choices"][gold[n]]) in norm(G["chat"][n])
                                                         for n, i in enumerate(EV)) / len(EV), 1))
print("GEN", json.dumps({k: R[k] for k in ("gen_std", "gen_txt", "gen_open", "gen_chat")}, ensure_ascii=False), flush=True)

# ---------------- trivial pointing / copy ----------------
CATS = [("a color", "color", "red blue green yellow purple orange brown pink"), ("an animal", "animal", "dog cat horse rabbit elephant tiger sheep monkey"),
        ("a fruit", "fruit", "apple banana grape cherry mango peach lemon pear"), ("a country", "country", "France Japan Brazil Canada Egypt India Mexico Italy"),
        ("a number", "number", "seven twelve three forty nine eighty two fifteen"), ("a vehicle", "vehicle", "car bus bicycle train truck airplane boat motorcycle"),
        ("a part of the body", "body", "hand knee elbow ear nose finger shoulder ankle"), ("a musical instrument", "instrument", "piano guitar violin drum flute trumpet cello harp")]
CATS = [(a, b, c.split()) for a, b, c in CATS]; WORDS = [w for _, _, ws in CATS for w in ws]


def point_item(seed, t, kind):
    r = random.Random(seed); ci = seed % 8
    if kind == "point":
        others = [c for c in range(8) if c != ci]; r.shuffle(others)
        right = r.choice(CATS[ci][2]); wrong = [r.choice(CATS[c][2]) for c in others[:3]]; q = f"Which of the following is {CATS[ci][0]}?"
    else:
        right = r.choice(WORDS); wrong = r.sample([w for w in WORDS if w != right], 3); q = f'Which option is the word "{right}"?'
    return q, wrong[:t] + [right] + wrong[t:], t


def point_prompt(n, kind, rot=False):
    h = "The following are multiple choice questions (with answers).\n\n"
    for e in range(5):
        q, ch, a = point_item(100000 + 7 * n + e, [0, 1, 2, 3, n % 4][e], kind); h += block(q, ch, a)
    q, ch, a = point_item(n, (n // 8) % 4, kind)
    if rot: ch = ch[1:] + ch[:1]
    return h + block(q, ch), (q, ch, a)


NP = 160
for kind in ("point", "copy"):
    base = [point_prompt(n, kind) for n in range(NP)]; rot = [point_prompt(n, kind, True) for n in range(NP)]
    ds = nextdist([[EOT] + enc(p) for p, _ in base]); dr = nextdist([[EOT] + enc(p) for p, _ in rot])
    ps = [max(range(4), key=lambda j: d["lp"][j]) for d in ds]; pr = [max(range(4), key=lambda j: d["lp"][j]) for d in dr]
    gp = [a for _, (_, _, a) in base]
    res = dict(acc=acc(ps, gp), acc_rot=acc(pr, [(g - 1) % 4 for g in gp]), dist=dist(ps),
               content_consistency=round(100 * sum(ps[n] == (pr[n] + 1) % 4 for n in range(NP)) / NP, 1),
               mean_p_gold=round(sum(ds[n]["lp"][gp[n]] for n in range(NP)) / NP, 4))
    if kind == "point":
        pairs = []
        for _, (q, ch, a) in base:
            c = [EOT] + enc(f"Question: {q}\nAnswer:"); pairs += [(c, enc(" " + w)) for w in ch]
        sc = seqscore(pairs); cz = [max(range(4), key=lambda j: sc[4 * n + j]) for n in range(NP)]
        res["cloze_acc"] = acc(cz, gp)
    pg = gen([[EOT] + enc(p) for p, _ in base[:40]], 12)
    res["gen_examples"] = [dict(tail=p[-160:], gold=L[a], out=pg[n]) for n, (p, (_, _, a)) in enumerate(base[:40])]
    R[kind] = res
    print(kind.upper(), json.dumps({k: v for k, v in res.items() if k != "gen_examples"}, ensure_ascii=False), flush=True)

# ---------------- save every record ----------------
R["records"] = [dict(i=i, subject=rows[i]["subject"], q=S(rows[i]["question"])[:400], choices=[S(c)[:200] for c in rows[i]["choices"]],
                     gold=L[gold[n]], std_lp=D["std"][n]["lp"], std_top=D["std"][n]["top"], null_lp=D["null"][n]["lp"],
                     rot_pick=L[pick["rot"][n]], allA_pick=L[pick["allA"][n]], allD_pick=L[pick["allD"][n]],
                     gen_std=fl(G["std"][n]), gen_txt=G["txt"][n].strip().split("\n")[0], txt_parse=tx[n],
                     gen_open=fl(G["open"][n]), gen_chat=G["chat"][n].strip()) for n, i in enumerate(EV)]
R["seconds"] = round(time.time() - t0)
json.dump(R, open(out, "w"), indent=1, ensure_ascii=False)
print("MCQGEN", json.dumps({k: v for k, v in R.items() if k not in ("records", "point", "copy")} |
                           {k: {a: b for a, b in R[k].items() if a != "gen_examples"} for k in ("point", "copy")}, ensure_ascii=False), flush=True)
