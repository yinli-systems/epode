"""zh_ft_train.py (flagship 2026-12-06): distil the Qwen3-8B judge (zh_judge.py) into a fastText classifier that can score
all ~100M+ zh docs on CPU. Labels from the 40k judged docs: hi (score >= HI), lo (score <= LO), mid otherwise; text = repaired (zh_clean_v3),
char-bigram-ish tokens via jieba-free splitting (CJK chars + latin words), first 2000 chars.
Validation: (1) Spearman vs Qwen score on the disjoint holdout4k; (2) ordering accuracy / AUC on the 140 hand-graded gold docs.
Usage: zh_ft_train.py SCORED_DIR GOLD140.json OUT_DIR"""
import os, sys, re, json, glob, random, collections
import fasttext, numpy as np
sys.path.insert(0, "/opt/tmp"); from zh_clean_v3 import repair
SD, GOLD, O = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(O, exist_ok=True)
HI, LO = float(os.environ.get("HI", "4.4")), float(os.environ.get("LO", "3.4"))
TOK = re.compile(r"[一-鿿]|[A-Za-z]+|\d+|[^\s\w]")
def feat(t):
    t = repair(t)[:2000]; ch = TOK.findall(t)
    return " ".join(ch + [a + b for a, b in zip(ch, ch[1:]) if len(a) == 1 and len(b) == 1])   # unigrams + CJK bigrams
def lab(s): return "hi" if s >= HI else ("lo" if s <= LO else "mid")
texts = {}
for f in [f"{SD}/train40k.jsonl", f"{SD}/holdout4k.jsonl"]:
    for l in open(f): j = json.loads(l); texts[j["id"]] = j["text"]
tr = [json.loads(l) for f in sorted(glob.glob(f"{SD}/tr_0*_scored.jsonl")) for l in open(f)]
ho = [json.loads(l) for l in open(f"{SD}/holdout4k_scored.jsonl")]
print("train", len(tr), "holdout", len(ho), "label dist", collections.Counter(lab(r["score"]) for r in tr), flush=True)
random.Random(1).shuffle(tr)
with open(f"{O}/train.txt", "w") as f:
    for r in tr: f.write(f"__label__{lab(r['score'])} {feat(texts[r['id']])}\n")
m = fasttext.train_supervised(f"{O}/train.txt", epoch=8, lr=0.3, wordNgrams=1, dim=64, minCount=3, loss="softmax", thread=16, bucket=2_000_000)
m.save_model(f"{O}/zh_quality_ft.bin")
def score(t):
    d = {l.replace("__label__", ""): p for p, l in m.f.predict(feat(t).replace("\n", " ") + "\n", 3, 0.0, "strict")}   # numpy-2-safe low-level call
    return d.get("hi", 0) - d.get("lo", 0)                                     # in [-1, 1]
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
hs = [score(texts[r["id"]]) for r in ho]; qs = [r["score"] for r in ho]
print("holdout spearman(fastText, Qwen) =", round(spearman(hs, qs), 3), flush=True)
gold = json.load(open(GOLD)); G = {"A": 3, "B": 2, "C": 1, "D": 0}; gs = [(score(g["text"]), G[g["grade"]]) for g in gold]
conc = sum(1 for x in gs for y in gs if x[1] > y[1] and x[0] > y[0]); disc = sum(1 for x in gs for y in gs if x[1] > y[1] and x[0] < y[0])
d = [s for s, g in gs if g == 0]; ok = [s for s, g in gs if g >= 2]
print("gold ordering accuracy =", round(conc / max(1, conc + disc), 3), " AUC D vs A+B =", round(sum((x < y) + 0.5 * (x == y) for x in d for y in ok) / max(1, len(d) * len(ok)), 3))
for q in [10, 20, 30]:
    thr = np.percentile(hs, q); keep = [qs[i] for i in range(len(hs)) if hs[i] >= thr]; drop = [qs[i] for i in range(len(hs)) if hs[i] < thr]
    print(f"cut bottom {q}%: thr {thr:.3f}  Qwen mean kept {np.mean(keep):.2f} dropped {np.mean(drop):.2f}  share of Qwen<=2.5 removed {sum(1 for i in range(len(hs)) if hs[i] < thr and qs[i] <= 2.5) / max(1, sum(1 for x in qs if x <= 2.5)):.2f}")
json.dump(dict(HI=HI, LO=LO), open(f"{O}/CONFIG.json", "w")); print("ZH_FT_DONE", flush=True)
