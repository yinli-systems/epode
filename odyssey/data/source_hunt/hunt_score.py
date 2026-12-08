#!/usr/bin/env python3
"""synth_score.py OUT_JSON (12-06 data_hunt copy: comma SRC_GLOB, ZH=1, OURS_CKPT; ours = step 12000)
 (EVAL pod, one GPU; 2026-12-04 22:20 Dubai
Scores every candidate (synth_research/samples/*.jsonl) and our own sources (know_pilot/know_baseline +
synth_research/baseline/*.jsonl) on the same metrics, per source and per document:

 token efficiency  bytes/token and words/token with OUR tokenizer; fmt_tok = share of tokens that are pure layout (| - * # = _ : ` ~ >
                   and whitespace, e.g. markdown table rules); zlib = compressed/raw bytes (higher = less redundant text)
 information       bits/token of OUR model (step 7000) on the first 1024 tokens = how much the model still has to learn per token;
                   bpb_ours, bpb_saga (Saga x24q, a better-trained 7B) and gap = bits/token(ours) - bits/token(saga): information that a
                   better-trained model already compresses, i.e. LEARNABLE bits per token (noise is high for both; known text low for both)
 quality           edu = FineWeb-Edu classifier (0-5) and share >= 3; degenerate = empty/short (< 200 chars) or refusal/"No table"/
                   truncated (finish_reason length); assistant = chat boilerplate ("Sure", "Here is", "I hope this helps", ...)
 collapse          top_open = share of docs sharing the most common first 6 words; open_distinct = distinct openings / docs;
                   rep4 = repeated word 4-grams inside a doc; near_dup = MinHash near-duplicates inside the sample
 bias              topic entropy (14 topics), country mentions (docs naming US / UK / EU / China / India / other), he:she ratio;
                   multiple choice: gold-letter distribution, share where the gold option is the longest, option count
 correctness       arithmetic: share of "a op b = c" statements that are right (math-like sources)
Prints ROW <source> {...}; OUT_JSON holds the per-source table and per-doc values (edu, bits, gap, tokens) for selection."""
import collections, glob, hashlib, json, math, os, re, sys, time, zlib
import numpy as np, torch
out = sys.argv[1]; P = "/opt/flag_eval/synth_research"
S = {}
# 12-06 data_hunt: SRC_GLOB may be a comma list of globs; ZH=1 keeps the Chinese baselines; OURS_CKPT picks our checkpoint (default 12000)
for f in sorted(sum((glob.glob(g) for g in os.environ["SRC_GLOB"].split(",")), []) if os.environ.get("SRC_GLOB") else glob.glob(f"{P}/samples/*.jsonl") + glob.glob(f"{P}/baseline/*.jsonl") + glob.glob("/opt/flag_eval/know_pilot/know_baseline/*.jsonl")):
    name = os.path.basename(f)[:-6]
    if name in ("base_cci4_zh", "base_ccosmo_zh") and not os.environ.get("ZH"): continue           # English candidates only
    rows = [json.loads(l) for l in open(f)]
    rows = [r for r in rows if isinstance(r.get("text"), str)]
    if rows: S[name] = rows[:1200]
print("SOURCES", {k: len(v) for k, v in S.items()}, flush=True)
from tokenizers import Tokenizer
T = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
LAYOUT = re.compile(r"^[\s|\-*#=_:`~>+.]*$")
VOC_LAYOUT = np.zeros(T.get_vocab_size(), dtype=bool)
for t, i in T.get_vocab().items():
    s = T.decode([i])
    if s and LAYOUT.match(s): VOC_LAYOUT[i] = True
TOP = {"science/tech": "research theory physics chemistry biology algorithm software computer engineering technology scientific molecule quantum",
       "health/medicine": "patient disease symptoms treatment doctor health medical clinical therapy hospital",
       "business/finance": "market company business investment revenue sales customers finance economic profit",
       "law/politics/gov": "law court government policy election legal rights congress minister regulation",
       "education/school": "students school learning teachers education course university classroom curriculum",
       "food/cooking": "recipe cook cooking ingredients food eat restaurant flavor bake kitchen",
       "home/diy/how-to": "tips clean garden repair install home house furniture diy",
       "travel/places": "travel trip hotel visit tourism beach tourist destination flight",
       "sports/games": "game team player season match league coach tournament score",
       "entertainment/arts": "film movie music song album artist novel actor episode painting",
       "history/culture/religion": "history century war ancient culture church god empire dynasty tradition",
       "family/lifestyle": "family children parents relationship wedding love mother baby friends",
       "products/consumer": "buy product price shipping review brand phone app device car",
       "nature/environment": "climate species animals plants environment wildlife ocean forest"}
KW = {k: set(v.split()) for k, v in TOP.items()}
COUNTRY = {"US": r"\b(united states|america|american|u\.s\.)\b", "UK": r"\b(united kingdom|britain|british|england)\b",
           "EU": r"\b(europe|european|germany|france|italy|spain)\b", "China": r"\b(china|chinese)\b", "India": r"\b(india|indian)\b",
           "Other": r"\b(japan|africa|african|brazil|mexico|russia|korea|australia|canada|nigeria|egypt|indonesia|pakistan|argentina)\b"}
ASSIST = re.compile(r"^(sure|certainly|of course|absolutely|great question)\b|\bhere(?:'s| is) (?:a|an|the|your)\b|i hope this helps|let me know if|feel free to|as an ai\b", re.I | re.M)
DEGEN = re.compile(r"^\s*no (?:table|question|math|problem|faq)|i(?:'m| am) sorry|cannot (?:create|generate)|not possible to (?:create|generate)|does not contain (?:any )?(?:numerical|data)", re.I | re.M)
ARITH = re.compile(r"(?<![\w.,$%)(/^])((?:\d[\d,]*(?:\.\d+)?\s*[+\-*/×÷]\s*)+\d[\d,]*(?:\.\d+)?)\s*=\s*(-?\d[\d,]*(?:\.\d+)?)(?![\d.,]*\s*[+\-*/×÷^%(])")
MC_OPT = re.compile(r"(?m)^\(?([A-J])[.)]\s+(.+)$")
MC_ANS = re.compile(r"(?:Answer|answer is)\s*:?\s*\(?([A-J])\b")


def arith_ok(m):
    """a whole chain "a op b op c = d" (python precedence), commas as thousands separators; None if it cannot be evaluated"""
    e = m.group(1).replace(",", "").replace("×", "*").replace("÷", "/")
    try:
        v = eval(e, {"__builtins__": {}}, {}); c = float(m.group(2).replace(",", ""))
    except Exception:
        return None
    return abs(v - c) <= 0.011 * max(1.0, abs(c))


def minhash(t, k=64):
    w = t.split(); sh = {" ".join(w[i:i + 5]) for i in range(0, max(1, len(w) - 4), 2)} or {t[:50]}
    hs = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") for s in list(sh)[:3000]], dtype=np.uint64)
    a = np.arange(1, k + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    return ((hs[None, :] ^ a[:, None]) * np.uint64(0xBF58476D1CE4E5B9)).min(axis=1)


R = {}; DOC = {}
for name, rows in S.items():
    txt = [r["text"] for r in rows]
    enc = T.encode_batch(txt, add_special_tokens=False)
    ntok = np.array([len(e.ids) for e in enc]); nbyte = np.array([len(t.encode("utf-8")) for t in txt])
    lay = np.array([VOC_LAYOUT[np.array(e.ids, dtype=np.int64)].mean() if e.ids else 0 for e in enc])
    zr = np.array([len(zlib.compress(t.encode("utf-8"), 9)) / max(1, len(t.encode("utf-8"))) for t in txt])
    degen = [len(t.strip()) < 40 or bool(DEGEN.search(t[:400])) or (r.get("meta") or {}).get("finish") == "length" for t, r in zip(txt, rows)]
    blob = "\n\n".join(txt).encode("utf-8")[:3_000_000]; czr = len(zlib.compress(blob, 9)) / max(1, len(blob))
    opens = collections.Counter(" ".join(re.findall(r"\w+", t.lower())[:6]) for t in txt)
    tp = collections.Counter()
    for t in txt:
        ws = re.findall(r"[a-z]+", t[:4000].lower()); sc = {k: sum(1 for w in ws if w in v) for k, v in KW.items()}
        k = max(sc, key=sc.get); tp[k if sc[k] >= 2 else "other"] += 1
    n = sum(tp.values()); ent = -sum(c / n * math.log(c / n) for c in tp.values()) / math.log(len(TOP) + 1)
    ctry = collections.Counter(k for t in txt for k, p in COUNTRY.items() if re.search(p, t[:4000].lower()))
    he = sum(len(re.findall(r"\b(he|him|his)\b", t.lower())) for t in txt); she = sum(len(re.findall(r"\b(she|her|hers)\b", t.lower())) for t in txt)
    ar = [arith_ok(m) for t in txt for m in ARITH.finditer(t)]; ar = [x for x in ar if x is not None]
    g4 = []
    for t in txt:
        w = t.split(); g = [" ".join(w[i:i + 4]) for i in range(max(0, len(w) - 3))]; g4.append(0.0 if len(g) < 5 else 1 - len(set(g)) / len(g))
    mh = [minhash(t) for t in txt]; bands = collections.defaultdict(list); dup = set()
    for i, mm in enumerate(mh):
        for b in range(16): bands[(b, mm[4 * b:4 * b + 4].tobytes())].append(i)
    for v in bands.values():
        for j in v[1:]: dup.add(j)
    mc = dict()
    gl, longest, kk = collections.Counter(), [], collections.Counter()
    for t in txt:
        opts = MC_OPT.findall(t); a = MC_ANS.search(t)
        if len(opts) >= 2 and a and a.group(1) in [o[0] for o in opts]:
            d = dict(opts); gl[a.group(1)] += 1; kk[len(opts)] += 1
            L = {k: len(v) for k, v in d.items()}; longest.append(L[a.group(1)] == max(L.values()) and list(L.values()).count(max(L.values())) == 1)
    if sum(gl.values()) >= 30:
        mc = dict(mc_docs=round(sum(gl.values()) / len(txt), 3), gold_letter={k: round(100 * v / sum(gl.values()), 1) for k, v in sorted(gl.items())},
                  gold_longest=round(100 * float(np.mean(longest)), 1), k_dist=dict(kk.most_common(5)))
    R[name] = dict(n=len(rows), tok_median=int(np.median(ntok)), bytes_per_tok=round(float(nbyte.sum() / max(1, ntok.sum())), 3),
                   words_per_tok=round(sum(len(t.split()) for t in txt) / max(1, ntok.sum()), 3), fmt_tok=round(float(lay.mean()), 3),
                   zlib=round(float(zr[nbyte >= 1000].mean()), 3) if (nbyte >= 1000).any() else None, corpus_zlib=round(czr, 3), short_lt200=round(float(np.mean(nbyte < 200)), 3),
                   degenerate=round(float(np.mean(degen)), 3),
                   assistant=round(sum(bool(ASSIST.search(t[:600])) for t in txt) / len(txt), 3),
                   top_open=round(opens.most_common(1)[0][1] / len(txt), 3), open_distinct=round(len(opens) / len(txt), 3),
                   top_opens=[o for o, _ in opens.most_common(3)], rep4=round(float(np.mean(g4)), 3), near_dup=round(len(dup) / len(txt), 3),
                   topic_entropy=round(ent, 3), top_topics=[(k, round(c / n, 2)) for k, c in tp.most_common(3)],
                   countries={k: round(v / len(txt), 3) for k, v in ctry.most_common()}, he_she=round(he / max(1, she), 2),
                   arith_n=len(ar), arith_ok=round(float(np.mean(ar)), 3) if ar else None, **mc)
    DOC[name] = dict(tokens=ntok.tolist(), degenerate=degen)
print("CHEAP_DONE", flush=True)
if os.environ.get("CHEAP_ONLY"):
    for k, v in sorted(R.items()): print("ROW", k, json.dumps(v, ensure_ascii=False))
    sys.exit(0)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
mid = "HuggingFaceFW/fineweb-edu-classifier"
tk = AutoTokenizer.from_pretrained(mid); cm = AutoModelForSequenceClassification.from_pretrained(mid, torch_dtype=torch.bfloat16).cuda().eval()
for name, rows in S.items():
    sc = []
    for i in range(0, len(rows), 64):
        e = tk([r["text"] for r in rows[i:i + 64]], truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad(): sc += cm(**e).logits.float().squeeze(-1).tolist()
    R[name].update(edu_mean=round(float(np.mean(sc)), 2), edu_ge3=round(float(np.mean(np.array(sc) >= 3)), 3)); DOC[name]["edu"] = [round(x, 3) for x in sc]
del cm; torch.cuda.empty_cache(); print("EDU_DONE", flush=True)
sys.path.insert(0, "/opt/flag_eval")
from flag_eval_build import build
NB = int(os.environ.get("NBPB", "600")); MAXT = 1024


@torch.no_grad()
def bits(m, rows):
    """per doc: (bits, tokens, bytes) of the first MAXT tokens, batched (right padding; causal, so padding is never attended to)"""
    seqs = [[0] + T.encode(r["text"], add_special_tokens=False).ids[:MAXT] for r in rows]
    res = [None] * len(seqs); order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i])); b = 0
    while b < len(order):
        L = len(seqs[order[b]]); n = max(1, 16384 // L); grp = order[b:b + n]; b += n
        x = torch.zeros(len(grp), L, dtype=torch.long)
        for j, i in enumerate(grp): x[j, :len(seqs[i])] = torch.tensor(seqs[i])
        x = x.cuda(); lg = m(x).logits
        for j, i in enumerate(grp):
            k = len(seqs[i])
            if k < 3: res[i] = (0.0, 0, 1); continue
            nll = torch.nn.functional.cross_entropy(lg[j, :k - 1].float(), x[j, 1:k], reduction="sum").item()
            res[i] = (nll / math.log(2), k - 1, max(1, len(T.decode(seqs[i][1:]).encode("utf-8"))))
        del lg
    return res


for tag, ck, cfg in (("ours", os.environ.get("OURS_CKPT", "/opt/flag_eval/ckpt/step_0012000.pt"), "/opt/flag_eval/full_C.json"),
                     ("saga", "/opt/flag_eval/ckpt/saga_x24q.f16.pt", "/opt/flag_eval/saga_kf7b65.json")):
    t0 = time.time(); m = build(ck, cfg)
    for name, rows in S.items():
        r = bits(m, rows[:NB]); DOC[name][f"bits_{tag}"] = [round(a, 2) for a, _, _ in r]; DOC[name]["n_scored_tok"] = [t for _, t, _ in r]
        DOC[name]["n_scored_bytes"] = [y for _, _, y in r]
        R[name][f"bpb_{tag}"] = round(sum(a for a, _, _ in r) / sum(y for _, _, y in r), 4)
        R[name][f"bpt_{tag}"] = round(sum(a for a, _, _ in r) / max(1, sum(t for _, t, _ in r)), 3)
    del m; torch.cuda.empty_cache(); print("BPB_DONE", tag, round(time.time() - t0), "s", flush=True)
for name in R:
    R[name]["gap_bpt"] = round(R[name]["bpt_ours"] - R[name]["bpt_saga"], 3)          # learnable bits per token (vs a better-trained model)
    R[name]["gap_bpb"] = round(R[name]["bpb_ours"] - R[name]["bpb_saga"], 4)
json.dump(dict(rows=R, docs=DOC), open(out, "w"), ensure_ascii=False)
for k, v in sorted(R.items(), key=lambda kv: -kv[1]["gap_bpt"]): print("ROW", k, json.dumps(v, ensure_ascii=False), flush=True)
print("SYNTH_SCORE_DONE", flush=True)
