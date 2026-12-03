#!/usr/bin/env python3
"""audit4_20261202.py.
One sample of ~4000 docs from the frozen launch mix (in proportion to the MIX weights) feeds four measurements:
 1 cross-group duplication: share of a doc's paragraphs (same key rule as text_clean.para_dedup: ws-collapsed, lowercased, >= 60 chars) that
   are already in the OTHER group's paragraph Bloom (en_ref/math docs vs en_web.bloom, en_web docs vs en_ref.bloom); read-only, never adds
 2 knowledge coverage: per MMLU subject (57) / CMMLU subject (67), distinctive terms from its dev questions; share of sampled EN/ZH prose docs
   that contain >= 3 of them -> thinnest subjects
 3 semantic diversity: multilingual-e5-base embeddings (first 512 tokens, GPU1): semantic near-duplicate share (cos >= 0.95), mean pairwise
   cosine, 64-means cluster-size entropy (normalised), per domain
 4 factual density per 1000 chars: EN proper-noun phrases, numbers, years; ZH numbers, years; reported per domain relative to wiki/zh_ref
Output /opt/pretrain_next/checks/audit4_20261202.json"""
import glob, json, os, re, random, collections, hashlib, sys, numpy as np
sys.path.insert(0, "/opt/fd1t/code")
from tokenizers import Tokenizer
R = "/opt/fd1t/reels_s1"; T = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); rnd = random.Random(11)
mix = {c: float(w) for c, w in (kv.split("=") for kv in open("/opt/pretrain_next/checks/MIX_LAUNCH.txt").read().strip().split(","))}
tot = sum(mix.values()); dom = lambda c: re.sub(r"_c\d+$", "", c)
DOMG = {"nemohq": "en_web", "dclm": "en_web", "fwedu4": "en_web", "web_misc": "en_web", "wiki": "en_ref", "sci": "en_ref", "se": "en_ref", "ref_long": "en_ref",
        "fwedu5": "en_ref", "bench_train": "en_ref", "math_web": "math", "math_syn": "math", "zh": "zh", "zh_ref": "zh"}
def sample(c, n):
    parts = sorted(glob.glob(f"{R}/{c}/part-*.u16")); out = []
    for _ in range(n * 4):
        if len(out) >= n or not parts: break
        a = np.memmap(rnd.choice(parts), dtype=np.uint16, mode="r")
        if len(a) < 100000: continue
        s = rnd.randrange(0, len(a) - 80000); w = np.asarray(a[s:s + 80000]); z = np.flatnonzero(w == 0)
        if len(z) >= 2: out.append(T.decode(w[z[0] + 1:z[1]].tolist())[:8000])
    return out
docs = []
for c, w in mix.items():
    d = dom(c)
    if d not in DOMG: continue
    k = max(1, round(5000 * w / tot)) if w / tot > 0.002 else 0
    docs += [(d, t) for t in sample(c, k)]
print("sampled", len(docs), collections.Counter(d for d, _ in docs).most_common(), flush=True)
res = {}
# 1 cross-group paragraph duplication (read-only Bloom lookups, same key + hash as text_clean.ParaDedup)
import text_clean
WS = re.compile(r"\s+")
class RO(text_clean.ParaDedup):
    def __init__(self, path): self.m = np.memmap(path, dtype=np.uint8, mode="r")
    def seen(self, key): return all(self.m[ix >> 3] & (1 << (ix & 7)) for ix in self._idx(key))
bl = {g: RO(f"/dev/shm/fd1t_para/{g}.bloom") for g in ("en_web", "en_ref") if os.path.exists(f"/dev/shm/fd1t_para/{g}.bloom")}
print("bloom bytes", {g: b.m.shape[0] for g, b in bl.items()}, "BITS/8", text_clean.ParaDedup.BITS // 8, flush=True)
res["bloom_fp_est_pct"] = {g: round(100 * float(np.unpackbits(np.asarray(b.m[np.random.default_rng(1).integers(0, b.m.shape[0], 2_000_000)])).mean()) ** text_clean.ParaDedup.K, 4) for g, b in bl.items()}
print("BLOOM_FP", res["bloom_fp_est_pct"], flush=True)
xg = collections.defaultdict(lambda: [0, 0, 0])
for d, t in docs:
    g = DOMG[d]; other = "en_ref" if g == "en_web" else ("en_web" if g in ("en_ref", "math") else None)
    if other not in bl: continue
    keys = [WS.sub(" ", p.strip().lower()) for p in t.split("\n")]; keys = [k for k in keys if len(k) >= 60]
    if not keys: continue
    hit = sum(bl[other].seen(k) for k in keys); xg[d][0] += hit; xg[d][1] += len(keys); xg[d][2] += int(hit / len(keys) >= 0.5)
res["cross_group"] = {d: dict(vs="en_ref" if DOMG[d] == "en_web" else "en_web", para_dup_pct=round(100 * a / max(1, b), 2), docs_half_dup_pct=None, n_paras=b)
                      for d, (a, b, h) in xg.items()}
ndocs = collections.Counter(d for d, _ in docs)
for d in res["cross_group"]: res["cross_group"][d]["docs_half_dup_pct"] = round(100 * xg[d][2] / max(1, ndocs[d]), 2)
print("CROSS", json.dumps(res["cross_group"]), flush=True)
# 4 factual density
PN = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+(?:of|the|and|de|von)?\s*[A-Z][a-z]+)+)\b"); NUM = re.compile(r"\d+(?:[.,]\d+)?"); YR = re.compile(r"\b(1[5-9]\d\d|20[0-2]\d)\b")
ZYR = re.compile(r"(1[5-9]\d\d|20[0-2]\d)年")
fd = collections.defaultdict(lambda: np.zeros(4))
for d, t in docs:
    n = max(1, len(t)) / 1000; zh = DOMG[d] == "zh"
    fd[d] += np.array([len(PN.findall(t)) / n if not zh else 0, len(NUM.findall(t)) / n, (len(ZYR.findall(t)) if zh else len(YR.findall(t))) / n, 1])
res["fact_density_per_1k_chars"] = {d: dict(proper_nouns=round(v[0] / v[3], 2), numbers=round(v[1] / v[3], 2), years=round(v[2] / v[3], 2)) for d, v in fd.items()}
print("FACT", json.dumps(res["fact_density_per_1k_chars"]), flush=True)
# 2 knowledge coverage vs MMLU / CMMLU subjects (dev questions -> distinctive terms)
os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_DATASETS_CACHE="/opt/hf_eval/datasets")
import datasets
STOP = set("which what following about would there their these those where when other because between could should being under after before during cannot without within using answer correct statement true false following".split())
en_docs = [t.lower() for d, t in docs if DOMG[d] in ("en_web", "en_ref")]; zh_docs = [t for d, t in docs if DOMG[d] == "zh"]
import math
def distinctive(term_lists, k=30):
    """term_lists: subject -> Counter of terms; returns subject -> top-k terms by tf * log(nsub / df)"""
    df = collections.Counter(w for c in term_lists.values() for w in c); n = len(term_lists)
    return {s: [w for w, _ in sorted(((w, f * math.log(n / df[w])) for w, f in c.items() if f >= 3 and df[w] < n * 0.3), key=lambda x: -x[1])[:k]]
            for s, c in term_lists.items()}
def coverage(terms, docs_):
    return round(100 * sum(sum(w in t for w in terms) >= 3 for t in docs_) / max(1, len(docs_)), 2)
mm = {}
for sub in sorted(os.listdir("/opt/hf_eval/datasets/cais___mmlu")):
    if sub.startswith(("_", ".")) or sub in ("all", "auxiliary_train"): continue
    try: ds = datasets.load_dataset("cais/mmlu", sub, split="test")
    except Exception: continue
    mm[sub] = collections.Counter(w for x in ds for w in set(re.findall(r"[a-z]{4,}", (x["question"] + " " + " ".join(x["choices"])).lower())) if w not in STOP)
mt = distinctive(mm); cov = {s: coverage(t, en_docs) for s, t in mt.items()}
wiki_docs = [t.lower() for d, t in docs if d == "wiki"]
res["mmlu_terms_example"] = {s: mt[s][:10] for s in list(mt)[:3]}
res["mmlu_subject_coverage_pct_of_en_docs"] = dict(sorted(cov.items(), key=lambda x: x[1]))
cm = {}
for sub in sorted(os.listdir("/opt/hf_eval/datasets/haonan-li___cmmlu")):
    if sub.startswith(("_", ".")): continue
    try: ds = datasets.load_dataset("haonan-li/cmmlu", sub, split="test")
    except Exception: continue
    cm[sub] = collections.Counter(g for x in ds for s_ in [x["Question"] + " " + x["A"] + " " + x["B"] + " " + x["C"] + " " + x["D"]]
                                  for g in set(s_[i:i + 2] for i in range(len(s_) - 1)) if re.fullmatch(r"[一-鿿]{2}", g))
ct = distinctive(cm); zcov = {s: coverage(t, zh_docs) for s, t in ct.items()}
res["cmmlu_terms_example"] = {s: ct[s][:10] for s in ("traditional_chinese_medicine", "ancient_chinese", "astronomy") if s in ct}
res["cmmlu_subject_coverage_pct_of_zh_docs"] = dict(sorted(zcov.items(), key=lambda x: x[1]))
print("MMLU median", float(np.median(list(cov.values()))), "CMMLU median", float(np.median(list(zcov.values()))), flush=True)
print("MMLU_COV lowest", list(res["mmlu_subject_coverage_pct_of_en_docs"].items())[:12], "highest", list(res["mmlu_subject_coverage_pct_of_en_docs"].items())[-5:], flush=True)
print("CMMLU_COV lowest", list(res["cmmlu_subject_coverage_pct_of_zh_docs"].items())[:12], "highest", list(res["cmmlu_subject_coverage_pct_of_zh_docs"].items())[-5:], flush=True)
print("TERMS", json.dumps(res["mmlu_terms_example"]), json.dumps(res["cmmlu_terms_example"], ensure_ascii=False), flush=True)
# 3 semantic diversity (e5-base, GPU)
import torch
torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA has no engine for e5 on B300 in this venv (first run crashed)
from transformers import AutoTokenizer, AutoModel
mp = (glob.glob("/opt/hf_home/hub/models--intfloat--multilingual-e5-base/snapshots/*") + glob.glob("/opt/fd1t/qs_emb/models--intfloat--multilingual-e5-base/snapshots/*"))[0]
tk = AutoTokenizer.from_pretrained(mp); md = AutoModel.from_pretrained(mp, torch_dtype=torch.float16).cuda().eval()
E = []
with torch.no_grad():
    for i in range(0, len(docs), 64):
        b = tk(["passage: " + t[:3000] for _, t in docs[i:i + 64]], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        h = md(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1); e = (h * m).sum(1) / m.sum(1); E.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
E = torch.cat(E); S = E @ E.T; S.fill_diagonal_(-1)
labs = np.array([d for d, _ in docs]); semdup = (S.max(1).values >= 0.95).numpy()
iu = torch.triu_indices(len(E), len(E), 1); mean_cos = float(S[iu[0], iu[1]].mean())
X = E.numpy(); C = X[np.random.default_rng(0).choice(len(X), 64, replace=False)]
for _ in range(20):
    a = (X @ C.T).argmax(1); C = np.stack([X[a == k].mean(0) if (a == k).any() else C[k] for k in range(64)]); C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
cnt = np.bincount(a, minlength=64) / len(a); ent = float(-(cnt[cnt > 0] * np.log(cnt[cnt > 0])).sum() / np.log(64))
res["semantic"] = dict(n=len(docs), semantic_neardup_pct=round(100 * semdup.mean(), 2), mean_pairwise_cos=round(mean_cos, 4), cluster_entropy_64=round(ent, 3),
                       largest_cluster_pct=round(100 * cnt.max(), 2),
                       per_domain={d: dict(n=int((labs == d).sum()), semdup_pct=round(100 * semdup[labs == d].mean(), 2),
                                           intra_cos=round(float(S[np.ix_(labs == d, labs == d)][S[np.ix_(labs == d, labs == d)] > -1].mean()), 4) if (labs == d).sum() > 2 else None)
                                   for d in sorted(set(labs))})
print("SEM", json.dumps({k: v for k, v in res["semantic"].items() if k != "per_domain"}), json.dumps(res["semantic"]["per_domain"]), flush=True)
json.dump(res, open("/opt/pretrain_next/checks/audit4_20261202.json", "w"), ensure_ascii=False, indent=1); print("AUDIT4_DONE")
