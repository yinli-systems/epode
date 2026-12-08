#!/usr/bin/env python3
"""s1_content.py.
Reads the held-out slices of every live s1 domain (proxy_s1/val/<domain>.u16, sampled by mix weight from the flagship reels) and reports per
domain: share of docs in multiple-choice format (A./B./... options), MC with a lettered answer, Q&A format, and how often the topics where
MMLU is weakest (religion, law, sociology, medicine, economics, psychology, history) appear; plus 4 random excerpts per domain."""
import numpy as np, glob, os, re, json, random
from tokenizers import Tokenizer
T = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
P = "/opt/flag_eval/data_hunt/proxy_s1"
mix = dict(x.split("=") for x in open(f"{P}/mix.txt").read().strip().split(","))
dom = {}
for k, v in mix.items():
    d = re.sub(r"_c\d+$", "", k); dom[d] = dom.get(d, 0) + float(v)
S = sum(dom.values())
MC = re.compile(r"(?m)^\s*\(?[A-D][\.\)]\s+\S.*\n\s*\(?[B-E][\.\)]\s+\S")
ANS = re.compile(r"(?i)(answer|答案)\s*[:：是为]?\s*\(?[A-D]\b")
QA = re.compile(r"(?im)^(question|q|问题|问)\s*[:：]")
TOP = {"religion": r"\b(religio\w*|theolog\w*|buddhis\w*|hindu\w*|islam\w*|christian\w*|scripture)\b|宗教|佛教|基督|伊斯兰",
       "law": r"\b(court|statute|plaintiff|jurisprudence|constitution\w*|tort)\b|法院|宪法|法律",
       "sociology": r"\b(sociolog\w*|social class|socialization|stratification)\b|社会学",
       "medicine": r"\b(patient|diagnos\w*|clinical|symptom\w*|disease|therapy)\b|患者|临床|诊断",
       "economics": r"\b(inflation|gdp|monetary|fiscal|elasticity|macroeconom\w*|microeconom\w*)\b|通货膨胀|宏观经济",
       "psychology": r"\b(psycholog\w*|cognitive|behaviorism|freud|conditioning)\b|心理学",
       "history": r"\b(century|empire|dynasty|revolution|ancient)\b|朝代|世纪|帝国"}
TOPC = {k: re.compile(v, re.I) for k, v in TOP.items()}
out, ex = {}, {}; rnd = random.Random(7)
for f in sorted(glob.glob(f"{P}/val/*.u16")):
    d = os.path.basename(f)[:-4]; a = np.fromfile(f, dtype=np.uint16); z = np.flatnonzero(a == 0); docs = []
    for i in range(len(z) - 1):
        s, e = z[i] + 1, z[i + 1]
        if e - s > 30: docs.append(T.decode(a[s:e].tolist()))
    if not docs: continue
    n = len(docs)
    r = dict(share=round(100 * dom.get(d, 0) / S, 2), docs=n,
             mc=round(100 * sum(bool(MC.search(t)) for t in docs) / n, 1),
             mc_ans=round(100 * sum(bool(MC.search(t)) and bool(ANS.search(t)) for t in docs) / n, 1),
             qa=round(100 * sum(bool(QA.search(t)) for t in docs) / n, 1))
    for k, p in TOPC.items(): r[k] = round(100 * sum(bool(p.search(t[:3000])) for t in docs) / n, 1)
    out[d] = r; ex[d] = [t[:700] for t in rnd.sample(docs, min(4, n))]
json.dump(dict(stats=out, ex=ex), open("/opt/tmp/s1_content.json", "w"), ensure_ascii=False)
hdr = "domain          share  docs   mc%  mc+ans%  qa% | " + " ".join(f"{k[:6]:>6s}" for k in TOP)
print(hdr)
for d, r in sorted(out.items(), key=lambda x: -x[1]["share"]):
    print(f"{d:15s} {r['share']:5.2f} {r['docs']:5d} {r['mc']:5.1f} {r['mc_ans']:6.1f} {r['qa']:5.1f} | " + " ".join(f"{r[k]:6.1f}" for k in TOP))
w = sum(out[d]["share"] for d in out)
for k in ["mc", "mc_ans", "qa"] + list(TOP):
    print(f"WEIGHTED {k}: {sum(out[d][k] * out[d]['share'] for d in out) / w:.2f}%")
