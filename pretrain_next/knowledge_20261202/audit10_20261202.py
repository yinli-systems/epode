#!/usr/bin/env python3
"""audit10_20261202.py (2026-12-02 22:35Z). Also check 10 data-quality dimensions  keeping the test short:
unique information gain, factual reliability, knowledge coverage, semantic diversity, reasoning depth, code correctness, mathematical validity,
linguistic quality, discourse coherence, stylistic diversity. Knowledge coverage and semantic diversity are in audit4_20261202.json.
Sample from the frozen launch mix (MIX_LAUNCH.txt chunks), read-only.

modes
  sample   (omni-tide venv, GPU for e5): draws docs per domain, computes the objective measures, writes audit10_sample.jsonl + audit10_obj.json
           objective: zstd ratio and duplicate-line share (redundancy), reasoning-marker density, garble share, Python parse rate
           (```python blocks or Python-looking files; Python-2 print counted apart), brace balance for C-like code, arithmetic check of
           "a op b = c" (op + - * x / with x only as the times sign), e5 adjacent-paragraph cosine minus random same-domain pairs
  judge    (vllm venv): Qwen3-30B-A3B-Instruct-2507 FP8 scores JUDGE_N docs per domain on a fixed rubric (JSON) -> audit10_judge.jsonl
  report   : per-domain table + token-weighted s1 means -> audit10_20261202.json, prints a summary"""
import glob, json, math, os, re, sys, random, collections
import numpy as np
CK = "/opt/pretrain_next/checks"; R = "/opt/fd1t/reels_s1"
MODE = sys.argv[1]
mix = {c: float(w) for c, w in (kv.split("=") for kv in open(f"{CK}/MIX_LAUNCH.txt").read().strip().split(","))}
dom = lambda c: re.sub(r"_c\d+$", "", c)
dw = collections.Counter()
for c, w in mix.items(): dw[dom(c)] += w
TOT = sum(dw.values())
CODE = {"code", "code_src", "code_syn"}
JUDGE_N = 40; OBJ_N = 160

if MODE == "sample":
    from tokenizers import Tokenizer
    T = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); rnd = random.Random(23)
    def sample(chunks, n):
        parts = sorted(p for c in chunks for p in glob.glob(f"{R}/{c}/part-*.u16")); out = []
        for _ in range(n * 5):
            if len(out) >= n or not parts: break
            a = np.memmap(rnd.choice(parts), dtype=np.uint16, mode="r")
            if len(a) < 100000: continue
            s = rnd.randrange(0, len(a) - 80000); w = np.asarray(a[s:s + 80000]); z = np.flatnonzero(w == 0)
            if len(z) >= 2: out.append(T.decode(w[z[0] + 1:z[1]].tolist()))
        return out
    by = collections.defaultdict(list)
    for c in mix: by[dom(c)].append(c)
    docs = []
    for d, cs in sorted(by.items()):
        for i, t in enumerate(sample(cs, OBJ_N)): docs.append(dict(id=f"{d}:{i}", dom=d, text=t))
    print("sampled", len(docs), dict(collections.Counter(x["dom"] for x in docs)), flush=True)
    for d in sorted(CODE & set(by)):
        for x in [x for x in docs if x["dom"] == d][:3]: print("CODE_HEAD", d, repr(x["text"][:160]), flush=True)
    import zlib  # compression ratio as a redundancy proxy (zstandard is not in this venv)

    RE_EN = re.compile(r"\b(because|therefore|thus|hence|since|implies|consequently|it follows|as a result|which means|so that)\b", re.I)
    RE_ZH = re.compile(r"(因此|所以|因为|由于|从而|于是|可得|推出|可知|故而|即得|这意味着)")
    GARBLE = re.compile(r"[�]|Ã.|â€|Â\s")
    PYSIG = re.compile(r"^\s*(def \w+\(|class \w+[\(:]|import \w|from [\w.]+ import )", re.M)
    CSIG = re.compile(r"^\s*(function |const |let |var |public |private |#include|package |using |func |fn )", re.M)
    PYBLK = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S)
    NUM = r"-?\d+(?:\.\d+)?"
    ARITH = re.compile(r"(" + NUM + r")\s*(\+|-|\*|×|\\times|÷|\\div|/)\s*(" + NUM + r")\s*=\s*(" + NUM + r")(?![\d.]|,\d|\s*[+\-*/×÷^(])")
    import ast, warnings
    warnings.filterwarnings("ignore")
    def arith(t):
        """check isolated 'a op b = c'; skip when the left operand continues a longer expression (operator, letter, digit, comma before it)"""
        ok = bad = 0
        for m in ARITH.finditer(t):
            st = m.start(); prev = t[st - 1] if st else " "
            if (prev.isascii() and prev.isalnum()) or prev in "._,)]}^\\": continue  # operand glued to a token (x3, 1,000, 2^3, \\frac)
            pre = t[max(0, st - 6):st].rstrip()
            if pre and pre[-1] in "+-*/×÷^": continue  # continues a longer expression: 2 + 3 × 4 = 14
            a, op, b, c = m.groups(); a, b, c2 = float(a), float(b), float(c)
            if op in ("/", "÷", "\\div"):
                if b == 0: continue
                v = a / b
                if "." not in c and not v.is_integer(): continue  # integer quotient or a date like 12/25
            else: v = {"+": a + b, "-": a - b, "*": a * b, "×": a * b, "\\times": a * b}[op]
            if op == "-" and a > 1000 and b < 13: continue  # 2023-10 style dates
            dec = len(c.split(".")[1]) if "." in c else 0
            tol = 0.5 * 10 ** (-dec) + 1e-9 if dec else 1e-9
            if abs(v - c2) <= max(tol, 1e-9 * abs(v)): ok += 1
            else: bad += 1
        return ok, bad
    obj = collections.defaultdict(lambda: collections.defaultdict(list))
    for x in docs:
        d, t = x["dom"], x["text"]; o = obj[d]; tt = t[:20000]
        if len(tt) < 50: continue
        o["zstd_ratio"].append(len(zlib.compress(tt.encode(), 9)) / max(1, len(tt.encode())))
        ls = [l.strip() for l in tt.split("\n") if len(l.strip()) > 20]
        if ls: o["dup_line_pct"].append(100 * (1 - len(set(ls)) / len(ls)))
        o["reason_markers_per_1k"].append(1000 * (len(RE_EN.findall(tt)) + len(RE_ZH.findall(tt))) / len(tt))
        o["garble_per_1k"].append(1000 * len(GARBLE.findall(tt)) / len(tt))
        ok, bad = arith(tt); o["arith_ok"].append(ok); o["arith_bad"].append(bad)
        if d in CODE or "```" in t:
            units = PYBLK.findall(t)
            if not units and d in CODE and len(PYSIG.findall(t)) >= 2 and not CSIG.search(t): units = [t]
            for u in units:
                if ">>>" in u: continue  # doctest / REPL transcripts are not files
                u = "\n".join(l for l in u.split("\n") if not l.lstrip().startswith(("%", "!")))  # notebook magics
                try: ast.parse(u); o["py_ok"].append(1); continue
                except Exception: pass
                try: ast.parse(u.split("\n", 1)[1] if "\n" in u else ""); o["py_ok"].append(1); o["py_hdr"].append(1); continue
                except Exception: pass
                o["py_ok"].append(0); o["py2"].append(int(bool(re.search(r"^\s*print [^(=\s]", u, re.M))))
            if d in CODE and CSIG.search(t) and not units:
                s2 = re.sub(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', "", t, flags=re.S)
                o["brace_ok"].append(int(s2.count("{") == s2.count("}") and s2.count("(") == s2.count(")")))
    res = {}
    for d, o in obj.items():
        r = {k: round(float(np.mean(v)), 4) for k, v in o.items() if v and k not in ("arith_ok", "arith_bad", "py_ok", "py2", "py_hdr", "brace_ok")}
        a, b = sum(o["arith_ok"]), sum(o["arith_bad"]); r["arith_checked"] = a + b; r["arith_err_pct"] = round(100 * b / (a + b), 2) if a + b else None
        if o["py_ok"]: r["py_units"] = len(o["py_ok"]); r["py_parse_ok_pct"] = round(100 * np.mean(o["py_ok"]), 2); r["py2_of_fail"] = int(sum(o["py2"])); r["py_ok_after_header_strip"] = len(o["py_hdr"])
        if o["brace_ok"]: r["clike_files"] = len(o["brace_ok"]); r["brace_balanced_pct"] = round(100 * np.mean(o["brace_ok"]), 2)
        res[d] = r
    # discourse coherence: e5 cosine of adjacent paragraphs vs random paragraphs of the same domain
    import torch
    torch.backends.cuda.enable_cudnn_sdp(False)
    from transformers import AutoTokenizer, AutoModel
    mp = glob.glob("/opt/hf_home/hub/models--intfloat--multilingual-e5-base/snapshots/*")[0]
    tk = AutoTokenizer.from_pretrained(mp); md = AutoModel.from_pretrained(mp, torch_dtype=torch.float16).cuda().eval()
    paras, owner = [], []
    for j, x in enumerate(docs):
        if x["dom"] in CODE: continue
        ps = [p.strip() for p in x["text"].split("\n") if len(p.strip()) >= 80][:6]
        if len(ps) >= 3: paras += ps; owner += [j] * len(ps)
    E = []
    with torch.no_grad():
        for i in range(0, len(paras), 128):
            b = tk(["passage: " + p[:1500] for p in paras[i:i + 128]], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            h = md(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1)
            E.append(torch.nn.functional.normalize(((h * m).sum(1) / m.sum(1)).float(), dim=-1).cpu())
    E = torch.cat(E).numpy() if E else np.zeros((0, 768)); owner = np.array(owner)
    coh = collections.defaultdict(lambda: [[], []]); rr = np.random.default_rng(5)
    for i in range(len(paras) - 1):
        if owner[i] == owner[i + 1]: coh[docs[owner[i]]["dom"]][0].append(float(E[i] @ E[i + 1]))
    for d in coh:
        idx = np.flatnonzero(np.array([docs[o]["dom"] == d for o in owner]))
        if len(idx) < 10: continue
        a_, b_ = rr.choice(idx, 400), rr.choice(idx, 400); keep = owner[a_] != owner[b_]
        coh[d][1] = [float(E[p] @ E[q]) for p, q in zip(a_[keep], b_[keep])]
    for d, (adj, rnd_) in coh.items():
        if adj and rnd_: res[d].update(adj_par_cos=round(np.mean(adj), 4), rand_par_cos=round(np.mean(rnd_), 4), coherence_gap=round(np.mean(adj) - np.mean(rnd_), 4))
    json.dump(res, open(f"{CK}/audit10_obj.json", "w"), indent=1)
    with open(f"{CK}/audit10_sample.jsonl", "w") as f:
        cnt = collections.Counter()
        for x in docs:
            if cnt[x["dom"]] < JUDGE_N and len(x["text"]) >= 200: f.write(json.dumps(x, ensure_ascii=False) + "\n"); cnt[x["dom"]] += 1
    print("OBJ_DONE", flush=True)

elif MODE == "judge":
    from vllm import LLM, SamplingParams
    MP = "/opt/saga_chat/models/qwen3_30b_fp8"
    GENRES = ["encyclopedic", "textbook/educational", "academic paper", "news", "forum Q&A", "blog/opinion", "fiction/narrative", "how-to/instructional",
              "commercial/marketing", "legal/government", "dialogue/chat", "code/documentation", "math problem/solution", "other"]
    RUB = f"""You are auditing documents in a language-model pretraining corpus. Read the document and score it. Reply with ONE JSON object only, keys:
"info_value": 1-5 (1 = no knowledge: boilerplate, ads, spam, trivial chatter; 3 = some useful facts or explanations; 5 = dense, non-trivial knowledge an educated reader would learn from),
"factual_errors": the number of statements you are confident are factually false or fabricated (0 if none),
"factual_reliability": 1-5 (1 = several clear errors or fabrications; 3 = mostly unverifiable or some doubtful claims; 5 = accurate as far as you can tell),
"reasoning_depth": 1-5 (1 = no reasoning, only statements or lists; 3 = explains why or how; 5 = multi-step derivation, proof or argument),
"linguistic_quality": 1-5 (1 = garbled, broken or machine-translated; 3 = understandable with clear problems; 5 = fluent and well edited),
"coherence": 1-5 (1 = disjointed or spliced fragments; 3 = loosely organised; 5 = one logically organised whole),
"genre": one of {json.dumps(GENRES)},
"code_correct": 1-5 if the document is mainly source code or contains substantial code (1 = broken or wrong, 5 = correct and runnable), else null,
"math_valid": 1-5 if the document contains calculations or derivations (1 = clear mathematical errors, 5 = all correct), else null,
"error_example": a short quote of the clearest factual or mathematical error, or "".
The document may be English, Chinese or code; judge it in its own language. It may be cut off at the end; do not penalise the cut."""
    xs = [json.loads(l) for l in open(f"{CK}/audit10_sample.jsonl")]
    llm = LLM(MP, max_model_len=10240, gpu_memory_utilization=0.6, enforce_eager=True, trust_remote_code=False,
              attention_config={"backend": "TRITON_ATTN"})  # FA CuTe path fails here (cutlass.cute has no ThrMma); env var is ignored in vLLM 0.20
    sp = SamplingParams(temperature=0.0, max_tokens=400)
    def cut(t):
        zh = len(re.findall(r"[一-鿿]", t[:2000])) > 400
        return t[:5000] if zh else t[:9000]
    conv = [[{"role": "system", "content": RUB}, {"role": "user", "content": "DOCUMENT:\n<<<\n" + cut(x["text"]) + "\n>>>\nJSON:"}] for x in xs]
    outs = llm.chat(conv, sp, use_tqdm=False)
    with open(f"{CK}/audit10_judge.jsonl", "w") as f:
        for x, o in zip(xs, outs):
            t = o.outputs[0].text; m = re.search(r"\{.*\}", t, re.S); j = None
            if m:
                try: j = json.loads(m.group(0))
                except Exception: j = None
            f.write(json.dumps(dict(id=x["id"], dom=x["dom"], j=j, raw=None if j else t[:300]), ensure_ascii=False) + "\n")
    print("JUDGE_DONE", sum(1 for _ in open(f"{CK}/audit10_judge.jsonl")), flush=True)

elif MODE == "report":
    obj = json.load(open(f"{CK}/audit10_obj.json")); J = [json.loads(l) for l in open(f"{CK}/audit10_judge.jsonl")]
    KEYS = ["info_value", "factual_reliability", "factual_errors", "reasoning_depth", "linguistic_quality", "coherence", "code_correct", "math_valid"]
    per = collections.defaultdict(lambda: collections.defaultdict(list)); genres = collections.defaultdict(collections.Counter); ex = collections.defaultdict(list)
    bad = 0
    for r in J:
        j = r["j"]
        if not isinstance(j, dict): bad += 1; continue
        for k in KEYS:
            v = j.get(k)
            if isinstance(v, (int, float)): per[r["dom"]][k].append(float(v))
        genres[r["dom"]][str(j.get("genre"))] += 1
        if j.get("error_example") and (j.get("factual_errors") or 0) > 0: ex[r["dom"]].append(str(j["error_example"])[:140])
    out = {"judge_parse_failures": bad, "per_domain": {}, "s1_weighted": {}}
    for d in sorted(set(obj) | set(per)):
        row = dict(s1_pct=round(100 * dw[d] / TOT, 2))
        for k, v in per[d].items(): row[k] = round(float(np.mean(v)), 2); row[k + "_n"] = len(v)
        if per[d]["factual_errors"]: row["docs_with_error_pct"] = round(100 * np.mean([e > 0 for e in per[d]["factual_errors"]]), 1)
        row.update(obj.get(d, {}))
        g = genres[d]; n = sum(g.values())
        if n: row["genre_top"] = g.most_common(3); row["genre_entropy_bits"] = round(-sum(c / n * math.log2(c / n) for c in g.values()), 2)
        row["error_examples"] = ex[d][:3]
        out["per_domain"][d] = row
    allg = collections.Counter()
    for d, g in genres.items():
        n = sum(g.values())
        for k, c in g.items(): allg[k] += dw[d] / TOT * c / n
    s = sum(allg.values()); out["s1_genre_mix_pct"] = {k: round(100 * v / s, 1) for k, v in allg.most_common()}
    out["s1_genre_entropy_bits"] = round(-sum(v / s * math.log2(v / s) for v in allg.values()), 2)
    for k in KEYS + ["coherence_gap", "zstd_ratio", "reason_markers_per_1k", "arith_err_pct", "py_parse_ok_pct"]:
        num = den = 0
        for d, row in out["per_domain"].items():
            if isinstance(row.get(k), (int, float)): num += dw[d] * row[k]; den += dw[d]
        if den: out["s1_weighted"][k] = round(num / den, 3)
    json.dump(out, open(f"{CK}/audit10_20261202.json", "w"), ensure_ascii=False, indent=1)
    cols = ["s1_pct", "info_value", "factual_reliability", "docs_with_error_pct", "reasoning_depth", "linguistic_quality", "coherence", "code_correct",
            "math_valid", "coherence_gap", "zstd_ratio", "dup_line_pct", "arith_err_pct", "arith_checked", "py_parse_ok_pct", "genre_entropy_bits"]
    print("dom " + " ".join(cols))
    for d, row in sorted(out["per_domain"].items(), key=lambda x: -x[1]["s1_pct"]):
        print(d, " ".join(str(row.get(c, "-")) for c in cols))
    print("S1W", json.dumps(out["s1_weighted"])); print("GENRE", json.dumps(out["s1_genre_mix_pct"]), out["s1_genre_entropy_bits"], "parse_fail", bad)
    for d, row in out["per_domain"].items():
        if row["error_examples"]: print("ERR", d, json.dumps(row["error_examples"], ensure_ascii=False)[:420])
    print("REPORT_DONE")
