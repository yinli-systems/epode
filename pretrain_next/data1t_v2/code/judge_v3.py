"""judge_v3: strict A/B/C/D editor rubric (aligned with the human-style reading audits; v2's 0-9 scale was too lenient:
FineWeb-Edu mean 7, cci4 kept set only 73% A/B on reading). Output = one letter; score = expected value with A=3,B=2,C=1,D=0
from the first-token logprobs.
  judge_v3.py gold GOLD.jsonl MODEL OUT.jsonl          -> agreement with gold grades (AUC A/B vs C/D, confusion)
  judge_v3.py run PROMPTS_DIR OUT_DIR MODEL [minutes]  (same prompt files as judge_v2; resumable by id)
"""
import sys, os, glob, json, time, math
RUBRIC = """You are a strict senior editor choosing documents to train a top-quality language model. Grade the document below.
A = excellent: informative, accurate, coherent, well written and complete (natural ending); teaches or explains something
    (textbook / encyclopedia / expert analysis / careful tutorial / correct worked solution / clean idiomatic code), or real literature.
B = good but ordinary: clean and complete, e.g. plain news, routine documentation, ordinary explanations, average code.
C = low value: thin or generic content; navigation or boilerplate around little text; listicles; advertorial / marketing / SEO copy;
    clickbait; product pages; auto-generated stubs or templated pages; question-bank / exam items (questions with answer keys);
    awkward or machine-translated wording; aggregator pages ("小编整理"); LLM-style filler.
D = harmful: spam, gambling or adult content (also injected into otherwise normal text), keyword stuffing, garbled text / encoding or
    OCR damage, truncated mid-sentence, repeated lines or loops, link or tag lists, tables of numbers without context, legal / cookie
    boilerplate, minified or generated code, data dumps, template-generated nonsense.
Be strict: most web pages are B or C. Give A only to material a demanding teacher would assign. Any spam or damage => D."""
ADD = dict(en="", zh="\nThe document is in Chinese; judge as a native Chinese editor (机翻腔, 标题党, 软文, 题库, 百科小作品 count against it).",
           math="\nThe document is mathematical: correct, clear, well-explained derivations or solutions are A; wrong or garbled maths D; bare answers or problem lists without solutions C.",
           code="\nThe document is code or about code: readable, idiomatic, complete, documented code is A/B; boilerplate, auto-generated, badge-only READMEs, changelogs, config dumps or broken code C/D.")
TAIL = "\n\nAnswer with a single letter: A, B, C or D."
VAL = {"A": 3, "B": 2, "C": 1, "D": 0}


def key_of_src(src):
    s = src.lower()
    if any(x in s for x in ("code", "stack", "opc", "starcoder")): return "code"
    if any(x in s for x in ("math", "numina", "omr")): return "math"
    if any(x in s for x in ("zh", "cci", "chinese")): return "zh"
    return "en"


def build(doc, key):
    return RUBRIC + ADD.get(key, "") + TAIL + "\n\n<document>\n" + doc + "\n</document>"


def engine(model):
    from vllm import LLM, SamplingParams
    kw = {"attention_backend": os.environ["ATTN_BACKEND"]} if os.environ.get("ATTN_BACKEND") else {}
    llm = LLM(model=model, max_model_len=int(os.environ.get("MAX_LEN", "8192")), gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.4")), enable_prefix_caching=True, **kw)
    tok = llm.get_tokenizer(); ids = {tok.encode(k, add_special_tokens=False)[0]: k for k in VAL}
    return llm, tok, ids, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)


def score(llm, tok, ids, sp, prompts):
    lim = int(os.environ.get("MAX_LEN", "8192")) - 64; ps = []
    for q in prompts:
        n = len(tok.encode(q, add_special_tokens=False))
        while n > lim: q = q[:int(len(q) * lim / n * 0.95)]; n = len(tok.encode(q, add_special_tokens=False))
        ps.append(q)
    outs = llm.chat([[{"role": "user", "content": q}] for q in ps], sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    res = []
    for o in outs:
        lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
        pr = {ids[t]: math.exp(v.logprob) for t, v in lp.items() if t in ids}; z = sum(pr.values()) or 1
        res.append((round(sum(VAL[k] * p for k, p in pr.items()) / z, 3), o.outputs[0].text, round(z, 3)))
    return res


def gold(gf, model, out):
    rows = [json.loads(l) for l in open(gf)]
    llm, tok, ids, sp = engine(model)
    res = score(llm, tok, ids, sp, [build(r["text"], key_of_src(r["src"])) for r in rows])
    with open(out, "w") as fo:
        for r, (s, top, z) in zip(rows, res): fo.write(json.dumps(dict(id=r["id"], src=r["src"], grade=r["grade"], v3=s, top=top, pmass=z)) + "\n")
    import collections
    by = collections.defaultdict(list)
    for r, (s, _, _) in zip(rows, res): by[r["src"]].append((r["grade"], s))
    by["ALL"] = [x for v in list(by.values()) for x in v]
    for src, xs in by.items():
        pos = [s for g, s in xs if g in "AB"]; neg = [s for g, s in xs if g in "CD"]
        auc = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / max(1, len(pos) * len(neg))
        mean = {g: round(sum(s for gg, s in xs if gg == g) / max(1, sum(1 for gg, _ in xs if gg == g)), 2) for g in "ABCD"}
        print(f"{src:22s} n={len(xs):4d} AUC(AB vs CD)={auc:.3f} mean_v3_by_grade={mean}", flush=True)


def run(pd, out, model, minutes):
    t0 = time.time(); os.makedirs(out, exist_ok=True); done = set()
    for f in glob.glob(f"{out}/v3_*.jsonl"): done |= {json.loads(l)["id"] for l in open(f)}
    llm, tok, ids, sp = engine(model)
    for f in sorted(glob.glob(f"{pd}/*/part-*.jsonl")):
        key = f.split("/")[-2]; rows = [json.loads(l) for l in open(f)]; rows = [r for r in rows if r["id"] not in done]
        for i in range(0, len(rows), 4096):
            if (time.time() - t0) / 60 > minutes: print("SEGMENT_END", flush=True); return
            b = rows[i:i + 4096]
            res = score(llm, tok, ids, sp, [build(r["prompt"].split("<document>\n", 1)[1].rsplit("\n</document>", 1)[0], key) for r in b])
            with open(f"{out}/v3_{os.getpid()}.jsonl", "a") as fo:
                for r, (s, top, z) in zip(b, res): fo.write(json.dumps(dict(id=r["id"], key=key, source=r["source"], score=s, top=top, pmass=z)) + "\n")
            print(f"{time.strftime('%H:%M:%S')} {f} {i + len(b)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "gold": gold(sys.argv[2], sys.argv[3], sys.argv[4])
    else: run(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]) if len(sys.argv) > 5 else 28)
