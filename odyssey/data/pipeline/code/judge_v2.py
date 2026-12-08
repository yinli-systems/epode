"""judge_v2: calibrated 0-9 digit judge with logprob expected score (the v1 JSON rubric saturated: ~90% of code got 5/5).
Reuses prompt files from prep (the 'prompt' field = v1 rubric + document); the rubric is swapped for RUBRIC_V2[key].
  judge_v2.py run PROMPTS OUT MODEL [--minutes 28]   (env GPU_UTIL, MAX_LEN, ATTN_BACKEND, REVERSE as in teacher_label_data1t)
  judge_v2.py merge OUT1 [OUT2 ...] -> OUT1/labels.v2.jsonl {id,key,source,score(expected 0-9),top}"""
import sys, os, glob, json, time, math
BASE = """Rate how valuable the document below is as pretraining data for a strong language model, on a 0-9 scale.
9 = exceptional: textbook or encyclopedia grade exposition, rigorous correct solution, exemplary code (top 1% of the web).
7-8 = clearly high-quality educational, technical or literary content; well written, accurate, complete.
5-6 = clean and informative but ordinary.
3-4 = mediocre: thin or generic content, partly boilerplate or navigation, minor errors.
1-2 = low value: spam/SEO, listicle, product copy, link or tag lists, machine-translated, garbled, truncated mid-sentence, repeated lines/loops.
0 = garbage or harmful.
Be strict: a typical clean web page deserves 4-5; reserve 8-9 for material a teacher would assign."""
ADD = dict(en="", zh="\nThe document is in Chinese; judge as a native Chinese editor (fluency, 机翻腔, 标题党, 广告软文).",
           math="\nThe document is mathematical: correct, clear, well-explained derivations or solutions score high; wrong or garbled maths scores 0-2; bare answers without reasoning at most 4.",
           code="\nThe document is code or about code: readable, idiomatic, complete, documented code scores high; boilerplate, auto-generated, minified, config dumps or broken code 0-3.",
           ar="\nThe document is in Arabic; judge as a native Arabic editor.")
TAIL = "\n\nAnswer with a single digit 0-9 and nothing else."
def prompt(r, key):
    doc = r["prompt"].split("<document>\n", 1)[1]
    return BASE + ADD.get(key, "") + TAIL + "\n\n<document>\n" + doc
def run(pd, out, model, minutes):
    from vllm import LLM, SamplingParams
    t0 = time.time(); os.makedirs(out, exist_ok=True); done = set()
    for f in glob.glob(f"{out}/v2_*.jsonl"):
        done |= {json.loads(l)["id"] for l in open(f)}
    kw = {"attention_backend": os.environ["ATTN_BACKEND"]} if os.environ.get("ATTN_BACKEND") else {}
    llm = LLM(model=model, max_model_len=int(os.environ.get("MAX_LEN", "8192")), gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.85")), enable_prefix_caching=True, **kw)
    tok = llm.get_tokenizer(); dig = {tok.encode(str(d), add_special_tokens=False)[0]: d for d in range(10)}
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    files = sorted(glob.glob(f"{pd}/*/part-*.jsonl"), reverse=bool(os.environ.get("REVERSE")))
    for f in files:
        key = f.split("/")[-2]; rows = [json.loads(l) for l in open(f)]; rows = [r for r in rows if r["id"] not in done]
        for i in range(0, len(rows), 4096):
            if (time.time() - t0) / 60 > minutes: print("SEGMENT_END", flush=True); return
            b = rows[i:i + 4096]
            lim = int(os.environ.get("MAX_LEN", "8192")) - 64; ps_ = []
            for r in b:                                   # data1t_v2: token-length guard (char-based view can exceed MAX_LEN for zh/code)
                q = prompt(r, key); n = len(tok.encode(q, add_special_tokens=False))
                while n > lim:
                    q = q[:int(len(q) * lim / n * 0.95)]; n = len(tok.encode(q, add_special_tokens=False))
                ps_.append(q)
            outs = llm.chat([[{"role": "user", "content": q}] for q in ps_], sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            with open(f"{out}/v2_{os.getpid()}.jsonl", "a") as fo:
                for r, o in zip(b, outs):
                    lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
                    ps = {dig[t]: math.exp(v.logprob) for t, v in lp.items() if t in dig}; z = sum(ps.values()) or 1
                    fo.write(json.dumps(dict(id=r["id"], key=key, source=r["source"], score=round(sum(d * p for d, p in ps.items()) / z, 3),
                                             top=o.outputs[0].text, pmass=round(z, 3))) + "\n")
            print(f"{time.strftime('%H:%M:%S')} {f} {i + len(b)}/{len(rows)}", flush=True)
def merge(outs):
    seen = {}
    for o in outs:
        for f in glob.glob(f"{o}/v2_*.jsonl"):
            for l in open(f):
                r = json.loads(l); seen.setdefault(r["id"], r)
    with open(f"{outs[0]}/labels.v2.jsonl", "w") as fo:
        for r in seen.values(): fo.write(json.dumps(r) + "\n")
    print("merged", len(seen))
if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[6]) if len(sys.argv) > 6 else 28)
    else: merge(sys.argv[2:])
