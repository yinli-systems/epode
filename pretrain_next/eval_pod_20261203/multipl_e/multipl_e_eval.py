"""multipl_e_eval.py (eval pod; 2026-12-06 15:15 Dubai)..
MultiPL-E (nuprl/MultiPL-E: HumanEval + MBPP translated) for JavaScript, Java, C++: greedy pass@1, completion cut at the problem's
stop tokens, program = prompt + completion + tests, run with node / javac+java -ea (javatuples on the classpath) / g++ -std=c++17;
exit code 0 = pass. Timeouts 15 s per program, executed in a thread pool on CPU.

Usage: multipl_e_eval.py CKPT OUT_JSON [--hf]     (--hf: a Hugging Face model dir, e.g. Qwen3-8B as a harness sanity check)
Env: LANGS (default "js java cpp"), BENCH (default "humaneval mbpp"), BS (default 16), MAXNEW (default 512), LIMIT (debug)."""
import os, sys, json, time, shutil, tempfile, subprocess, concurrent.futures as cf, torch
D = "/opt/flag_eval/multipl_e"; ck, out = sys.argv[1], sys.argv[2]; HF = "--hf" in sys.argv
LANGS = os.environ.get("LANGS", "js java cpp").split(); BENCH = os.environ.get("BENCH", "humaneval mbpp").split()
BS = int(os.environ.get("BS", "16")); MAXNEW = int(os.environ.get("MAXNEW", "512")); LIMIT = int(os.environ.get("LIMIT", "0"))
if HF:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(ck); m = AutoModelForCausalLM.from_pretrained(ck, dtype=torch.bfloat16, device_map="cuda").eval()
    BOS = []; EOS = [tok.eos_token_id]; PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc = lambda s: tok.encode(s, add_special_tokens=False); dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
else:
    sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
    from flag_eval_build import build
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file="/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
    m = build(ck, os.environ.get("CFG", "/opt/flag_eval/full_C.json"))   # CFG=/opt/flag_eval/saga_kf7b65.json for Saga x24q
    BOS = [0]; EOS = [0, 9]; PAD = 0               # documents start after <|eot|> as in training
    enc = lambda s: tok.encode(s, add_special_tokens=False); dec = lambda ids: tok.decode(ids, skip_special_tokens=False).replace("<|eot|>", "")

def cut(c, stops):
    k = min([c.find(s) for s in stops if s in c] + [len(c)]); return c[:k]

def run(lang, prog):
    d = tempfile.mkdtemp(dir="/opt/tmp", prefix="mpe_")
    try:
        if lang == "js":
            open(f"{d}/p.js", "w").write(prog); r = subprocess.run(["node", "p.js"], cwd=d, capture_output=True, timeout=15)
        elif lang == "cpp":
            open(f"{d}/p.cpp", "w").write(prog)
            c = subprocess.run(["g++", "-std=c++17", "-O1", "-o", "p", "p.cpp"], cwd=d, capture_output=True, timeout=60)
            if c.returncode: return "compile_error"
            r = subprocess.run(["./p"], cwd=d, capture_output=True, timeout=15)
        else:
            open(f"{d}/Problem.java", "w").write(prog); cp = f"{D}/javatuples-1.2.jar"
            c = subprocess.run(["javac", "-cp", cp, "Problem.java"], cwd=d, capture_output=True, timeout=60)
            if c.returncode: return "compile_error"
            r = subprocess.run(["java", "-ea", "-cp", f".:{cp}", "Problem"], cwd=d, capture_output=True, timeout=15)
        return "pass" if r.returncode == 0 else "fail"
    except subprocess.TimeoutExpired: return "timeout"
    finally: shutil.rmtree(d, ignore_errors=True)

res = dict(ckpt=ck, hf=HF, scores={}, detail={}); t0 = time.time(); pool = cf.ThreadPoolExecutor(16)
for b in BENCH:
    for lang in LANGS:
        P = [json.loads(l) for l in open(f"{D}/{b}-{lang}.jsonl")][: LIMIT or None]
        comps = [None] * len(P); order = sorted(range(len(P)), key=lambda i: len(P[i]["prompt"]))
        for s in range(0, len(order), BS):
            idx = order[s:s + BS]; seqs = [BOS + enc(P[i]["prompt"]) for i in idx]; L = max(map(len, seqs))
            ids = torch.tensor([[PAD] * (L - len(x)) + x for x in seqs], device="cuda")
            am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in seqs], device="cuda")
            with torch.no_grad():
                o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=MAXNEW, do_sample=False, eos_token_id=EOS, pad_token_id=PAD)
            for k, i in enumerate(idx): comps[i] = cut(dec(o[k, L:].tolist()), P[i]["stop_tokens"])
        futs = [pool.submit(run, lang, P[i]["prompt"] + comps[i] + "\n" + P[i]["tests"]) for i in range(len(P))]
        st = [f.result() for f in futs]; key = f"{b}-{lang}"
        res["scores"][key] = round(100 * st.count("pass") / len(st), 2)
        res["detail"][key] = dict(n=len(st), **{x: st.count(x) for x in set(st)}, examples=[dict(name=P[i]["name"], status=st[i], completion=comps[i][:600]) for i in range(min(4, len(P)))])
        print(key, res["scores"][key], {x: st.count(x) for x in set(st)}, f"{time.time() - t0:.0f}s", flush=True)
res["seconds"] = round(time.time() - t0); json.dump(res, open(out, "w"), indent=1); print("MULTIPLE_DONE", res["scores"], flush=True)
