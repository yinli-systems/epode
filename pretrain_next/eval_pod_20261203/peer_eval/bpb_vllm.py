#!/usr/bin/env python3
"""bpb_vllm.py NAME MODEL_DIR OUT_JSON.
The eval pod's BPB measurements for any Hugging Face model, through vLLM prompt log-probs, with the same documents and protocols:
  paloma_val_v1, main_v2   suite_bpb.py: doc = <start> + text, at most 2048 tokens, bytes of the scored text; slice BPB byte-weighted;
                           Paloma headline = equal-weight mean of slices, main_v2 = mean over groups of the mean slice BPB
  fresh_bpb_v1             fresh_bpb.py: doc = <start> + text, at most 4096 tokens; per domain, macro and byte-weighted mean
  ref_bpb_v1               ref_bpb.py: math answer / worked solution after the 3-shot prompt, EpodeCode canonical bodies after the prompt
<start> is the model's BOS token, or its EOS token when it has no BOS (the document separator it was trained with); the flagship
uses <|eot|> in the same role. BPB does not depend on the tokenizer, so the numbers compare with the flagship's directly.
Only continuation rows are scored for ref_bpb (prompt_logprob_start + prefix cache), every text row for documents."""
import collections, glob, json, math, os, sys, time
from vllm import LLM, SamplingParams, TokensPrompt
name, path, out = sys.argv[1:4]
t0 = time.time()
import fcntl   # 12-05: one vLLM start-up at a time on this GPU (memory profiling fails when another engine starts or exits meanwhile)
_lk = open("/opt/peer_eval/startup.lock", "w"); fcntl.flock(_lk, fcntl.LOCK_EX)
llm = LLM(model=path, dtype="bfloat16", trust_remote_code=True, max_model_len=4096, seed=1234, enable_prefix_caching=True,
          gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.18")), moe_backend="triton", max_num_seqs=256,
          max_num_batched_tokens=16384)
tok = llm.get_tokenizer()
START = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
enc = lambda s: tok.encode(s, add_special_tokens=False)
dec = lambda ids: tok.decode(ids)
nbytes = lambda s: len(s.encode("utf-8"))
fcntl.flock(_lk, fcntl.LOCK_UN)
print("LOADED", name, round(time.time() - t0), "s start token", START, flush=True)
reqs = []   # (key, ids, first scored position, bytes)
LIM = int(os.environ.get("BPB_LIMIT", "0"))   # smoke tests: first LIM lines of every file
lines = lambda f: (l for i, l in enumerate(open(f)) if not LIM or i < LIM)
# ---- suites ----
V = "/opt/pretrain_next/evalsci/valsuite"
for suite in ("paloma_val_v1", "main_v2"):
    for f in sorted(glob.glob(f"{V}/{suite}/lm/*.jsonl")):
        sl = os.path.basename(f)[:-6].split(".")[0]
        for line in lines(f):
            r = json.loads(line); ids = [START] + enc(r["text"])
            if len(ids) > 2048:
                ids = ids[:2048]; nb = nbytes(dec(ids[1:]))
            else:
                nb = nbytes(r["text"])
            reqs.append((("suite", suite, sl), ids, 1, nb))
# ---- fresh ----
for f in sorted(glob.glob("/opt/flag_eval/fresh_bpb_v1/*.jsonl")):
    for line in lines(f):
        r = json.loads(line); ids = [START] + enc(r["text"])[:4094]   # 4095 rows + the 1 generated token vLLM requires = 4096 (flagship: 4096 rows)
        keys = [r["domain"]] + ([f"code_{r['lang']}"] if r.get("lang") else [])
        reqs.append((("fresh", tuple(keys)), ids, 1, nbytes(dec(ids[1:]))))
# ---- reference answers ----
for line in lines("/opt/flag_eval/ref_bpb_v1/items_math.jsonl"):
    r = json.loads(line); c = [START] + enc(r["ctx"]); t = enc(r["tgt"])
    if len(c) + len(t) > 4095: c = [START] + c[-(4095 - len(t) - 1):]
    reqs.append((("ref", r["set"], str(r["level"])), c + t, len(c), nbytes(r["tgt"])))
for f in sorted(glob.glob("/opt/flag_eval/tasks_epodecode/data/*.jsonl")):
    lvl = os.path.basename(f).split(".")[0]
    for line in lines(f):
        r = json.loads(line); c = [START] + enc(r["prompt"]); t = enc(r["canonical_solution"])
        if len(c) + len(t) > 4095: c = [START] + c[-(4095 - len(t) - 1):]
        reqs.append((("ref", "epodecode", lvl), c + t, len(c), nbytes(r["canonical_solution"])))
print("REQUESTS", len(reqs), flush=True)
sps = [SamplingParams(temperature=0, prompt_logprobs=1, max_tokens=1, detokenize=False, flat_logprobs=True,
                      prompt_logprob_start=p - 1, skip_reading_prefix_cache=(p == 1)) for _, _, p, _ in reqs]
outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, ids, _, _ in reqs], sampling_params=sps, use_tqdm=True)
acc = collections.defaultdict(lambda: [0.0, 0, 0])
for (key, ids, p, nb), o in zip(reqs, outs):
    fl = o.prompt_logprobs; lp = 0.0
    for j in range(p, len(ids)):
        a, b = fl.start_indices[j], fl.end_indices[j]
        tid = fl.token_ids[a:b]
        lp += fl.logprobs[a + tid.index(ids[j])]
    ks = [key] if key[0] != "fresh" else [("fresh", k) for k in key[1]]
    for k in ks:
        acc[k][0] += lp; acc[k][1] += nb; acc[k][2] += 1
bpb = lambda k: round(-acc[k][0] / math.log(2) / acc[k][1], 4)
R = dict(model=name, path=path, start_token=START, seconds=round(time.time() - t0))
for suite in ("paloma_val_v1", "main_v2"):
    sl = {k[2]: bpb(k) for k in acc if k[0] == "suite" and k[1] == suite}
    D = dict(slices=sl)
    man = json.load(open(f"{V}/{suite}/manifest.json"))
    if man.get("groups"):
        g = {gk: sum(sl[s] for s in ss) / len(ss) for gk, ss in man["groups"].items()}
        D["groups"] = {gk: round(v, 4) for gk, v in g.items()}; D["headline"] = round(sum(g.values()) / len(g), 4)
    else:
        D["headline"] = round(sum(sl.values()) / len(sl), 4)
    R[suite] = D
dom = {k[1]: bpb(k) for k in acc if k[0] == "fresh"}
main = [k for k in dom if not k.startswith("code_") or k == "code_new"]
R["fresh"] = dict(bpb=dom, macro=round(sum(dom[k] for k in main) / len(main), 4),
                  byte_weighted=round(-sum(acc[("fresh", k)][0] for k in main) / math.log(2) / sum(acc[("fresh", k)][1] for k in main), 4))
ref = {}
for s in ("math_answer", "math_solution", "epodecode"):
    ks = [k for k in acc if k[0] == "ref" and k[1] == s]
    ref[s] = round(-sum(acc[k][0] for k in ks) / math.log(2) / sum(acc[k][1] for k in ks), 4)
    for k in ks: ref[f"{s}/L{k[2]}"] = bpb(k)
R["ref_bpb"] = ref
R["seconds"] = round(time.time() - t0)
json.dump(R, open(out, "w"), indent=1)
print("BPBVLLM", json.dumps(dict(paloma=R["paloma_val_v1"]["headline"], main_v2=R["main_v2"]["headline"], main_v2_groups=R["main_v2"]["groups"],
                                 fresh_macro=R["fresh"]["macro"], ref={k: v for k, v in ref.items() if "/" not in k}, seconds=R["seconds"])), flush=True)
