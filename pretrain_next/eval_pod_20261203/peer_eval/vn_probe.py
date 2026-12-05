#!/usr/bin/env python3
"""vn_probe.py MODE MODEL_DIR [IMPL]  (peer-eval pod; 2026-12-05 19:50 Dubai
Can a model that vLLM 0.34 could not run be served by vLLM nightly (native path, or IMPL=transformers = vLLM's
Transformers backend), and are its numbers right? Scores three short texts (en prose, code, zh) and prints the mean log-prob per token.
MODE vllm: vLLM prompt log-probs (enforce_eager, small memory share). MODE hf: Hugging Face transformers forward pass (the reference).
Same tokenizer and token ids in both modes, so the two numbers must agree to ~0.02 nats/token if the vLLM path is correct."""
import json, math, os, sys, time

mode, path = sys.argv[1], sys.argv[2]
impl = sys.argv[3] if len(sys.argv) > 3 else "auto"
TEXT = ["The capital of France is Paris. It is known for the Eiffel Tower, the Louvre museum and its many cafes along the river Seine.",
        "def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n    return a + b\n\n\nprint(add(2, 3))\n",
        "北京是中国的首都，也是一座历史悠久的文化名城，拥有故宫、天坛和颐和园等许多名胜古迹。"]
t0 = time.time()
if mode == "vllm":
    from vllm import LLM, SamplingParams, TokensPrompt
    kw = dict(model=path, trust_remote_code=True, dtype="bfloat16", max_model_len=2048, enforce_eager=True,
              gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.16")), model_impl=impl)
    kw.update(json.loads(os.environ.get("VLLM_EXTRA", "{}")))
    llm = LLM(**kw); tok = llm.get_tokenizer()
    ids = [tok.encode(t) for t in TEXT]
    outs = llm.generate([TokensPrompt(prompt_token_ids=i) for i in ids], SamplingParams(max_tokens=8, temperature=0, prompt_logprobs=0))
    res = []
    for i, o in zip(ids, outs):
        lp = [o.prompt_logprobs[j][i[j]].logprob for j in range(1, len(i))]
        res.append(round(sum(lp) / len(lp), 4))
    print("PROBE", json.dumps(dict(mode=mode, impl=impl, mean_logprob=res, gen=[o.outputs[0].text for o in outs], seconds=round(time.time() - t0))), flush=True)
else:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
    res = []
    for t in TEXT:
        i = tok.encode(t); x = torch.tensor([i], device="cuda")
        with torch.no_grad():
            lp = torch.log_softmax(m(x).logits.float()[0], -1)
        v = [lp[j - 1, i[j]].item() for j in range(1, len(i))]
        res.append(round(sum(v) / len(v), 4))
    print("PROBE", json.dumps(dict(mode=mode, mean_logprob=res, seconds=round(time.time() - t0))), flush=True)
