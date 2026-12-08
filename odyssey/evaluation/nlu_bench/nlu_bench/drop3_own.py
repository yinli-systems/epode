#!/usr/bin/env python3
"""Own 3-shot DROP harness (2026-12-02). lm-eval's drop task in this env renders few-shot targets as the dict KEYS of `answer`
('number,date,spans,worker_id,hit_id') and has no 'Answer:' cue, so its scores are invalid. Here: standard
'Passage/Question/Answer' prompt, 3 fixed train shots, greedy, stop at newline, max 32 new tokens; scoring = lm-eval's own
drop utils (process_docs + process_results: official EM/F1 over all gold answers).
usage: drop3_own.py NAME MODEL_DIR OUT_JSON [--n 500] [--show 5]"""
import sys, json, argparse, torch, datasets
torch.backends.cuda.enable_cudnn_sdp(False)   # no cuDNN SDPA engine for these shapes on B300 in this torch build
from transformers import AutoModelForCausalLM, AutoTokenizer
from lm_eval.tasks.drop import utils as U
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=500); ap.add_argument("--show", type=int, default=0); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--attn", default=None)
a = ap.parse_args()
val = U.process_docs(datasets.load_dataset("EleutherAI/drop", split="validation")).select(range(a.n))
tr = U.process_docs(datasets.load_dataset("EleutherAI/drop", split="train"))
shots = []
for d in tr:                                               # first 3 short single-answer train docs (deterministic)
    g = d["answers"][0] if d["answers"] else None
    if g and len(d["passage"]) < 1500 and len(g) == 1 and len(g[0]) < 30: shots.append((d["passage"].strip(), d["question"], g[0]))
    if len(shots) == 3: break
head = "".join(f"Passage: {p}\nQuestion: {q}\nAnswer: {ans}\n\n" for p, q, ans in shots)
prompts = [head + f"Passage: {d['passage'].strip()}\nQuestion: {d['question']}\nAnswer:" for d in val]
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
kw = dict(attn_implementation=a.attn) if a.attn else {}
m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, trust_remote_code=True, **kw).cuda().eval()
preds = []
for i in range(0, len(prompts), a.batch):
    enc = tok(prompts[i:i + a.batch], return_tensors="pt", padding=True, add_special_tokens=True)   # BOS as each tokenizer defines it
    enc.pop("token_type_ids", None); enc = enc.to("cuda")
    with torch.no_grad():
        y = m.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
    for j in range(y.shape[0]):
        t = tok.decode(y[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        preds.append(t.split("\n")[0].strip())
ems, f1s, rows = [], [], []
for d, p in zip(val, preds):
    r = U.process_results(d, [p]); ems.append(r["em"]); f1s.append(r["f1"]); rows.append(dict(q=d["question"], pred=p, gold=d["answers"][:2], em=r["em"], f1=r["f1"]))
res = dict(name=a.name, n=len(val), em=round(100 * sum(ems) / len(ems), 2), f1=round(100 * sum(f1s) / len(f1s), 2), shots=[s[1] + " -> " + s[2] for s in shots])
json.dump(dict(**res, samples=rows), open(a.out, "w"), indent=1, ensure_ascii=False)
for r in rows[:a.show]: print("SAMPLE", json.dumps(r, ensure_ascii=False)[:220])
print("DROP3", json.dumps(res))
