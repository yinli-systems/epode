#!/usr/bin/env python3
"""ref_bpb.py CKPT CFG MATH_ITEMS EPODECODE_DATA_DIR OUT_JSON.
Reference-answer BPB: bits per byte of a known-good answer given its prompt, the plan's layer-1 metric (continuous, moves at
every checkpoint, no output format needed; lower = the model finds the correct answer more natural).
  math_answer    Epode Capability Bench v1 anchor (1,200 problems): " The answer is <gold>." after the 3-shot Problem:/Solution: prompt
  math_solution  same prompts: the bench's worked reference solution
  epodecode      our EpodeCode v1 (400 decontaminated HumanEval-format problems): canonical function body given signature+docstring
The bench's own CODE references are not used: they are generator code (one function per family with numbered variant tables),
whose tokens are not predictable from the task text. Reported overall and per level; bytes-weighted. bf16, the eval's HF port.
"""
import json, math, sys, time, glob, os, collections, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
ck, cfg, math_items, ec_dir, out = sys.argv[1:6]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"); m = build(ck, cfg)
EOT = 0; MAXLEN = 4096; TOKBUDGET = int(os.environ.get("REFBPB_TOKENS", "24576"))
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
rows = [json.loads(l) for l in open(math_items)]
for f in sorted(glob.glob(f"{ec_dir}/*.jsonl")):
    lvl = os.path.basename(f).split(".")[0]
    for l in open(f):
        r = json.loads(l); rows.append(dict(id=r["task_id"], set="epodecode", level=lvl, ctx=r["prompt"], tgt=r["canonical_solution"]))
pairs = []
for r in rows:
    c, t = [EOT] + enc(r["ctx"]), enc(r["tgt"])
    if len(c) + len(t) > MAXLEN:
        c = [EOT] + c[-(MAXLEN - len(t) - 1):]  # keep the end of the prompt (the task itself), drop leading few-shot text
    pairs.append((c, t, len(r["tgt"].encode("utf-8"))))

@torch.no_grad()
def logprobs(pairs):
    res = [0.0] * len(pairs); order = sorted(range(len(pairs)), key=lambda i: -(len(pairs[i][0]) + len(pairs[i][1]))); b = 0
    while b < len(order):
        L = len(pairs[order[b]][0]) + len(pairs[order[b]][1]); bs = max(1, TOKBUDGET // L); idx = order[b:b + bs]; b += bs
        seqs = [pairs[i][0] + pairs[i][1] for i in idx]; L = max(len(s) for s in seqs)
        ids = torch.tensor([s + [0] * (L - len(s)) for s in seqs], device="cuda")
        am = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device="cuda")
        logits = m(input_ids=ids, attention_mask=am).logits
        for j, i in enumerate(idx):
            c, t, _ = pairs[i]; pos = torch.arange(len(c) - 1, len(c) + len(t) - 1, device="cuda")
            lp = torch.log_softmax(logits[j, pos].float(), dim=-1)
            res[i] = lp.gather(1, torch.tensor(t, device="cuda")[:, None]).sum().item()
        del logits
    return res

t0 = time.time(); lp = logprobs(pairs)
acc = collections.defaultdict(lambda: [0.0, 0]); per_item = []
for r, (c, t, nb), v in zip(rows, pairs, lp):
    for key in (r["set"], f"{r['set']}/L{r['level']}"):
        acc[key][0] += v; acc[key][1] += nb
    per_item.append(dict(id=r["id"], set=r["set"], level=r["level"], lp=round(v, 4), bytes=nb))
bpb = {k: round(-s / math.log(2) / n, 4) for k, (s, n) in sorted(acc.items())}
R = dict(ckpt=ck, version="ref_bpb_v1", bpb=bpb, n={k: sum(1 for r in rows if r["set"] == k) for k in ("math_answer", "math_solution", "epodecode")},
         seconds=round(time.time() - t0), items=per_item)
json.dump(R, open(out, "w"), indent=1)
print("REFBPB", json.dumps({k: v for k, v in bpb.items() if "/" not in k} | {"seconds": R["seconds"]}), flush=True)
print("REFBPB_LEVELS", json.dumps({k: v for k, v in bpb.items() if "/" in k}), flush=True)
