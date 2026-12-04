#!/usr/bin/env python3
"""test_np2_real.py CKPT CFG OUT_JSON (eval pod, A40; 2026-12-04): the real flagship checkpoint on real text, torch path vs the
np2 Triton fast path of the SAME loaded model (module globals switched, so the weights are identical):
  1 prefill: 30 frozen fresh_bpb_v1 documents (6 per domain, <= 2048 tokens, batch 1): BPB of each path, mean KL(torch || fast),
    top-1 agreement, and GPU time per path
  2 batched prefill with left padding: 8 documents cut to 300..1500 tokens, padded batch -> same comparisons on the real tokens
  3 greedy generation: 16 prompts (first 160 tokens of documents, 4 left-padded shorter), 64 new tokens, batch 16: token agreement,
    identical rows, time per path
The fast path = MOE_FUSED, FUSED_STEP, FUSED_PREFILL, FAST_GEN, MOE_TGROUPED on (MOE_GROUPED off: no torch._grouped_mm on sm_86).
Prints NP2REAL {...}."""
import glob, json, math, os, sys, time, torch
os.environ.setdefault("EPODE_MODEL_DIR", "/opt/flag_eval/model_np2")
sys.path.insert(0, "/opt/flag_eval")
from flag_eval_build import build
import modeling_epode as M
from tokenizers import Tokenizer
assert M.__file__.startswith(os.environ["EPODE_MODEL_DIR"]), M.__file__
ck, cfg, out = sys.argv[1:4]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"); m = build(ck, cfg)
FLAGS = ("MOE_FUSED", "FUSED_STEP", "FUSED_PREFILL", "FAST_GEN", "MOE_TGROUPED")
def setp(fast):
    for f in FLAGS: setattr(M, f, bool(fast))
    M.MOE_GROUPED = False
docs = []
for p in sorted(glob.glob("/opt/flag_eval/fresh_bpb_v1/*.jsonl")):
    rows = [json.loads(l) for l in open(p)][:6]
    docs += [[0] + tok.encode(r["text"], add_special_tokens=False).ids[:2047] for r in rows]
def run(fn):
    torch.cuda.synchronize(); t = time.time(); r = fn(); torch.cuda.synchronize(); return r, time.time() - t
R = {}
# 1 prefill, batch 1
acc = {False: [0.0, 0], True: [0.0, 0]}; kl = []; top = []; tm = {False: 0.0, True: 0.0}
for ids in docs:
    x = torch.tensor([ids], device="cuda"); lg = {}
    for fast in (False, True):
        setp(fast)
        with torch.no_grad():
            l, dt = run(lambda: m(x).logits.float()[0])
        tm[fast] += dt; lg[fast] = l
        acc[fast][0] += torch.nn.functional.cross_entropy(l[:-1], x[0, 1:], reduction="sum").item(); acc[fast][1] += len(ids) - 1
    pa, pb = torch.log_softmax(lg[False], -1), torch.log_softmax(lg[True], -1)
    kl.append((pa.exp() * (pa - pb)).sum(-1).mean().item()); top.append((lg[False].argmax(-1) == lg[True].argmax(-1)).float().mean().item())
R["prefill_nll_per_tok"] = {("fast" if k else "torch"): round(v[0] / v[1], 5) for k, v in acc.items()}
R["prefill_kl"] = float(f"{sum(kl) / len(kl):.2e}"); R["prefill_top1"] = round(sum(top) / len(top), 4)
R["prefill_seconds"] = {"torch": round(tm[False], 2), "fast": round(tm[True], 2)}
# 2 batched + left padding
L = [300, 500, 700, 900, 1100, 1300, 1500, 1500]; sel = [d for d in docs if len(d) >= 1500][:8]
T = max(L); ids = torch.zeros(8, T, dtype=torch.long, device="cuda"); am = torch.zeros_like(ids)
for i, (d, n) in enumerate(zip(sel, L)):
    ids[i, T - n:] = torch.tensor(d[:n]); am[i, T - n:] = 1
lg = {}
for fast in (False, True):
    setp(fast)
    with torch.no_grad():
        lg[fast], dt = run(lambda: m(input_ids=ids, attention_mask=am).logits.float())
    R[f"batch_seconds_{'fast' if fast else 'torch'}"] = round(dt, 3)
v = am.bool(); A, B = lg[False][v], lg[True][v]; del lg; kls, tops = [], []
for i in range(0, A.size(0), 512):                 # chunked: the full (rows x 65536) softmax pair does not fit next to the model on an A40
    pa, pb = torch.log_softmax(A[i:i + 512], -1), torch.log_softmax(B[i:i + 512], -1)
    kls.append((pa.exp() * (pa - pb)).sum(-1)); tops.append(A[i:i + 512].argmax(-1) == B[i:i + 512].argmax(-1)); del pa, pb
R["batch_kl"] = float(f"{torch.cat(kls).mean().item():.2e}"); R["batch_top1"] = round(torch.cat(tops).float().mean().item(), 4)
del A, B; torch.cuda.empty_cache()
# 3 greedy generation, batch 16
P = 160; pr = torch.zeros(16, P, dtype=torch.long, device="cuda"); pm = torch.zeros_like(pr)
print("PARTIAL", json.dumps(R), flush=True)
long_docs = [d for d in docs if len(d) >= P][:16]
for i, d in enumerate(long_docs):
    n = P if i % 4 else 100
    pr[i, P - n:] = torch.tensor(d[:n]); pm[i, P - n:] = 1
gen = {}
for fast in (False, True):
    setp(fast)
    with torch.no_grad():
        m.generate(input_ids=pr[:2], attention_mask=pm[:2], max_new_tokens=4, do_sample=False, pad_token_id=0)   # warm-up / graph capture
        g, dt = run(lambda: m.generate(input_ids=pr, attention_mask=pm, max_new_tokens=64, do_sample=False, pad_token_id=0)[:, P:])
    gen[fast] = g; R[f"gen_seconds_{'fast' if fast else 'torch'}"] = round(dt, 2)
R["gen_token_agree"] = round((gen[False] == gen[True]).float().mean().item(), 4)
R["gen_rows_identical"] = f"{int((gen[False] == gen[True]).all(-1).sum().item())}/16"
R["gen_first_diverge"] = [int((gen[False][i] != gen[True][i]).nonzero()[0].item()) if (gen[False][i] != gen[True][i]).any() else 64 for i in range(16)]
R["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
json.dump(R, open(out, "w"), indent=1); print("NP2REAL", json.dumps(R), flush=True)
