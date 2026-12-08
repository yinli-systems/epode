#!/usr/bin/env python3
"""math_probe.py CKPT OUT_JSON.

Format-free math measurements on one checkpoint (nothing downloaded: GSM8K test is already cached; arithmetic is generated with a fixed seed):
  A arithmetic, 500 items (add 2/3-digit, sub 2-digit, mul 2x1 and 2x2, 100 each)
     A1 likelihood choice: "37 + 48 =" scored against the right result and 3 near misses (+-1, +-10, digit slip); argmax of the summed
        log-prob of " <number>" -> accuracy (chance 25%). No output format involved.
     A2 free answer: greedy 10 tokens after "37 + 48 =" (plain text) and after the chat prompt "What is 37 + 48?"; correct if the FIRST
        number in the output equals the result (anything around it is ignored).
  B GSM8K test, 1319 problems
     B1 answer choice: "Question: ...\nAnswer:" scored against " <gold>" and 3 distractors taken from the numbers of the problem and the
        intermediate results of the reference solution (plausible wrong answers); accuracy, chance 25%.
     B2 solution BPB: bits per byte of the reference solution (calculator <<..>> marks removed, "#### X" -> "The answer is X.") given the
        question. Continuous, lower = the model finds correct reasoning more natural. Moves at every checkpoint.
     B3 free answer, 0-shot chat: the question in the training chat format, greedy up to 320 tokens, correct if the LAST number in the reply
        equals the gold answer (no "The answer is" or few-shot format required). First 400 problems.
Greedy decoding, bf16, the same HF port as every other eval (flag_eval_build.build)."""
import json, math, random, re, sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
ck, out = sys.argv[1], sys.argv[2]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"); m = build(ck, "/opt/flag_eval/full_C.json")
EOT, USER, ASSIST, END = 0, 4, 5, 9
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
def num(s):
    try: return float(s.replace(",", "").rstrip("."))
    except ValueError: return None

@torch.no_grad()
def seq_logprob(pairs, bs=24):
    """pairs: list of (context_ids, target_ids) -> list of summed log-prob of target given context (right padding)."""
    res = [0.0] * len(pairs); order = sorted(range(len(pairs)), key=lambda i: -(len(pairs[i][0]) + len(pairs[i][1])))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; seqs = [pairs[i][0] + pairs[i][1] for i in idx]; L = max(len(s) for s in seqs)
        ids = torch.tensor([s + [0] * (L - len(s)) for s in seqs], device="cuda")
        am = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device="cuda")
        logits = m(input_ids=ids, attention_mask=am).logits
        for j, i in enumerate(idx):
            c, t = pairs[i]; pos = torch.arange(len(c) - 1, len(c) + len(t) - 1, device="cuda")
            lp = torch.log_softmax(logits[j, pos].float(), dim=-1)
            res[i] = lp.gather(1, torch.tensor(t, device="cuda")[:, None]).sum().item()
        del logits
    return res

@torch.no_grad()
def gen(prompts, n_new, bs=48):
    outs = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; P = [prompts[i] for i in idx]; L = max(len(x) for x in P)
        ids = torch.tensor([[0] * (L - len(x)) + x for x in P], device="cuda")
        am = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in P], device="cuda")
        o = m.generate(input_ids=ids, attention_mask=am, max_new_tokens=n_new, do_sample=False, eos_token_id=[EOT, END], pad_token_id=0)
        for j, i in enumerate(idx):
            g = o[j, L:].tolist(); g = g[:next((k for k, t in enumerate(g) if t in (EOT, END)), len(g))]; outs[i] = tok.decode(g)
    return outs

t0 = time.time(); R = {"ckpt": ck}
# ---------------- A arithmetic ----------------
rng = random.Random(20261203); A = []
for kind in ("add2", "add3", "sub2", "mul2x1", "mul2x2"):
    for _ in range(100):
        if kind == "add2": a, b = rng.randint(10, 99), rng.randint(10, 99); op, r = "+", a + b
        elif kind == "add3": a, b = rng.randint(100, 999), rng.randint(100, 999); op, r = "+", a + b
        elif kind == "sub2": a = rng.randint(30, 99); b = rng.randint(10, a - 1); op, r = "-", a - b
        elif kind == "mul2x1": a, b = rng.randint(11, 99), rng.randint(2, 9); op, r = "*", a * b
        else: a, b = rng.randint(11, 99), rng.randint(11, 99); op, r = "*", a * b
        s = str(r); slip = int(s[:-2] + s[-1] + s[-2]) if len(s) >= 2 and s[-1] != s[-2] else r + 2
        d = [x for x in dict.fromkeys([r + 1, r - 1, r + 10, r - 10, slip, r + 2]) if x != r and x >= 0][:3]
        A.append(dict(kind=kind, a=a, b=b, op=op, r=r, d=d))
opname = {"+": "+", "-": "-", "*": "×"}
pairs, owner = [], []
for i, x in enumerate(A):
    c = [EOT] + enc(f"{x['a']} {opname[x['op']]} {x['b']} =")
    for v in [x["r"]] + x["d"]: pairs.append((c, enc(f" {v}"))); owner.append(i)
lp = seq_logprob(pairs, bs=64); sc = {}
for k, i in enumerate(owner): sc.setdefault(i, []).append(lp[k])
for i, x in enumerate(A): x["choice_ok"] = int(max(range(len(sc[i])), key=lambda j: sc[i][j]) == 0)
plain = gen([[EOT] + enc(f"{x['a']} {opname[x['op']]} {x['b']} =") for x in A], 10, bs=100)
chat = gen([[EOT, USER] + enc(f"\nWhat is {x['a']} {opname[x['op']]} {x['b']}?") + [ASSIST] for x in A], 24, bs=100)
for x, p, c in zip(A, plain, chat):
    f = NUM.findall(p); x["plain_out"] = p.strip()[:40]; x["plain_ok"] = int(bool(f) and num(f[0]) == x["r"])
    f = NUM.findall(c); x["chat_out"] = c.strip()[:80]   # v2: models often restate "37 + 48 = 85": judge the number after "=" or the last one
    after_eq = [num(v) for v in re.findall(r"=\s*(-?\d[\d,]*(?:\.\d+)?)", c)]
    x["chat_ok"] = int(bool(f) and (num(f[-1]) == x["r"] or (bool(after_eq) and after_eq[0] == x["r"])))
R["arith"] = {k: dict(choice=round(100 * sum(x["choice_ok"] for x in A if x["kind"] == k) / 100, 1),
                      plain=round(100 * sum(x["plain_ok"] for x in A if x["kind"] == k) / 100, 1),
                      chat=round(100 * sum(x["chat_ok"] for x in A if x["kind"] == k) / 100, 1)) for k in ("add2", "add3", "sub2", "mul2x1", "mul2x2")}
R["arith"]["all"] = {key: round(sum(v[key] for v in R["arith"].values()) / 5, 1) for key in ("choice", "plain", "chat")}
print("ARITH", json.dumps(R["arith"]), round(time.time() - t0), "s", flush=True)
# ---------------- B GSM8K ----------------
import datasets
G = datasets.load_dataset("openai/gsm8k", "main", split="test", cache_dir="/opt/hf_eval/datasets")
rng = random.Random(7); pairs, owner, B2 = [], [], []
for i, ex in enumerate(G):
    gold = num(ex["answer"].split("####")[-1].strip()); q = ex["question"].strip()
    sol = re.sub(r"<<[^>]*>>", "", ex["answer"].split("####")[0]).strip() + f"\nThe answer is {ex['answer'].split('####')[-1].strip()}."
    # v2: no distractor may appear in the question (base models prefer copying numbers from the context, which made chance-level 25%
    # look like 10%): intermediate results of the reference solution that are not in the question, then near misses of the gold answer
    inq = {num(v) for v in NUM.findall(q)}
    inter = [num(v) for v in re.findall(r"<<[^=]*=([^>]*)>>", ex["answer"])]
    cand = [v for v in dict.fromkeys(v for v in inter if v is not None) if v != gold and v not in inq]; rng.shuffle(cand)
    for extra in (gold + 1, abs(gold - 1), gold + 10, gold * 2, gold + 2):
        if len(cand) >= 3: break
        if extra != gold and extra not in cand and extra not in inq: cand.append(extra)
    fmt = lambda v: str(int(v)) if float(v).is_integer() else str(v)
    c = [EOT] + enc(f"Question: {q}\nAnswer:")
    for v in [gold] + cand[:3]: pairs.append((c, enc(f" {fmt(v)}"))); owner.append(i)
    B2.append((c, enc(" " + sol), len(sol.encode("utf-8")) + 1))
lp = seq_logprob(pairs, bs=48); sc = {}
for k, i in enumerate(owner): sc.setdefault(i, []).append(lp[k])
b1 = [int(max(range(len(v)), key=lambda j: v[j]) == 0) for i, v in sorted(sc.items())]
R["gsm8k_choice"] = round(100 * sum(b1) / len(b1), 2)
lp2 = seq_logprob([(c, t) for c, t, n in B2], bs=16)
R["gsm8k_solution_bpb"] = round(-sum(lp2) / math.log(2) / sum(n for c, t, n in B2), 4)
print("GSM8K choice", R["gsm8k_choice"], "solution_bpb", R["gsm8k_solution_bpb"], round(time.time() - t0), "s", flush=True)
sub = list(G)[:400]
replies = gen([[EOT, USER] + enc("\n" + ex["question"].strip()) + [ASSIST] for ex in sub], 320, bs=50)
ok, ex_out = [], []
for ex, rep in zip(sub, replies):
    gold = num(ex["answer"].split("####")[-1].strip()); f = NUM.findall(rep); good = int(bool(f) and num(f[-1]) == gold); ok.append(good)
    if len(ex_out) < 12: ex_out.append(dict(q=ex["question"][:200], gold=gold, reply=rep.strip()[:500], ok=good))
R["gsm8k_free_chat0"] = round(100 * sum(ok) / len(ok), 2); R["gsm8k_free_examples"] = ex_out
R["arith_examples"] = [dict(q=f"{x['a']} {opname[x['op']]} {x['b']}", r=x["r"], plain=x["plain_out"], chat=x["chat_out"]) for x in A[::50]]
R["arith_all"] = [dict(kind=x["kind"], q=f"{x['a']} {opname[x['op']]} {x['b']}", r=x["r"], plain=x["plain_out"], chat=x["chat_out"]) for x in A]; R["version"] = "v2"
R["seconds"] = round(time.time() - t0)
json.dump(R, open(out, "w"), ensure_ascii=False, indent=1)
print("MATHPROBE", json.dumps({k: R[k] for k in ("arith", "gsm8k_choice", "gsm8k_solution_bpb", "gsm8k_free_chat0", "seconds")}), flush=True)
