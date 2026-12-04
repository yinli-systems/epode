#!/usr/bin/env python3
"""diag_router.py CKPT OUT_JSON.

Why: the flagship log shows router imbalance growing since step 2000 in the first MoE layers only (router_cv 0.15 -> 1.4, busiest expert up to
14.6x the mean load, no dead experts). Routing (modeling_epode.MoE): scores = sigmoid(router @ x) in fp32, experts = top-2 of (scores + bias),
weights = renormalised scores; the balancing bias moves by +-3e-3 per step (sign of mean load - load), aux loss alpha 1e-4.
What this measures on one checkpoint, on ~200K tokens of English / Chinese / code / math text from the cached eval sets (no download):
  per MoE layer: load per expert (top-2 slots, normalised to mean 1): max, min, CV, experts > 3x mean; bias spread; hot-expert score stats
  for the 4 most imbalanced layers: the hot experts' load per domain, the tokens they take most often (count and share of that token's
  occurrences), token classes (whitespace/newline, punctuation, digits, CJK, latin word pieces, code symbols), and how far the bias would
  have to move to bring the hot expert to the mean (score margin of its tokens over their 3rd-best expert)."""
import collections, json, re, sys, time, unicodedata, torch, torch.nn.functional as F
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
import datasets
ck, out = sys.argv[1], sys.argv[2]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"); m = build(ck, "/opt/flag_eval/full_C.json")
cfg = json.load(open("/opt/flag_eval/full_C.json")); E, K = cfg["n_exp"], cfg["top_k"]
C = "/opt/hf_eval/datasets"
def take(name, conf, split, fn, n):
    try:
        ds = datasets.load_dataset(name, conf, split=split, cache_dir=C) if conf else datasets.load_dataset(name, split=split, cache_dir=C)
        return [fn(x) for x in ds.select(range(min(n, len(ds))))]
    except Exception as e:
        print("skip", name, conf, repr(e)[:120], flush=True); return []
texts = {
 "en": take("Rowan/hellaswag", None, "validation", lambda x: x["ctx"] + " " + x["endings"][int(x["label"])], 1200)
       + take("allenai/sciq", None, "test", lambda x: x["support"] + " " + x["question"] + " " + x["correct_answer"], 600),
 "zh": take("haonan-li/cmmlu", "chinese_history", "test", lambda x: x["Question"] + x["A"] + x["B"] + x["C"] + x["D"], 400)
       + take("haonan-li/cmmlu", "chinese_literature", "test", lambda x: x["Question"] + x["A"] + x["B"] + x["C"] + x["D"], 400)
       + take("haonan-li/cmmlu", "high_school_biology", "test", lambda x: x["Question"] + x["A"] + x["B"] + x["C"] + x["D"], 400),
 "code": take("openai/openai_humaneval", None, "test", lambda x: x["prompt"] + x["canonical_solution"], 164)
       + take("google-research-datasets/mbpp", "full", "test", lambda x: x["text"] + "\n" + x["code"], 500),
 "math": take("openai/gsm8k", "main", "test", lambda x: x["question"] + "\n" + re.sub(r"<<[^>]*>>", "", x["answer"]), 1319),
}
print({k: len(v) for k, v in texts.items()}, flush=True)
moes = [(n, mod) for n, mod in m.named_modules() if mod.__class__.__name__ == "MoE"]   # (module name, module), in layer order
print("moe layers", len(moes), flush=True)
L = len(moes)
load = torch.zeros(L, E, dtype=torch.float64); load_dom = {d: torch.zeros(L, E, dtype=torch.float64) for d in texts}
cur = {"ids": None, "dom": None}; per_tok = [collections.Counter() for _ in range(L)]; per_tok_all = collections.Counter()
hot_tok = [collections.defaultdict(collections.Counter) for _ in range(L)]   # layer -> expert -> token id counts (filled for all experts, cheap)
score_stats = [dict(top1=[], margin=[]) for _ in range(L)]
def mk_hook(li, mod):
    def hook(module, args):
        x = args[0]; xf = x.reshape(-1, x.shape[-1]).float()
        sc = torch.sigmoid(F.linear(xf, module.router.float())); sel = sc + module.bias.float()
        top = torch.topk(sel, K + 1, dim=-1); idx = top.indices[:, :K]
        flat = idx.reshape(-1); cnt = torch.bincount(flat, minlength=E).double().cpu()
        load[li] += cnt; load_dom[cur["dom"]][li] += cnt
        ids = cur["ids"].reshape(-1).cpu(); idc = idx.cpu()
        for j in range(K):
            for e, t in zip(idc[:, j].tolist(), ids.tolist()): hot_tok[li][e][t] += 1
        score_stats[li]["top1"].append(sc.gather(1, idx[:, :1]).squeeze(1).cpu())
        score_stats[li]["margin"].append((top.values[:, K - 1] - top.values[:, K]).cpu())   # 2nd pick vs 3rd best (score + bias)
    return hook
hs = [mod.register_forward_pre_hook(mk_hook(li, mod)) for li, (i, mod) in enumerate(moes)]
t0 = time.time(); ntok = collections.Counter()
with torch.no_grad():
    for dom, tx in texts.items():
        for s in tx:
            ids = [0] + tok.encode(s, add_special_tokens=False).ids[:1023]
            x = torch.tensor([ids], device="cuda"); cur["ids"], cur["dom"] = x, dom; ntok[dom] += len(ids)
            for t in ids: per_tok_all[t] += 1
            m(input_ids=x)
for h in hs: h.remove()
print("tokens", dict(ntok), round(time.time() - t0), "s", flush=True)
def cls(t):
    s = tok.decode([t])
    if s.strip() == "": return "whitespace/newline"
    if all(unicodedata.category(c).startswith("P") or c in "()[]{}<>=+-*/%&|^~`'\"\\:;,.!?#@$_" for c in s.strip()): return "punct/symbol"
    if re.fullmatch(r"\s?\d+", s): return "digits"
    if any("一" <= c <= "鿿" for c in s): return "CJK"
    if re.fullmatch(r"\s?[A-Za-z]+", s): return "latin word" if s.startswith(" ") else "latin piece"
    return "other"
R = {"ckpt": ck, "tokens": dict(ntok), "layers": []}
for li in range(L):
    l = load[li] / load[li].mean(); hot = int(torch.argmax(l)); cold = int(torch.argmin(l))
    bias = moes[li][1].bias.float().cpu()
    m1 = torch.cat(score_stats[li]["top1"]); mg = torch.cat(score_stats[li]["margin"])
    row = dict(layer=li, model_layer=moes[li][0], max=round(l.max().item(), 2), min=round(l.min().item(), 3), cv=round((l.std() / l.mean()).item(), 3),
               n_over3=int((l > 3).sum()), hot=hot, hot_bias=round(bias[hot].item(), 4), bias_min=round(bias.min().item(), 4), bias_max=round(bias.max().item(), 4),
               hot_dom={d: round((load_dom[d][li][hot] / load_dom[d][li].mean()).item(), 2) if load_dom[d][li].sum() > 0 else None for d in texts},
               top1_score_mean=round(m1.mean().item(), 3), frac_top1_gt_0p9=round((m1 > 0.9).float().mean().item(), 3), margin_median=round(mg.median().item(), 4))
    R["layers"].append(row)
order = sorted(range(L), key=lambda i: -R["layers"][i]["cv"])[:4]
R["hot_detail"] = []
for li in order:
    hot = R["layers"][li]["hot"]; c = hot_tok[li][hot]; tot = sum(c.values())
    classes = collections.Counter()
    for t, n in c.items(): classes[cls(t)] += n
    top = [dict(tok=tok.decode([t]), n=n, share_of_expert=round(n / tot, 4), share_of_token=round(n / per_tok_all[t], 3)) for t, n in c.most_common(30)]
    allc = collections.Counter(); [allc.__setitem__(k, allc[k] + v) for k, v in ((cls(t), n) for t, n in per_tok_all.items())]
    R["hot_detail"].append(dict(layer=li, model_layer=moes[li][0], hot=hot, tokens_routed=tot,
                                classes={k: round(v / tot, 3) for k, v in classes.most_common()},
                                classes_in_text={k: round(v / sum(allc.values()), 3) for k, v in allc.most_common()}, top_tokens=top))
json.dump(R, open(out, "w"), ensure_ascii=False, indent=1)
print("LAYERS"); [print(json.dumps(r, ensure_ascii=False)) for r in R["layers"]]
for d in R["hot_detail"]:
    print("HOT", d["layer"], d["model_layer"], "expert", d["hot"], "classes", d["classes"], "| text classes", d["classes_in_text"])
    print("   top tokens:", [(x["tok"], x["n"], x["share_of_token"]) for x in d["top_tokens"][:20]])
print("DIAG_DONE", round(time.time() - t0), "s", flush=True)
