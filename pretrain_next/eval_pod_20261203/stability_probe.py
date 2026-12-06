#!/usr/bin/env python3
"""stability_probe.py CKPT CFG OUT_JSON (eval pod, one GPU, ~3-5 min; 2026-12-07 01:30 Dubai).
 . Per checkpoint, the slow-moving numbers that warn before a loss spike or a broken router, on the frozen fresh_bpb_v1 text
(new en/zh Wikipedia, Math SE, arXiv math, GitHub code), first NROWS rows of 1024 tokens:
  W  weights (no forward): per layer RMS of the attention projections (wqg, wkv, wo), of the routed experts (mean and max over experts of
     w13 / w2), shared expert, dense MLP; router row norm (mean, max); RMSNorm gains (n1, n2, qn, kn: mean); value-mix lam; embedding RMS,
     final-norm gain. Growth of one layer relative to the others is the classic early warning.
  A  activations (forward hooks, torch path): per layer residual-stream RMS and max |x| after the block, attention-branch RMS, FFN-branch
     RMS; the share of residual entries with |x| > 100 (outlier features).
  Q  attention logits: per layer q.k / sqrt(d) on the first row (q, k rebuilt exactly as Attn.forward: projection, q/k RMSNorm, RoPE;
     causal; local layers windowed): max and 99.9th percentile. Large values = attention saturation / entropy collapse.
  O  output logits: the model applies softcap 30 * tanh(z / 30); share of logits with |logit| > 27 (tanh region, gradient cut) and the
     max |logit|.
  E  expert use: per MoE layer the share of top-k selections per expert vs uniform: min/max ratio, number of cold experts (< 0.1 x uniform)
     and dead experts (0 selections), normalized entropy.
Prints STABILITY {summary}. Never changes the model."""
import glob, json, math, os, sys, time
for _k in ("EPODE_FUSED_PREFILL", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED", "EPODE_MOE_TGROUPED", "EPODE_MOE_GROUPED", "EPODE_FAST_GEN"): os.environ[_k] = "0"
import torch, torch.nn.functional as F
sys.path.insert(0, "/opt/flag_eval")
from flag_eval_build import build
from tokenizers import Tokenizer
ck, cfgp, out = sys.argv[1:4]; NROWS = int(os.environ.get("STAB_ROWS", "64")); SEQ = 1024
cfg = json.load(open(cfgp)); K, E = cfg["top_k"], cfg["n_exp"]; t0 = time.time()
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
stream = []
for f in sorted(glob.glob("/opt/flag_eval/fresh_bpb_v1/*.jsonl")):
    for l in open(f): stream += [0] + tok.encode(json.loads(l)["text"], add_special_tokens=False).ids[:1023]
rows = [stream[i:i + SEQ] for i in range(0, len(stream) - SEQ + 1, SEQ)]
step = len(rows) // NROWS or 1; rows = rows[::step][:NROWS]                       # spread over all sources
m = build(ck, cfgp); m.eval()
blocks = m.model.blocks if hasattr(m, "model") and hasattr(m.model, "blocks") else m.blocks
MG = sys.modules[type(blocks[0].attn).__module__]
rms = lambda t: float(t.float().pow(2).mean().sqrt())
R = dict(ckpt=ck, rows=len(rows), tokens=len(rows) * SEQ)

# ---------------- W weights ----------------
W = []
with torch.no_grad():
    for i, b in enumerate(blocks):
        a = b.attn; w = dict(layer=i, moe=bool(b.is_moe), wqg=rms(a.wqg.weight), wkv=rms(a.wkv.weight), wo=rms(a.wo.weight),
                             n1=float(b.n1.weight.float().mean()), n2=float(b.n2.weight.float().mean()),
                             qn=float(a.qn.weight.float().mean()), kn=float(a.kn.weight.float().mean()),
                             lam=float(a.lam) if a.lam is not None else None)
        f = b.ffn
        if b.is_moe:
            for nm in ("w13", "w2"):
                p = getattr(f, nm, None)
                if p is not None and p.dim() == 3:
                    per = p.float().pow(2).mean(dim=(1, 2)).sqrt(); w[nm + "_mean"] = float(per.mean()); w[nm + "_max"] = float(per.max())
            rn = f.router.float().norm(dim=1); w["router_norm_mean"] = float(rn.mean()); w["router_norm_max"] = float(rn.max())
            sh = getattr(f, "shared", None)
            if sh is not None: w["shared"] = rms(torch.cat([p.flatten() for p in sh.parameters()]))
        else:
            w["mlp"] = rms(torch.cat([p.flatten() for p in f.parameters()]))
        W.append(w)
    emb = m.emb.weight if hasattr(m, "emb") else m.model.emb.weight
    R["emb_rms"] = rms(emb); R["final_norm_gain"] = float((m.norm if hasattr(m, "norm") else m.model.norm).weight.float().mean())
R["weights"] = W

# ---------------- hooks: A activations, Q attention logits, E expert use ----------------
L = len(blocks); act = [dict(n=0, s2=0.0, mx=0.0, out100=0, a2=0.0, f2=0.0) for _ in range(L)]
qmax = [0.0] * L; q999 = [[] for _ in range(L)]
moe_ix = [i for i, b in enumerate(blocks) if b.is_moe]; load = {i: torch.zeros(E, dtype=torch.float64) for i in moe_ix}
first_row = [True]
def blk_hook(i):
    def h(mod, args, outp):
        x = outp[0] if isinstance(outp, tuple) else outp; x = x.float(); a = act[i]
        a["n"] += x.numel(); a["s2"] += float(x.pow(2).sum()); a["mx"] = max(a["mx"], float(x.abs().max())); a["out100"] += int((x.abs() > 100).sum())
    return h
def attn_hook(i):
    def h(mod, args, outp):
        y = outp[0].float(); act[i]["a2"] += float(y.pow(2).sum())
        if not first_row[0]: return
        x, pos, inv, mask = args[0][:1], args[1][:1], args[2], args[3]
        c = mod.c; T = x.size(1)
        with torch.no_grad():
            q, _ = MG.lin(x, mod.wqg.weight).split(c.n_head * c.head_dim, -1)
            k, _ = MG.lin(x, mod.wkv.weight).split(c.n_kv * c.head_dim, -1)
            q = MG.apply_rope(mod.qn(q.view(1, T, c.n_head, -1)), pos, inv).transpose(1, 2).float()
            k = MG.apply_rope(mod.kn(k.view(1, T, c.n_kv, -1)), pos, inv).transpose(1, 2).float()
            k = k.repeat_interleave(c.n_head // c.n_kv, dim=1)
            s = (q @ k.transpose(-1, -2)) / math.sqrt(c.head_dim)
            ii = torch.arange(T, device=s.device)
            ok = ii[None, :] <= ii[:, None]
            if not getattr(mod, "is_global", False): ok &= (ii[:, None] - ii[None, :]) < c.window
            v = s[0][:, ok]
            qmax[i] = max(qmax[i], float(v.max())); q999[i].append(float(torch.quantile(v.flatten()[::7].float(), 0.999)))
    return h
def ffn_hook(i):
    def h(mod, args, outp):
        y = outp[0] if isinstance(outp, tuple) else outp; act[i]["f2"] += float(y.float().pow(2).sum())
    return h
def moe_pre(i):
    def h(mod, args):
        x = args[0].reshape(-1, args[0].shape[-1])
        sc = torch.sigmoid(F.linear(x.float(), mod.router.float()))
        idx = torch.topk(sc + mod.bias.float(), K, dim=-1).indices
        load[i] += torch.bincount(idx.flatten(), minlength=E).double().cpu()
    return h
hs = []
for i, b in enumerate(blocks):
    hs += [b.register_forward_hook(blk_hook(i)), b.attn.register_forward_hook(attn_hook(i)), b.ffn.register_forward_hook(ffn_hook(i))]
    if b.is_moe: hs.append(b.ffn.register_forward_pre_hook(moe_pre(i)))
near_cap = 0; nlog = 0; lmax = 0.0; cap = float(cfg.get("softcap", 30.0))
with torch.no_grad():
    for j in range(0, len(rows), 4):
        ids = torch.tensor(rows[j:j + 4], device="cuda")
        lg = m(input_ids=ids).logits.float()
        first_row[0] = False
        near_cap += int((lg.abs() > 0.9 * cap).sum()); nlog += lg.numel(); lmax = max(lmax, float(lg.abs().max()))
for h in hs: h.remove()
A = []
for i in range(L):
    a = act[i]; n = a["n"] or 1
    A.append(dict(layer=i, resid_rms=math.sqrt(a["s2"] / n), resid_max=a["mx"], outlier100_ppm=1e6 * a["out100"] / n,
                  attn_rms=math.sqrt(a["a2"] / n), ffn_rms=math.sqrt(a["f2"] / n),
                  attn_logit_max=qmax[i], attn_logit_p999=sum(q999[i]) / max(1, len(q999[i]))))
R["activations"] = A
EX = []
for i in moe_ix:
    p = load[i] / load[i].sum(); u = 1.0 / E
    ent = float(-(p[p > 0] * p[p > 0].log()).sum() / math.log(E))
    EX.append(dict(layer=i, min_ratio=float(p.min() / u), max_ratio=float(p.max() / u), cold=int((p < 0.1 * u).sum()), dead=int((p == 0).sum()), entropy=ent))
R["experts"] = EX
R["logits"] = dict(near_cap_share=near_cap / max(1, nlog), max_abs=lmax, cap=cap)
S = dict(
    resid_rms_last=round(A[-1]["resid_rms"], 3), resid_rms_max=round(max(a["resid_rms"] for a in A), 3),
    resid_max_abs=round(max(a["resid_max"] for a in A), 1), outlier100_ppm_max=round(max(a["outlier100_ppm"] for a in A), 2),
    attn_logit_max=round(max(qmax), 2), attn_logit_max_layer=int(max(range(L), key=lambda i: qmax[i])),
    attn_logit_p999_max=round(max(a["attn_logit_p999"] for a in A), 2),
    out_logit_near_cap_ppm=round(1e6 * near_cap / max(1, nlog), 2), out_logit_max=round(lmax, 2),
    experts_cold=sum(e["cold"] for e in EX), experts_dead=sum(e["dead"] for e in EX),
    expert_min_ratio=round(min(e["min_ratio"] for e in EX), 3), expert_max_ratio=round(max(e["max_ratio"] for e in EX), 2),
    expert_entropy_min=round(min(e["entropy"] for e in EX), 4),
    router_norm_max=round(max(w.get("router_norm_max", 0) for w in W), 3),
    wo_rms_max=round(max(w["wo"] for w in W), 5), w2_rms_max=round(max(w.get("w2_max", 0) for w in W), 5),
    emb_rms=round(R["emb_rms"], 5), seconds=round(time.time() - t0))
R["summary"] = S
json.dump(R, open(out, "w"), indent=1)
print("STABILITY", json.dumps(S), flush=True)
