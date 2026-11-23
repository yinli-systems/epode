"""router_lens: per-layer expert utilisation of a Keyframe checkpoint on real val tokens (CPU, read-only).

Runs the model forward with plain SDPA (same doc-causal / sliding-window masks) and a naive per-expert MoE, records
which experts each token picks (bias-adjusted top-k, exactly as in training) and reports, per MoE layer:
load share max/mean, min/mean, cold experts (<25% of mean), dead experts (0 tokens), effective experts exp(H),
balancing-bias range and router-weight norm spread.  Usage: python router_lens.py CKPT VAL_DIR OUT.json
"""
import os, sys, json, glob, math
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("THREADS", "16")))
import importlib
kt = importlib.import_module(os.environ.get("KF_MODULE", "keyframe_train_take4"))
CK, VAL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
c = kt.Cfg(); T = 2048
sd = torch.load(CK, map_location="cpu", weights_only=False, mmap=True)
model = kt.Model(c); model.load_state_dict(sd["model"]); model.eval(); step = sd.get("step")
del sd
# 8 windows of 2048 tokens from different val sources
srcs = sorted(glob.glob(f"{VAL}/*.bin"))
pick = [s for s in srcs if any(k in s for k in ("fwe.bin", "dclm", "fwe_zh", "code.bin", "math4", "synth_code", "wiki", "cosmo"))][:8]
X = torch.stack([torch.from_numpy(np.fromfile(p, dtype=np.uint32, count=T).astype(np.int64)) for p in pick])
docs = (X == kt.EOT).cumsum(1)
qi = torch.arange(T)[:, None]; ki = torch.arange(T)[None, :]
causal = qi >= ki
masks = {}
for b in range(X.size(0)):
    same = docs[b][:, None] == docs[b][None, :]
    masks[b] = (causal & same, causal & same & (qi - ki < c.window))
E, k = c.n_exp, c.top_k
loads = []
def attn(m, x, b, v1, glob_):
    B, T_ = x.shape[0], x.shape[1]
    q, g = F.linear(x, m.wqg.weight).split(c.n_head * c.head_dim, -1)
    kk, v = F.linear(x, m.wkv.weight).split(c.n_kv * c.head_dim, -1)
    q = kt.apply_rope(m.qn(q.view(B, T_, c.n_head, -1)), model.cos, model.sin)
    kk = kt.apply_rope(m.kn(kk.view(B, T_, c.n_kv, -1)), model.cos, model.sin)
    v = v.view(B, T_, c.n_kv, -1)
    if v1 is None: v1 = v
    else: v = torch.lerp(v.float(), v1.float(), m.lam)
    mask = masks[b][0 if glob_ else 1]
    y = F.scaled_dot_product_attention(q.transpose(1, 2), kk.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, enable_gqa=True)
    y = y.transpose(1, 2).reshape(B, T_, -1) * torch.sigmoid(g)
    return F.linear(y, m.wo.weight), v1
def moe(m, x, li):
    x2 = x.reshape(-1, c.d)
    sc = torch.sigmoid(F.linear(x2, m.router))
    idx = torch.topk(sc + m.bias, k, -1).indices
    w = sc.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
    loads[li] += torch.bincount(idx.reshape(-1), minlength=E).double()
    y = torch.zeros_like(x2)
    for e in range(E):
        t, j = (idx == e).nonzero(as_tuple=True)
        if t.numel() == 0: continue
        a, bb = (x2[t] @ m.w13[e].t()).chunk(2, -1)
        y.index_add_(0, t, (F.silu(a) * bb) @ m.w2[e].t() * w[t, j, None])
    a, bb = F.linear(x2, m.shared.w13.weight).chunk(2, -1)
    return (y + F.linear(F.silu(a) * bb, m.shared.w2.weight)).view(x.shape)
moe_layers = [i for i, blk in enumerate(model.blocks) if blk.is_moe]
loads = {i: torch.zeros(E, dtype=torch.float64) for i in moe_layers}
with torch.no_grad():
    for b in range(X.size(0)):
        x = model.emb(X[b:b + 1]); v1 = None
        for i, blk in enumerate(model.blocks):
            a, v1 = attn(blk.attn, blk.n1(x), b, v1, blk.is_global); x = x + a
            h = blk.n2(x)
            x = x + (moe(blk.ffn, h, i) if blk.is_moe else F.linear(F.silu(F.linear(h, blk.ffn.w13.weight).chunk(2, -1)[0]) * F.linear(h, blk.ffn.w13.weight).chunk(2, -1)[1], blk.ffn.w2.weight))
        print(f"window {b} done", flush=True)
rep = dict(ckpt=CK, step=step, tokens=int(X.numel()), layers={})
for i in moe_layers:
    l = loads[i]; s = l / l.sum(); mean = 1 / E
    H = -(s[s > 0] * s[s > 0].log()).sum().item()
    bias = model.blocks[i].ffn.bias.float(); rn = model.blocks[i].ffn.router.float().norm(dim=1)
    rep["layers"][i] = dict(max_over_mean=round(s.max().item() / mean, 2), min_over_mean=round(s.min().item() / mean, 3),
                            cold_lt25pct=int((s < 0.25 * mean).sum()), dead=int((l == 0).sum()), eff_experts=round(math.exp(H), 1),
                            bias_min=round(bias.min().item(), 3), bias_max=round(bias.max().item(), 3),
                            router_norm_cv=round((rn.std() / rn.mean()).item(), 3))
json.dump(rep, open(OUT, "w"), indent=1)
print("layer max/mean min/mean cold dead eff_experts bias[min,max] router_norm_cv")
for i, r in rep["layers"].items():
    print(f"{i:5d} {r['max_over_mean']:8.2f} {r['min_over_mean']:8.3f} {r['cold_lt25pct']:4d} {r['dead']:4d} {r['eff_experts']:6.1f}  [{r['bias_min']:.3f},{r['bias_max']:.3f}] {r['router_norm_cv']:.3f}")
