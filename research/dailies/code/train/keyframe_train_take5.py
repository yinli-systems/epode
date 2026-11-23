"""Keyframe: 3.3B-A0.87B fine-grained MoE, pretrained with hierarchical overlapped DiLoCo across heterogeneous nodes.

Model
  - 24 layers, d=1536, GQA 12q/4kv (hd=128), QK-norm, RoPE, elementwise-gated attention, value residual
  - Hybrid attention: sliding window 1024 on 3/4 of layers, full causal on every 4th + last; document masking everywhere (FlexAttention)
  - Layer 0 dense SwiGLU; layers 1..23: 64 routed experts (ff=384) top-8 + 1 shared expert (ff=1536)
  - Sigmoid router, aux-loss-free bias balancing + tiny balance loss; dropless routing via torch._grouped_mm
    with atomic-free permutation gathers for dispatch/combine
  - Untied embeddings, tanh logit softcap, chunked recomputed cross-entropy
Training
  - Inner optimizer: Muon (bf16 momentum, per-expert / per-sub-matrix Newton-Schulz, RMS-matched) + AdamW
  - Workers: each worker is one DDP group (NVLink node = one worker; PCIe GPUs = one worker each, no per-step all-reduce)
  - Outer optimizer (DiLoCo): every --sync_min minutes each worker snapshots, ships delta = theta_global - theta_local,
    keeps training; once all deltas land, theta_global <- Nesterov step on the token-weighted mean delta, and the worker
    applies theta_local += theta_global_new - snapshot (keeps the progress made while communicating)
  - LR: local warmup x global-token WSD schedule; cooldown switches every worker to the annealing data mix together
"""
import os, math, time, glob, json, argparse, contextlib, threading, traceback, collections, faulthandler
from video_model_runtime import atomic_save, CheckpointWriter
from dataclasses import dataclass, asdict
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from torch.utils.checkpoint import checkpoint

EOT = 100257
PERF = dict(ce_backend="baseline", ce_chunk=1024, pinned_loader=False, route_kernels=False)


@dataclass
class Cfg:
    vocab: int = 100352
    d: int = 1536
    n_layer: int = 24
    n_head: int = 12
    n_kv: int = 4
    head_dim: int = 128
    n_dense: int = 1
    dense_ff: int = 4096
    n_exp: int = 64
    top_k: int = 8
    exp_ff: int = 384
    shared_ff: int = 1536
    seq: int = 4096
    window: int = 1024
    global_every: int = 4
    rope_theta: float = 100000.0
    softcap: float = 30.0
    aux_alpha: float = 1e-4


flex_attention = torch.compile(flex_attention, dynamic=False)
CHUNK, QB = 1 << 26, 256   # outer-step CPU chunk; int8 block size for node deltas (CHUNK % QB == 0)


# ---------------------------------------------------------------- FP8 (H100, rowwise e4m3, opt-in)
# forward + input-gradient GEMMs in FP8 with per-row / per-output-channel scales; weight gradients stay bf16.
FP8 = dict(dense=False, moe=False)
E4M3 = 448.0


def _q(x):
    """Rowwise e4m3 over the last dim -> (fp8, fp32 scale with a trailing 1)."""
    s = x.abs().amax(-1, keepdim=True).float().clamp(min=1e-12) / E4M3
    return (x.float() / s).to(torch.float8_e4m3fn), s


class _F8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):  # x (M, K) bf16, w (N, K) master weight
        ctx.save_for_backward(x, w)
        xq, xs = _q(x)
        wq, ws = _q(w)
        return torch._scaled_mm(xq, wq.t(), scale_a=xs, scale_b=ws.t(), out_dtype=torch.bfloat16)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        g = g.contiguous()
        gq, gs = _q(g)
        wtq, wts = _q(w.t().contiguous())                     # per input channel
        dx = torch._scaled_mm(gq, wtq.t(), scale_a=gs, scale_b=wts.t(), out_dtype=torch.bfloat16)
        dw = (g.t() @ x.bfloat16()).to(w.dtype)
        return dx, dw


def lin(x, w):
    if not FP8["dense"]:
        return F.linear(x, w)
    shp = x.shape
    return _F8Linear.apply(x.reshape(-1, shp[-1]).bfloat16(), w).view(*shp[:-1], w.size(0))


class _F8GroupedMM(torch.autograd.Function):
    """y[g] = x[g] @ w[e].T for expert groups given by offs (every group size a positive multiple of 16)."""
    @staticmethod
    def forward(ctx, x, w, offs):  # x (M, K) bf16, w (E, N, K)
        ctx.save_for_backward(x, w, offs)
        xq, xs = _q(x)
        wq, ws = _q(w)
        return torch._scaled_grouped_mm(xq, wq.transpose(-2, -1), xs.squeeze(-1), ws.squeeze(-1), offs=offs, out_dtype=torch.bfloat16)

    @staticmethod
    def backward(ctx, g):
        x, w, offs = ctx.saved_tensors
        g = g.contiguous()
        gq, gs = _q(g)
        wtq, wts = _q(w.transpose(-2, -1).contiguous())         # (E, K, N), per (expert, input channel)
        dx = torch._scaled_grouped_mm(gq, wtq.transpose(-2, -1), gs.squeeze(-1), wts.squeeze(-1), offs=offs, out_dtype=torch.bfloat16)
        dw = torch._grouped_mm(g.t().contiguous(), x.bfloat16(), offs=offs).to(w.dtype)
        return dx, dw, None


def rope_cache(c):
    inv = 1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2).float() / c.head_dim))
    f = torch.outer(torch.arange(c.seq).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x (B,T,H,D)
    x1, x2 = x.float().chunk(2, -1)
    cos, sin = cos[None, : x.size(1), None], sin[None, : x.size(1), None]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Attn(nn.Module):
    def __init__(s, c, layer):
        super().__init__()
        s.c, hd = c, c.head_dim
        s.wqg = nn.Linear(c.d, 2 * c.n_head * hd, bias=False); s.wqg.weight.ns_split = 2  # [q; gate]
        s.wkv = nn.Linear(c.d, 2 * c.n_kv * hd, bias=False); s.wkv.weight.ns_split = 2   # [k; v]
        s.wo = nn.Linear(c.n_head * hd, c.d, bias=False); s.wo.weight.zero_init = True
        s.qn, s.kn = nn.RMSNorm(hd), nn.RMSNorm(hd)
        s.lam = nn.Parameter(torch.tensor(0.5)) if layer > 0 else None

    def forward(s, x, cos, sin, mask, v1):
        c, B, T = s.c, x.size(0), x.size(1)
        q, g = lin(x, s.wqg.weight).split(c.n_head * c.head_dim, -1)
        k, v = lin(x, s.wkv.weight).split(c.n_kv * c.head_dim, -1)
        q = apply_rope(s.qn(q.view(B, T, c.n_head, -1)), cos, sin)
        k = apply_rope(s.kn(k.view(B, T, c.n_kv, -1)), cos, sin)
        v = v.view(B, T, c.n_kv, -1)
        if v1 is None:
            v1 = v
        else:
            v = torch.lerp(v.float(), v1.float(), s.lam)
        q, k, vv = (t.transpose(1, 2).bfloat16() for t in (q, k, v))
        y = flex_attention(q, k, vv, block_mask=mask, enable_gqa=True)
        y = y.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(g)
        return lin(y, s.wo.weight), v1


class MLP(nn.Module):
    def __init__(s, d, ff):
        super().__init__()
        s.w13 = nn.Linear(d, 2 * ff, bias=False); s.w13.weight.ns_split = 2
        s.w2 = nn.Linear(ff, d, bias=False); s.w2.weight.zero_init = True

    def forward(s, x):
        a, b = lin(x, s.w13.weight).chunk(2, -1)
        return lin(F.silu(a) * b, s.w2.weight)


class _Dispatch(torch.autograd.Function):
    """xs = x[order // k]; backward sums each token's k slot-grads via the inverse permutation (pure gathers, no atomics)."""
    @staticmethod
    def forward(ctx, x, order, inv, k):
        ctx.save_for_backward(inv); ctx.k = k
        return x[order // k]

    @staticmethod
    def backward(ctx, g):
        inv, = ctx.saved_tensors
        return g[inv].view(inv.numel() // ctx.k, ctx.k, -1).sum(1), None, None, None


class _Permute(torch.autograd.Function):
    """y = x[p] for a permutation p; backward is the inverse gather."""
    @staticmethod
    def forward(ctx, x, p, pinv):
        ctx.save_for_backward(pinv)
        return x[p]

    @staticmethod
    def backward(ctx, g):
        pinv, = ctx.saved_tensors
        return g[pinv], None, None


class _GatherPad(torch.autograd.Function):
    """xp[r] = x[src[r]] with src == N meaning a zero row; backward sums each token's k slot-grads (pure gathers)."""
    @staticmethod
    def forward(ctx, x, src, inv_p, k):
        ctx.save_for_backward(inv_p); ctx.k = k
        if PERF["route_kernels"]:
            from video_model_route_kernels import gather_pad
            return gather_pad(x, src)
        return torch.cat([x, x.new_zeros(1, x.size(1))])[src]

    @staticmethod
    def backward(ctx, g):
        inv_p, = ctx.saved_tensors
        if PERF["route_kernels"]:
            from video_model_route_kernels import gather_reduce
            return gather_reduce(g, inv_p, ctx.k), None, None, None
        return g[inv_p].view(inv_p.numel() // ctx.k, ctx.k, -1).sum(1), None, None, None


class _CombinePad(torch.autograd.Function):
    """y[n] = sum_j o[inv_p[n*k + j]]; backward g_o[r] = gy[src[r]] (zero for padding rows)."""
    @staticmethod
    def forward(ctx, o, inv_p, src, k):
        ctx.save_for_backward(src)
        if PERF["route_kernels"]:
            from video_model_route_kernels import gather_reduce
            return gather_reduce(o, inv_p, k)
        return o[inv_p].view(inv_p.numel() // k, k, -1).sum(1)

    @staticmethod
    def backward(ctx, gy):
        src, = ctx.saved_tensors
        if PERF["route_kernels"]:
            from video_model_route_kernels import gather_pad
            return gather_pad(gy, src, torch.bfloat16), None, None, None
        return torch.cat([gy, gy.new_zeros(1, gy.size(1))])[src], None, None, None


class MoE(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c = c
        E, h, d = c.n_exp, c.exp_ff, c.d
        s.router = nn.Parameter(torch.empty(E, d))
        s.w13 = nn.Parameter(torch.empty(E, 2 * h, d)); s.w13.ns_split = 2   # (E, out, in)
        s.w2 = nn.Parameter(torch.empty(E, d, h)); s.w2.zero_init = True
        s.shared = MLP(d, c.shared_ff)
        s.register_buffer("bias", torch.zeros(E), persistent=True)   # aux-loss-free balancing bias
        s.register_buffer("load", torch.zeros(E), persistent=False)  # tokens routed per expert since last update

    def forward(s, x):
        c, shp = s.c, x.shape
        x = x.reshape(-1, shp[-1])
        N, E, k = x.size(0), c.n_exp, c.top_k
        with torch.autocast("cuda", enabled=False):
            scores = torch.sigmoid(F.linear(x.float(), s.router.float()))
        idx = torch.topk(scores + s.bias, k, dim=-1).indices                      # bias only affects selection
        w = scores.gather(-1, idx)
        w = w / w.sum(-1, keepdim=True)
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.histc(flat.float(), bins=E, min=0, max=E - 1)
        # Padded expert layout. torch 2.8 _grouped_mm backward hangs when the last group is empty and returns garbage
        # weight-grads for empty middle groups, so every expert gets >= 16 rows (16-aligned); padding rows read a zero
        # row and are never combined, and all slack goes to the last group so no row lies outside the groups.
        # Fixed size Mp keeps shapes static for compile; dispatch/combine stay single gathers (no extra copies).
        ci = counts.to(torch.int64)
        pc = ((ci + 15) // 16 * 16).clamp(min=16)
        Mp = N * k + 16 * E
        pend = pc.cumsum(0)
        pend[-1] = Mp
        pstart = pend - pc
        e_sorted = flat[order]
        pos = pstart[e_sorted] + torch.arange(N * k, device=x.device) - (ci.cumsum(0) - ci)[e_sorted]
        src = torch.full((Mp,), N, dtype=torch.int64, device=x.device).index_copy_(0, pos, order // k)
        inv_p = torch.empty_like(pos).scatter_(0, order, pos)                   # (token, slot) -> padded row
        offp = pend.to(torch.int32)
        xp = _GatherPad.apply(x.bfloat16(), src, inv_p, k)                      # expert-sorted, padded token copies
        wp = torch.zeros(Mp, device=x.device, dtype=torch.bfloat16).index_copy(0, pos, w.reshape(-1)[order].to(torch.bfloat16)).unsqueeze(-1)
        if FP8["moe"]:
            h = _F8GroupedMM.apply(xp, s.w13, offp)
            a, b = h.chunk(2, -1)
            o = _F8GroupedMM.apply(F.silu(a) * b * wp, s.w2, offp)
        else:
            h = torch._grouped_mm(xp, s.w13.bfloat16().transpose(-2, -1), offs=offp)
            a, b = h.chunk(2, -1)
            # gate weights folded into the down-projection input: sum_k w_k (a_k W2^T) = sum_k (w_k a_k) W2^T, so the
            # gate gradient is a dot over exp_ff (384) instead of d (1536) and the d-wide weighting pass disappears
            o = torch._grouped_mm(F.silu(a) * b * wp, s.w2.bfloat16().transpose(-2, -1), offs=offp)
        y = _CombinePad.apply(o, inv_p, src, k)                                 # sum of each token's k expert outputs
        y = y + s.shared(x.bfloat16()).to(y.dtype)
        f = counts.detach() * (E / (N * k))
        P = (scores / scores.sum(-1, keepdim=True)).mean(0)
        aux = c.aux_alpha * (f * P).sum()
        s.load.add_(counts.detach())
        return y.view(shp), aux


class Block(nn.Module):
    def __init__(s, c, layer):
        super().__init__()
        s.n1, s.n2 = nn.RMSNorm(c.d), nn.RMSNorm(c.d)
        s.attn = Attn(c, layer)
        s.is_moe = layer >= c.n_dense
        s.ffn = MoE(c) if s.is_moe else MLP(c.d, c.dense_ff)
        s.is_global = (layer % c.global_every == c.global_every - 1) or layer == c.n_layer - 1

    def forward(s, x, cos, sin, mask, v1):
        a, v1 = s.attn(s.n1(x), cos, sin, mask, v1)
        x = x + a
        if s.is_moe:
            f, aux = s.ffn(s.n2(x))
        else:
            f, aux = s.ffn(s.n2(x)), x.new_zeros(())
        return x + f, v1, aux


class Model(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c = c
        s.emb = nn.Embedding(c.vocab, c.d)
        s.blocks = nn.ModuleList([Block(c, i) for i in range(c.n_layer)])
        s.norm = nn.RMSNorm(c.d)
        s.head = nn.Linear(c.d, c.vocab, bias=False)
        cos, sin = rope_cache(c)
        s.register_buffer("cos", cos, persistent=False)
        s.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(s, seed=1234):
        g = torch.Generator().manual_seed(seed)  # CPU RNG: bit-identical init on every worker / GPU model
        for n, p in s.named_parameters():
            if p.dim() < 2:
                continue
            if getattr(p, "zero_init", False) or n == "head.weight":
                p.zero_()
            else:
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 if n == "emb.weight" else 0.02))
        for m in s.modules():
            if isinstance(m, nn.RMSNorm):
                m.weight.fill_(1.0)
            if isinstance(m, Attn) and m.lam is not None:
                m.lam.fill_(0.5)

    def hidden(s, idx, masks):
        """Final normalized hidden states (B, T, d) without the loss; used by benchmark scoring."""
        x = s.emb(idx)
        v1 = None
        for b in s.blocks:
            x, v1, _ = b(x, s.cos, s.sin, masks[1] if b.is_global else masks[0], v1)
        return s.norm(x)

    def forward(s, idx, targets, masks, ckpt_layers=0):
        x = s.emb(idx)
        v1, aux = None, 0.0
        for i, b in enumerate(s.blocks):
            m = masks[1] if b.is_global else masks[0]
            if i < ckpt_layers:
                x, v1, a = checkpoint(b, x, s.cos, s.sin, m, v1, use_reentrant=False)
            else:
                x, v1, a = b(x, s.cos, s.sin, m, v1)
            aux = aux + a
        x = s.norm(x).reshape(-1, s.c.d)
        t = targets.reshape(-1)
        loss, n = 0.0, x.size(0)
        if PERF["ce_backend"] in ("pregrad", "pregrad_triton") and torch.is_grad_enabled():
            from video_model_perf import linear_ce
            return linear_ce(x, s.head.weight, t, s.c.softcap, PERF["ce_chunk"], PERF["ce_backend"] == "pregrad_triton") / n, aux
        for i in range(0, n, 4096):  # chunked + recomputed CE: never materializes full (N, 100k) logits
            loss = loss + checkpoint(ce_chunk, x[i:i + 4096], s.head.weight, t[i:i + 4096], s.c.softcap, use_reentrant=False)
        return loss / n, aux


@torch.compile
def ce_chunk(x, w, t, cap):
    logits = F.linear(x, w).float()
    logits = cap * torch.tanh(logits / cap)
    return F.cross_entropy(logits, t, reduction="sum")


def make_masks(idx, c):
    docs = (idx == EOT).cumsum(1)
    B, T = idx.shape

    def doc_causal(b, h, q, kv):
        return (q >= kv) & (docs[b, q] == docs[b, kv])

    def local(b, h, q, kv):
        return doc_causal(b, h, q, kv) & (q - kv < c.window)

    mk = lambda f: create_block_mask(f, B, None, T, T, device=idx.device, _compile=True)
    return mk(local), mk(doc_causal)


# ---------------------------------------------------------------- Muon
def newton_schulz(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tr else X


class Muon(torch.optim.Optimizer):
    def __init__(s, params, lr, momentum=0.95, wd=0.1):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))

    def load_state_dict(s, state_dict):
        from video_model_runtime import restore_muon_buffers
        super().load_state_dict(state_dict)
        restore_muon_buffers(s, state_dict)

    @torch.no_grad()
    def step(s):
        for g_ in s.param_groups:
            for p in g_["params"]:
                if p.grad is None:
                    continue
                st = s.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p, dtype=torch.bfloat16)
                buf = st["buf"]
                buf.lerp_(p.grad.bfloat16(), 1 - g_["momentum"])
                u = p.grad.bfloat16().lerp_(buf, g_["momentum"])  # nesterov
                k = getattr(p, "ns_split", 1)
                shp = u.shape
                u = u.reshape(-1, shp[-2] // k, shp[-1])  # orthogonalize each logical sub-matrix / expert separately
                scale = 0.2 * math.sqrt(max(u.size(-2), u.size(-1)))  # match AdamW update RMS (Moonlight)
                u = newton_schulz(u).reshape(shp)
                p.mul_(1 - g_["lr"] * g_["wd"])
                p.add_(u.to(p.dtype), alpha=-g_["lr"] * scale)


# ---------------------------------------------------------------- benchmarks (zero-shot, lm-eval-harness style)
class Bench:
    """Packs every (context, continuation) of the eval set as EOT-led segments into seq-long rows (doc masking keeps
    them independent and reuses the training shapes, so nothing recompiles), then scores continuation log-probs."""

    def __init__(s, path, seq, max_seg=1024):
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        s.items = json.load(open(path))
        segs = []  # (item, choice, tokens, n_ctx, cont_chars)
        for ii, it in enumerate(s.items):
            for ci, (ctx, cont) in enumerate(it["choices"]):
                a, b = enc.encode_ordinary(ctx), enc.encode_ordinary(cont)
                a = a[-(max_seg - 1 - len(b)):] if 1 + len(a) + len(b) > max_seg else a
                segs.append((ii, ci, [EOT] + a + b, 1 + len(a), max(1, len(cont))))
        segs.sort(key=lambda z: -len(z[2]))
        rows, fill, place = [], [], []
        for k, (_, _, toks, _, _) in enumerate(segs):  # first-fit decreasing
            for r in range(len(rows)):
                if fill[r] + len(toks) <= seq:
                    place.append((r, fill[r])); rows[r] += toks; fill[r] += len(toks); break
            else:
                place.append((len(rows), 0)); rows.append(list(toks)); fill.append(len(toks))
        s.rows = torch.tensor([r + [EOT] * (seq - len(r)) for r in rows], dtype=torch.long)
        s.segs, s.place = segs, place

    @torch.no_grad()
    def run(s, model, c, rank, world, mb):
        model.eval()
        score = torch.zeros(len(s.segs), dtype=torch.float64, device="cuda")
        by_row = collections.defaultdict(list)
        for k, (r, o) in enumerate(s.place):
            by_row[r].append((k, o))
        rows = list(range(rank, len(s.rows), world))
        W, cap = model.head.weight, c.softcap
        for i in range(0, len(rows), mb):
            rr = rows[i:i + mb]
            x = s.rows[rr]
            if len(rr) < mb:  # pad with all-EOT rows: identical shapes to training, so compiled blocks never recompile
                x = torch.cat([x, torch.full((mb - len(rr), x.size(1)), EOT, dtype=x.dtype)])
            x = x.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.hidden(x, make_masks(x, c))
            for bi, r in enumerate(rr):
                for k, o in by_row[r]:
                    _, _, toks, nc, _ = s.segs[k]
                    pos = torch.arange(o + nc - 1, o + len(toks) - 1, device="cuda")
                    tgt = x[bi, pos + 1]
                    lg = F.linear(h[bi, pos].float(), W.float())
                    lg = cap * torch.tanh(lg / cap)
                    score[k] = torch.log_softmax(lg, -1).gather(-1, tgt[:, None]).sum()
        if world > 1:
            dist.all_reduce(score)
        del h
        torch.cuda.empty_cache()
        model.train()
        sc = collections.defaultdict(dict)
        for k, (ii, ci, toks, nc, chars) in enumerate(s.segs):
            sc[ii][ci] = (score[k].item(), chars)
        acc = collections.defaultdict(list)
        for ii, it in enumerate(s.items):
            ch = sc[ii]
            key = (lambda j: ch[j][0] / ch[j][1]) if it.get("norm") else (lambda j: ch[j][0])
            acc[it["task"]].append(float(max(range(len(it["choices"])), key=key) == it["gold"]))
        return {t: round(100 * sum(v) / len(v), 2) for t, v in acc.items()}


# ---------------------------------------------------------------- data
def is_reel(root):
    return os.path.isdir(f"{root}/shards")


def load_drops(root, extra=""):
    """Doc drop lists for a reel: every <reel>/*_cut.json (e.g. piqa_cut.json) plus --drop files -> {shard file: set(doc idx)}."""
    files = sorted(glob.glob(f"{root}/*_cut.json")) + [f for f in extra.split(",") if f]
    drops = {}
    for f in files:
        for name, doc in json.load(open(f))["drop_list"]:
            drops.setdefault(name, set()).add(int(doc))
    return drops, files


class Loader:
    """Reads uint32 token shards in id order; rank r of world w takes the r-th slice of every window.

    Two layouts: a finished reel build (<root>/shards/reel_XXXXX.bin + .idx.npz; read-only, finite, documents on the
    drop lists are cut out) or a legacy streaming dir (<root>/train_XXXXX.bin, filled by a producer, waits for more)."""

    def __init__(s, root, B, T, rank, world, state=None, drop=""):
        s.root, s.B, s.T, s.rank, s.world = root, B, T, rank, world
        s.reel = is_reel(root)
        s.drops, s.drop_files = load_drops(root, drop) if s.reel else ({}, [])
        s.shard, s.pos = (state["shard"], state["pos"]) if state and state.get("root") == root else (-1, 0)
        s.data, s.dropped_tokens = None, 0
        if s.shard >= 0 and os.path.exists(s._path(s.shard)):
            s._open(s.shard)

    def _path(s, i):
        return f"{s.root}/shards/reel_{i:05d}.bin" if s.reel else f"{s.root}/train_{i:05d}.bin"

    def _ids(s):
        pat, k = (f"{s.root}/shards/reel_*.bin", 5) if s.reel else (f"{s.root}/train_*.bin", 6)
        return sorted(int(os.path.basename(f)[k:k + 5]) for f in glob.glob(pat))

    def _building(s):
        try:  # darkroom writes status=running after every shard and budget_reached at the end
            f = f"{s.root}/storyboard.json"  # a stale 'running' (no update for 3h) means the build stopped
            return json.load(open(f)).get("status") == "running" and time.time() - os.path.getmtime(f) < 3 * 3600
        except Exception:
            return True

    def _open(s, i):
        data = np.memmap(s._path(i), dtype=np.uint32, mode="r")
        bad = s.drops.get(os.path.basename(s._path(i)))
        if bad:  # cut dropped documents out (in RAM; the shard file is never modified)
            z = np.load(s._path(i)[:-4] + ".idx.npz")
            offs, lens = z["offset"].astype(np.int64), z["length"].astype(np.int64)
            keep = np.ones(len(offs), bool); keep[sorted(bad)] = False
            cuts = [(offs[j], offs[j] + lens[j]) for j in sorted(bad)]
            parts, prev = [], 0
            for lo, hi in cuts:
                parts.append(data[prev:lo]); prev = hi
            parts.append(data[prev:])
            s.dropped_tokens += int(lens[~keep].sum())
            data = np.concatenate(parts)
        s.shard, s.data = i, data

    def _advance(s):
        while True:
            nxt = [i for i in s._ids() if i > s.shard]
            if nxt:
                break
            if s.reel and s._building():
                time.sleep(30); continue
            if s.reel:
                raise RuntimeError(f"reel {s.root} exhausted after shard {s.shard}: raise data budget or lower --total_tokens")
            time.sleep(10)
        s._open(nxt[0]); s.pos = 0

    def next(s):
        need = s.world * s.B * s.T + 1
        if s.data is None or s.pos + need > len(s.data):
            s._advance()
        o = s.pos + s.rank * s.B * s.T
        if PERF["pinned_loader"]:
            # Two reusable pinned buffers; one H2D transfer carries overlapping x/y.
            # Loader position advances only for the batch returned, so checkpoint state stays exact.
            if not hasattr(s, "_copy_stream"):
                s._copy_stream = torch.cuda.Stream()
                s._host = [torch.empty(s.B * s.T + 1, dtype=torch.int64, pin_memory=True) for _ in range(2)]
                s._copied = [None, None]
                s._slot = 0
            slot = s._slot
            s._slot ^= 1
            if s._copied[slot] is not None:
                s._copied[slot].synchronize()
            np.copyto(s._host[slot].numpy(), s.data[o:o + s.B * s.T + 1], casting="safe")
            with torch.cuda.stream(s._copy_stream):
                buf_gpu = s._host[slot].to("cuda", non_blocking=True)
                done = torch.cuda.Event()
                done.record()
                s._copied[slot] = done
            current = torch.cuda.current_stream()
            current.wait_event(done)
            buf_gpu.record_stream(current)
            s.pos += s.world * s.B * s.T
            return buf_gpu[:-1].view(s.B, s.T), buf_gpu[1:].view(s.B, s.T)
        buf = torch.from_numpy(s.data[o:o + s.B * s.T + 1].astype(np.int64))
        s.pos += s.world * s.B * s.T
        x, y = buf[:-1].view(s.B, s.T), buf[1:].view(s.B, s.T)
        return x.pin_memory().cuda(non_blocking=True), y.pin_memory().cuda(non_blocking=True)

    def state(s):
        return dict(root=s.root, shard=s.shard, pos=s.pos)


def load_val(path, n_tok, per_source):
    """Validation windows. A file -> one stream. A reel val dir (e.g. val_clean/) -> per_source fixed windows from every
    <source>.bin, so the eval reports per-domain loss (en / zh / code / math / synthetic) at constant cost."""
    if os.path.isfile(path):
        return {"all": np.memmap(path, dtype=np.uint32, mode="r")[:48 * n_tok + 1]}
    out = {}
    for f in sorted(glob.glob(f"{path}/*.bin")):
        v = np.memmap(f, dtype=np.uint32, mode="r")
        k = min(per_source, (len(v) - 1) // n_tok)
        if k > 0:
            out[os.path.basename(f)[:-4]] = v[:k * n_tok + 1]
    return out


def cleanup_shards(root, my_id, n_local, my_shard):
    """Each local worker publishes its shard; the node lead deletes shards every local worker has moved past.
    Legacy streaming dirs only: a reel build is a kept artifact and is never deleted."""
    if is_reel(root):
        return
    with open(f"{root}/.pos_{my_id}", "w") as f:
        f.write(str(my_shard))
    pos = []
    for p in glob.glob(f"{root}/.pos_*"):
        try:
            pos.append(int(open(p).read().strip()))
        except Exception:
            pass
    if len(pos) < n_local:
        return
    for f in glob.glob(f"{root}/train_*.bin"):
        if int(os.path.basename(f)[6:11]) < min(pos):
            try:
                os.remove(f)
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------- DiLoCo
class Outer:
    """Outer DiLoCo state, held on CPU by the worker lead (rank 0 of the worker's DDP group).

    The flat vector covers all parameters (outer Nesterov) followed by MoE balancing biases (plain weighted mean)."""

    def __init__(s, model, a):
        s.a = a
        s.params = [p for p in model.parameters()]
        s.bufs = [m.bias for m in model.modules() if isinstance(m, MoE)]
        s.np_ = sum(p.numel() for p in s.params)
        s.nb = sum(b.numel() for b in s.bufs)
        s.theta = torch.empty(s.np_ + s.nb, dtype=torch.float32).pin_memory()
        s.mom = torch.zeros(s.np_, dtype=torch.float32)
        s.snap = torch.empty_like(s.theta).pin_memory()
        s.capture(s.theta)
        s.round = 0                 # next round to start
        s.pending = None            # round in flight
        s.ready = threading.Event()
        s.global_tokens = 0.0       # tokens consumed by all workers, as of last applied round
        s.ratio = float(a.ratio_init)  # global_tokens_rate / my_tokens_rate
        s.decay_start, s.total_tokens = a.total_tokens * (1 - a.decay_frac), a.total_tokens
        s.finished = False
        s.log = []
        s.exchange_error = None
        s.inflight_tokens = 0.0
        s.progress_lock = threading.Lock()
        s.resid = None              # node lead: int8 quantization error carried to the next round

    def _views(s, flat):
        o = 0
        for t in s.params + s.bufs:
            yield t, flat[o:o + t.numel()].view(t.shape)
            o += t.numel()

    @torch.no_grad()
    def capture(s, dst):
        for t, v in s._views(dst):
            v.copy_(t.detach().float(), non_blocking=True)
        torch.cuda.synchronize()

    def start_round(s, tokens, decay_now):
        """Snapshot local weights, compute and write this worker's delta, then exchange in the background."""
        r, a = s.round, s.a
        s.capture(s.snap)
        s.snapshot_time = time.time()
        s.pending, s.round = r, r + 1
        s.inflight_tokens = tokens
        s.my_tokens, s.decay_now = tokens, decay_now
        s.ready.clear()
        if a.async_outer_publish:
            threading.Thread(target=s._exchange_guarded, args=(r, True), daemon=True).start()
        else:
            s._publish_worker(r)
            threading.Thread(target=s._exchange_guarded, args=(r, False), daemon=True).start()

    def _publish_worker(s, r):
        a = s.a
        path = f"{a.xdir}/r{r:06d}_w{a.worker_id}"
        # Stream the CPU delta to disk while GPU training continues. Snapshot remains
        # immutable until this exchange is applied, and the .json is published last.
        with open(path + ".tmp", "wb") as f:
            for i in range(0, s.np_, CHUNK):
                j = min(i + CHUNK, s.np_)
                (s.theta[i:j] - s.snap[i:j]).bfloat16().view(torch.int16).numpy().tofile(f)
        os.rename(path + ".tmp", path + ".bin")
        (s.theta[s.np_:] - s.snap[s.np_:]).numpy().tofile(path + ".buf.tmp"); os.rename(path + ".buf.tmp", path + ".buf")
        meta = dict(round=r, worker=a.worker_id, tokens=s.my_tokens, decay_now=bool(s.decay_now), nbytes=2 * s.np_, time=s.snapshot_time)
        with open(path + ".json.tmp", "w") as f:
            json.dump(meta, f)
        os.rename(path + ".json.tmp", path + ".json")

    def _exchange_guarded(s, r, publish):
        try:
            if publish:
                s._publish_worker(r)
            s._exchange(r)
        except BaseException:
            s.exchange_error = traceback.format_exc()
            print(s.exchange_error, flush=True)

    def raise_if_failed(s):
        if s.exchange_error is not None:
            raise RuntimeError("Video Model outer exchange failed:\n" + s.exchange_error)

    def _wait(s, paths_ok, n):
        got = {}
        deadline = time.monotonic() + 2 * s.a.sync_min * 60
        while len(got) < n:
            for key, fn in paths_ok.items():
                if key not in got:
                    m = fn()
                    if m is not None:
                        got[key] = m
            if len(got) < n:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"outer exchange timed out; missing {sorted(set(paths_ok) - set(got))}")
                time.sleep(2)
        return got

    def _worker_meta(s, r, w):
        p = f"{s.a.xdir}/r{r:06d}_w{w}"
        try:
            m = json.load(open(p + ".json"))
            return m if os.path.getsize(p + ".bin") == m["nbytes"] and os.path.getsize(p + ".buf") == 4 * s.nb else None
        except Exception:
            return None

    def _node_meta(s, r, n):
        p = f"{s.a.xdir}/r{r:06d}_n{n}"
        try:
            m = json.load(open(p + ".json"))
            ok = all(os.path.getsize(p + ext) == m["sizes"][ext] for ext in (".q", ".sc", ".buf"))
            return m if ok else None
        except Exception:
            return None

    def _write_node(s, r, metas):
        """Node lead: token-weighted mean of this node's worker deltas -> int8 (per-QB-block absmax) with error feedback."""
        a = s.a
        for w in sorted(metas):  # one diverged worker must not poison theta_global
            dw = torch.from_numpy(np.fromfile(f"{a.xdir}/r{r:06d}_w{w}.bin", dtype=np.int16)).view(torch.bfloat16)
            if not dw.isfinite().all():
                print(f"[outer] round {r}: worker {w} delta has non-finite values, dropped", flush=True)
                metas.pop(w)
            del dw
        tot = sum(m["tokens"] for m in metas.values()) or 1.0
        nd = torch.zeros(s.np_ + s.nb, dtype=torch.float32)
        for w in sorted(metas):
            wt = metas[w]["tokens"] / tot
            p = f"{a.xdir}/r{r:06d}_w{w}"
            d = torch.from_numpy(np.memmap(p + ".bin", dtype=np.int16, mode="c") if a.mapped_outer_io else np.fromfile(p + ".bin", dtype=np.int16)).view(torch.bfloat16)
            for i in range(0, s.np_, CHUNK):
                j = min(i + CHUNK, s.np_)
                if a.compiled_outer:
                    from video_model_outer_kernels import accumulate_local
                    accumulate_local(nd[i:j], d[i:j], torch.tensor(wt))
                else:
                    nd[i:j].add_(d[i:j].float(), alpha=wt)
            nd[s.np_:].add_(torch.from_numpy(np.fromfile(p + ".buf", dtype=np.float32)), alpha=wt)
            del d
        g = nd[:s.np_]
        if s.resid is not None:
            g.add_(s.resid)
        pad = (-s.np_) % QB
        q = torch.empty(s.np_ + pad, dtype=torch.int8)
        sc = torch.empty((s.np_ + pad) // QB, dtype=torch.float32)
        for i in range(0, s.np_ + pad, CHUNK):  # CHUNK is a multiple of QB
            j = min(i + CHUNK, s.np_ + pad)
            blk = torch.zeros(j - i); blk[:max(0, min(j, s.np_) - i)] = g[i:min(j, s.np_)]
            blk = blk.view(-1, QB)
            m = blk.abs().amax(1).clamp(min=1e-30) / 127
            qi = torch.round(blk / m[:, None]).clamp_(-127, 127).to(torch.int8)
            q[i:j] = qi.view(-1); sc[i // QB:j // QB] = m
            if s.resid is not None or a.error_feedback:
                deq = (qi.float() * m[:, None]).view(-1)[:max(0, min(j, s.np_) - i)]
                if s.resid is None:
                    s.resid = torch.zeros(s.np_, dtype=torch.float32)
                s.resid[i:min(j, s.np_)] = g[i:min(j, s.np_)] - deq
        p = f"{a.xdir}/r{r:06d}_n{a.node_id}"
        q.numpy().tofile(p + ".q.tmp"); os.rename(p + ".q.tmp", p + ".q")
        sc.numpy().tofile(p + ".sc.tmp"); os.rename(p + ".sc.tmp", p + ".sc")
        nd[s.np_:].numpy().tofile(p + ".buf.tmp"); os.rename(p + ".buf.tmp", p + ".buf")
        meta = dict(round=r, node=a.node_id, tokens=tot, workers={w: m["tokens"] for w, m in metas.items()},
                    decay_now=any(m["decay_now"] for m in metas.values()), time=min(m["time"] for m in metas.values()),
                    sizes={".q": q.numel(), ".sc": 4 * sc.numel(), ".buf": 4 * s.nb})
        with open(p + ".json.tmp", "w") as f:
            json.dump(meta, f)
        os.rename(p + ".json.tmp", p + ".json")
        for w in metas:  # worker deltas are only needed to build the node file
            for ext in (".bin", ".buf", ".json"):
                try:
                    os.remove(f"{a.xdir}/r{r:06d}_w{w}{ext}")
                except FileNotFoundError:
                    pass

    def _exchange(s, r):
        """Hierarchical: local worker deltas -> one int8 node delta (node lead) -> relay -> every worker averages the
        node deltas in a fixed order, so theta_global is bit-identical on all nodes."""
        a = s.a
        if a.node_lead:
            local = s._wait({w: (lambda w=w: s._worker_meta(r, w)) for w in a.node_workers}, len(a.node_workers))
            s._write_node(r, local)
        nodes = s._wait({n: (lambda n=n: s._node_meta(r, n)) for n in range(a.n_nodes)}, a.n_nodes)
        t0 = time.time()
        tot = sum(m["tokens"] for m in nodes.values())
        avg = torch.zeros(s.np_ + s.nb, dtype=torch.float32)
        for n in sorted(nodes):  # fixed order -> identical theta on every node
            wt = nodes[n]["tokens"] / tot
            p = f"{a.xdir}/r{r:06d}_n{n}"
            q = torch.from_numpy(np.memmap(p + ".q", dtype=np.int8, mode="c") if a.mapped_outer_io else np.fromfile(p + ".q", dtype=np.int8))
            sc = torch.from_numpy(np.memmap(p + ".sc", dtype=np.float32, mode="c") if a.mapped_outer_io else np.fromfile(p + ".sc", dtype=np.float32))
            for i in range(0, s.np_, CHUNK):
                j = min(i + CHUNK, s.np_)
                je = -(-j // QB) * QB
                if a.compiled_outer:
                    from video_model_outer_kernels import accumulate_node
                    accumulate_node(avg[i:j], q[i:je], sc[i // QB:je // QB], torch.tensor(wt))
                else:
                    deq = (q[i:je].float().view(-1, QB) * sc[i // QB:je // QB, None]).view(-1)[:j - i]
                    avg[i:j].add_(deq, alpha=wt)
            avg[s.np_:].add_(torch.from_numpy(np.fromfile(p + ".buf", dtype=np.float32)), alpha=wt)
            del q, sc
        # outer Nesterov on params; biases take the weighted mean directly. <out>/outer_override.json (same file on
        # every node, e.g. {"outer_lr": 0.7, "outer_mom": 0.9}) changes the outer optimizer without a restart
        mu, lr = a.outer_mom, a.outer_lr
        try:
            ov = json.load(open(f"{a.out}/outer_override.json"))
            mu, lr = float(ov.get("outer_mom", mu)), float(ov.get("outer_lr", lr))
        except FileNotFoundError:
            pass
        g = avg[:s.np_]
        s.mom.mul_(mu).add_(g)
        s.theta[:s.np_].sub_(g.add_(s.mom, alpha=mu), alpha=lr)
        s.theta[s.np_:].sub_(avg[s.np_:])
        # global bookkeeping (identical on all workers)
        with s.progress_lock:
            s.global_tokens += tot
            s.ratio = tot / max(1.0, s.my_tokens)
            s.inflight_tokens = 0.0
        if any(m["decay_now"] for m in nodes.values()) and s.decay_start > s.global_tokens:
            s.decay_start = s.global_tokens
            s.total_tokens = s.global_tokens + max(0.15 * s.global_tokens, 5e9)
        if s.global_tokens >= s.total_tokens:
            s.finished = True
        s.log.append(dict(round=r, outer_lr=lr, outer_mom=mu, outer_s=round(time.time() - t0, 1), wait_s=round(t0 - min(m["time"] for m in nodes.values()), 1),
                          global_tokens_B=round(s.global_tokens / 1e9, 3),
                          tokens_by_worker={w: round(t / 1e6) for m in nodes.values() for w, t in m["workers"].items()}))
        if a.node_lead:  # every worker has finished round r-1 before any round-r file exists
            for old in glob.glob(f"{a.xdir}/r{r - 1:06d}_n*"):
                try:
                    os.remove(old)
                except FileNotFoundError:
                    pass
        s.ready.set()

    @torch.no_grad()
    def apply(s):
        """theta_local += theta_global_new - snapshot (keeps progress made since the snapshot)."""
        for (t, vg), (_, vs) in zip(s._views(s.theta), s._views(s.snap)):
            t.add_((vg - vs).to(t.device, non_blocking=True).to(t.dtype))
        s.pending = None

    def state_dict(s):
        return dict(theta=s.theta, mom=s.mom, round=s.round, global_tokens=s.global_tokens, ratio=s.ratio,
                    decay_start=s.decay_start, total_tokens=s.total_tokens)

    def load_state_dict(s, d):
        s.theta.copy_(d["theta"]); s.mom.copy_(d["mom"])
        for k in ("round", "global_tokens", "ratio", "decay_start", "total_tokens"):
            setattr(s, k, d[k])


# ---------------------------------------------------------------- train
def main():
    boot_time = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--data_decay", default="")                 # annealing mix; empty -> cool down on --data
    ap.add_argument("--val", required=True)                      # val file, or a reel val dir such as <reel>/val_clean
    ap.add_argument("--val_per_source", type=int, default=2)     # micro-batches per source when --val is a dir
    ap.add_argument("--drop", default="")                        # extra doc drop lists (json with drop_list) beyond <reel>/*_cut.json
    ap.add_argument("--xdir", required=True)
    ap.add_argument("--worker_id", type=int, required=True)
    ap.add_argument("--n_workers", type=int, required=True)
    ap.add_argument("--node_lead", type=int, default=1)          # builds this node's int8 delta, cleans the exchange dir
    ap.add_argument("--node_id", type=int, default=0)
    ap.add_argument("--n_nodes", type=int, default=1)
    ap.add_argument("--node_workers", default="")               # worker ids on this node, e.g. "2,3,4" (default: this worker)
    ap.add_argument("--save_outer", type=int, default=1)        # write the outer state (identical on every node) with checkpoints
    ap.add_argument("--ckpt_replace", type=int, default=0)      # compatibility flag; deletion-before-save is disabled
    ap.add_argument("--error_feedback", type=int, default=1)    # carry int8 quantization error into the next node delta
    ap.add_argument("--n_local_workers", type=int, default=1)
    ap.add_argument("--data_rank", type=int, default=0)         # this worker's first slice in its node's data partition
    ap.add_argument("--data_world", type=int, default=1)        # number of GPUs reading this node's data
    ap.add_argument("--t0", type=float, required=True)          # shared wall-clock origin for round boundaries
    ap.add_argument("--sync_min", type=float, default=30)
    ap.add_argument("--outer_lr", type=float, default=0.7)
    ap.add_argument("--outer_mom", type=float, default=0.9)
    ap.add_argument("--ratio_init", type=float, default=4.0)
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=32)
    ap.add_argument("--ckpt_layers", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--emb_lr", type=float, default=5e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--total_tokens", type=float, default=100e9)
    ap.add_argument("--decay_frac", type=float, default=0.2)
    ap.add_argument("--ckpt_rounds", type=int, default=4)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--fp8", default="")                        # "", "dense", "moe" or "dense,moe" (compute only; ckpt-compatible)
    ap.add_argument("--compile_mode", choices=("default", "max-autotune-no-cudagraphs"), default="default")
    ap.add_argument("--ce_backend", choices=("baseline", "pregrad", "pregrad_triton"), default="baseline")
    ap.add_argument("--ce_chunk", type=int, default=1024)
    ap.add_argument("--pinned_loader", action="store_true")
    ap.add_argument("--route_kernels", action="store_true")
    ap.add_argument("--zero_grad_none", action="store_true")
    ap.add_argument("--evalset", default="")                    # benchmark JSON (build_evalset.py); run on this worker after merges
    ap.add_argument("--bench_every", type=int, default=1)       # rounds between benchmark runs
    ap.add_argument("--bench_at_start", type=int, default=0)    # 1: score the (resumed) model once before training
    ap.add_argument("--watchdog_min", type=float, default=20)   # no finished step for this long -> dump stacks and exit (supervisor restarts)
    ap.add_argument("--resume_metadata", default="")
    ap.add_argument("--reset_residual", type=int, default=0)    # legacy node-lead migration: restart the int8 residual from zero
    ap.add_argument("--outer_state", default="")
    ap.add_argument("--profile_step", type=int, default=-1)
    ap.add_argument("--compiled_outer", action="store_true")
    ap.add_argument("--mapped_outer_io", action="store_true")
    ap.add_argument("--async_outer_publish", action="store_true")
    ap.add_argument("--async_checkpoint", action="store_true")
    args = ap.parse_args()
    PERF.update({k: getattr(args, k) for k in PERF})
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` dumps every thread's stack (no ptrace here)
    # torchrun sets OMP_NUM_THREADS=1, which leaves the CPU-side outer step (read, average, int8-quantize ~3.3B values)
    # single-threaded; the GPU loop does not use these threads, so give them a real pool
    torch.set_num_threads(int(os.environ.get("KF_CPU_THREADS", "16")))
    # all 24 blocks share Block.forward, and Dynamo's recompile budget is per code object: block kind x mask kind x
    # train/eval variants already approach the default 8, after which new variants silently run eager (and OOM)
    torch._dynamo.config.recompile_limit = 64
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
        torch._dynamo.config.accumulated_recompile_limit = max(256, torch._dynamo.config.accumulated_recompile_limit)
    args.data_decay = args.data_decay or args.data
    for part in filter(None, args.fp8.split(",")):
        FP8[part] = True
    args.node_workers = [int(x) for x in args.node_workers.split(",")] if args.node_workers else [args.worker_id]

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    lead = rank == 0
    os.makedirs(args.out, exist_ok=True); os.makedirs(args.xdir, exist_ok=True)
    tag = f"w{args.worker_id}"

    c = Cfg()
    model = Model(c)
    model.init_weights()
    model = model.cuda()
    for b in model.blocks:
        b.compile(dynamic=False, mode=args.compile_mode)

    n_total = sum(p.numel() for p in model.parameters())
    E, k = c.n_exp, c.top_k
    n_inactive = sum((b.ffn.w13.numel() + b.ffn.w2.numel()) * (E - k) // E for b in model.blocks if b.is_moe)
    n_active = n_total - n_inactive - model.emb.weight.numel()
    n_glob = sum(b.is_global for b in model.blocks)
    attn_flops = 12 * c.n_head * c.head_dim * (n_glob * c.seq / 2 + (c.n_layer - n_glob) * min(c.window, c.seq / 2))
    flops_per_tok = 6 * n_active + attn_flops
    peak = 989e12 if "SXM" in torch.cuda.get_device_name() or "80GB HBM3" in torch.cuda.get_device_name() else 835e12

    muon_p, adam_p, adam_nowd = [], [], []
    for n, p in model.named_parameters():
        if n.startswith("emb") or n.startswith("head"):
            continue
        if p.dim() >= 2 and not n.endswith("router"):
            muon_p.append(p)
        elif p.dim() >= 2:
            adam_p.append(p)
        else:
            adam_nowd.append(p)
    opt_muon = Muon(muon_p, lr=args.lr)
    opt_adam = torch.optim.AdamW([
        dict(params=[model.emb.weight], lr=args.emb_lr, weight_decay=0.0),
        dict(params=[model.head.weight], lr=args.lr, weight_decay=0.1),
        dict(params=adam_p, lr=args.lr * 0.1, weight_decay=0.0),  # routers: slow so the balancing bias can keep up
        dict(params=adam_nowd, lr=args.lr, weight_decay=0.0),
    ], betas=(0.9, 0.95), eps=1e-10, fused=True)
    for g in opt_muon.param_groups + opt_adam.param_groups:
        g["base_lr"] = g["lr"]

    outer = Outer(model, args) if lead else None
    step, loader_state, round_tokens, consumed_tokens = 0, None, 0.0, 0
    ck = sorted(glob.glob(f"{args.out}/{tag}_r*.pt"))
    if ck:
        sd = torch.load(ck[-1], map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(sd["model"])
        opt_muon.load_state_dict(sd["opt_muon"]); opt_adam.load_state_dict(sd["opt_adam"])
        step, loader_state = sd["step"], sd["loader"]
        migration = json.load(open(args.resume_metadata)) if args.resume_metadata and sd.get("schema", 0) < 2 else None
        if migration is not None:
            assert migration["worker_id"] == args.worker_id and migration["checkpoint_step"] == step
            assert migration["outer_round"] == sd["outer_round"]
        if "round_tokens" not in sd and migration is None:
            raise RuntimeError("Legacy checkpoint lacks in-flight token count; provide audited --resume_metadata")
        round_tokens = sd.get("round_tokens", (migration or {}).get("round_tokens"))
        consumed_tokens = sd.get("consumed_tokens", (migration or {}).get("consumed_tokens"))
        assert consumed_tokens is not None
        if lead:
            op = args.outer_state or f"{args.out}/outer_r{sd['outer_round']:06d}.pt"
            assert os.path.exists(op), f"{op} missing: copy it from a node that runs with --save_outer 1"
            global_state = torch.load(op, map_location="cpu", weights_only=False, mmap=True)
            assert global_state["round"] == sd["outer_round"] + 1, "worker/outer checkpoint round mismatch"
            outer.load_state_dict(global_state)
            del global_state
            if "outer_local" in sd:
                outer.ratio = sd["outer_local"]["ratio"]
                outer.resid = sd["outer_local"]["resid"]
            elif migration is not None:
                outer.ratio = migration["ratio"]
                if args.node_lead and args.error_feedback and not args.reset_residual:
                    raise RuntimeError("Legacy node-lead migration needs verified compression residual; refusing silent reset")
                if args.reset_residual:  # explicit, logged: the int8 error-feedback residual restarts from zero
                    outer.resid = None
                    print(f"[{tag}] migration: compression residual reset to zero (explicit --reset_residual)", flush=True)
            print(f"[{tag}] resumed {ck[-1]} step {step} round {outer.round}", flush=True)
        if "rng_cpu" in sd:
            torch.set_rng_state(sd["rng_cpu"])
            torch.cuda.set_rng_state(sd["rng_cuda"])
        del sd

    ddp = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True, bucket_cap_mb=256) if world > 1 else model
    moes = [b.ffn for b in model.blocks if b.is_moe]
    flag = torch.zeros(4, device="cuda")  # [apply_outer, start_round, finished, in_decay] broadcast from lead

    def global_progress():
        with outer.progress_lock:
            return outer.global_tokens + (round_tokens + outer.inflight_tokens) * outer.ratio

    in_decay = False
    if lead:
        in_decay = global_progress() >= outer.decay_start
    flag[3] = float(in_decay); dist.broadcast(flag, 0); in_decay = bool(flag[3].item())
    loader = Loader(args.data_decay if in_decay else args.data, args.micro_bs, c.seq,
                    args.data_rank + rank, args.data_world, loader_state, args.drop)
    val_sets = load_val(args.val, args.micro_bs * c.seq, args.val_per_source)
    bench = Bench(args.evalset, c.seq) if args.evalset else None
    last_beat = [time.time()]

    def watchdog():  # hung kernels left single-GPU workers stuck forever once; fail fast and let the supervisor resume
        while True:
            time.sleep(60)
            if time.time() - last_beat[0] > args.watchdog_min * 60:
                print(f"[{tag}] watchdog: no step for {args.watchdog_min} min, dumping stacks and exiting", flush=True)
                faulthandler.dump_traceback(all_threads=True)
                os._exit(3)
    threading.Thread(target=watchdog, daemon=True).start()
    if bench is not None and args.bench_at_start:
        tb = time.time()
        res = bench.run(model, c, rank, world, args.micro_bs)
        if rank == 0:
            print(json.dumps(dict(worker=args.worker_id, event="bench_at_start", step=step, bench=res,
                                  bench_avg=round(sum(res.values()) / len(res), 2), bench_s=round(time.time() - tb, 1))), flush=True)
        last_beat[0] = time.time()

    @torch.no_grad()
    def evaluate():
        """-> (mean loss over sources, {source: loss}); windows are split across this worker's ranks."""
        model.eval()
        n_tok = args.micro_bs * c.seq
        jobs = [(name, i) for name, v in val_sets.items() for i in range((len(v) - 1) // n_tok)]
        sums = torch.zeros(len(val_sets), 2, device="cuda")
        names = list(val_sets)
        for name, i in jobs[rank::world]:
            v = val_sets[name]
            buf = torch.from_numpy(v[i * n_tok:(i + 1) * n_tok + 1].astype(np.int64)).cuda()
            x, y = buf[:-1].view(args.micro_bs, c.seq), buf[1:].view(args.micro_bs, c.seq)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l, _ = model(x, y, make_masks(x, c))
            sums[names.index(name), 0] += l.float(); sums[names.index(name), 1] += 1
        for m in moes:
            m.load.zero_()
        if world > 1:
            dist.all_reduce(sums)
        model.train()
        per = {n: round((sums[j, 0] / sums[j, 1].clamp(min=1)).item(), 4) for j, n in enumerate(names)}
        return sum(per.values()) / len(per), per

    checkpoint_writer = CheckpointWriter() if lead else None

    def save_ckpt():
        r = outer.round - 1
        sd = dict(schema=2, model=model.state_dict(), opt_muon=opt_muon.state_dict(), opt_adam=opt_adam.state_dict(), step=step,
                  loader=loader.state(), outer_round=r, cfg=asdict(c), round_tokens=round_tokens,
                  consumed_tokens=consumed_tokens, outer_local=dict(ratio=outer.ratio, resid=outer.resid),
                  rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(), args=vars(args))
        worker_path = f"{args.out}/{tag}_r{r:06d}.pt"
        files = []
        if args.save_outer:
            files.append((outer.state_dict(), f"{args.out}/outer_r{r:06d}.pt"))
        files.append((sd, worker_path))
        # Never remove anything until the entire new checkpoint pair is durable.
        retire = [p for p in sorted(glob.glob(f"{args.out}/{tag}_r*.pt")) if p != worker_path]
        if args.save_outer:
            old_outer = sorted(set(glob.glob(f"{args.out}/outer_r*.pt")) | {f"{args.out}/outer_r{r:06d}.pt"})
            retire += old_outer[:-2]
        if args.async_checkpoint:
            copy_seconds = checkpoint_writer.submit(files, retire)
            print(f"[{tag}] checkpoint round {r} immutable CPU snapshot ready ({copy_seconds:.2f}s); publishing in background", flush=True)
        else:
            for payload,path in files:
                atomic_save(payload,path)
            for old in retire:
                try: os.remove(old)
                except FileNotFoundError: pass
            print(f"[{tag}] saved checkpoint round {r}", flush=True)

    log = open(f"{args.out}/log_{tag}.jsonl", "a") if lead else None

    def emit(rec):
        rec = dict(worker=args.worker_id, time=time.time(), **rec)
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()

    if lead:
        emit(dict(event="data", root=loader.root, reel=loader.reel, drop_files=loader.drop_files,
                  drop_docs=sum(len(v) for v in loader.drops.values()), val=args.val,
                  val_windows={n: (len(v) - 1) // (args.micro_bs * c.seq) for n, v in val_sets.items()}))
    tok_per_step = world * args.micro_bs * c.seq * args.accum
    t0, tok_since = time.time(), 0
    session_tokens = 0
    while args.max_steps < 0 or step < args.max_steps:
        # ---- outer-loop control (lead decides, group follows)
        flag.zero_()
        if lead:
            outer.raise_if_failed()
            checkpoint_writer.check()
            if checkpoint_writer.done.is_set() and checkpoint_writer.result is not None:
                emit(dict(event="checkpoint_committed", **checkpoint_writer.result))
                checkpoint_writer.result = None
            if outer.pending is not None and outer.ready.is_set():
                flag[0] = 1
            due = time.time() >= args.t0 + (outer.round + 1) * args.sync_min * 60
            if outer.pending is None and due and flag[0] == 0:
                flag[1] = 1
            flag[3] = float(global_progress() >= outer.decay_start)
        if world > 1:
            dist.broadcast(flag, 0)
        if flag[0]:
            if lead:
                outer.apply()
                for e in outer.log:
                    emit(dict(outer=e))
                outer.log.clear()
                flag[2] = float(outer.finished)
            if world > 1:
                for p in list(model.parameters()) + [m.bias for m in moes]:
                    dist.broadcast(p.data, 0)
                dist.broadcast(flag, 0)
            if lead and (outer.round - 1) % args.ckpt_rounds == 0:
                save_ckpt()
            if args.worker_id == 0:
                vl, per = evaluate()
                if lead:
                    emit(dict(round=outer.round - 1, val_after_merge=round(vl, 4), val_by_source=per))
            if bench is not None and (outer.round - 1) % args.bench_every == 0:
                tb = time.time()
                res = bench.run(model, c, rank, world, args.micro_bs)
                if lead:
                    emit(dict(round=outer.round - 1, bench=res, bench_avg=round(sum(res.values()) / len(res), 2), bench_s=round(time.time() - tb, 1)))
            last_beat[0] = time.time()
            if flag[2]:
                if lead:  # final model = theta_global after the last merged round
                    names = [n for n, _ in model.named_parameters()] + [f"blocks.{i}.ffn.bias" for i, b in enumerate(model.blocks) if b.is_moe]
                    final = {n: v.clone() for n, (_, v) in zip(names, outer._views(outer.theta))}
                    torch.save(dict(weights=final, cfg=asdict(c)), f"{args.out}/keyframe_final.pt")
                    emit(dict(event="finished", global_tokens_B=round(outer.global_tokens / 1e9, 3)))
                break
        if flag[1]:
            if lead:
                decay_now = os.path.exists(f"{args.out}/DECAY_NOW")
                outer.start_round(round_tokens, decay_now)
            round_tokens = 0.0
        if bool(flag[3]) != in_decay:
            in_decay = bool(flag[3])
            if os.path.realpath(loader.root) != os.path.realpath(args.data_decay):
                loader = Loader(args.data_decay, args.micro_bs, c.seq, args.data_rank + rank, args.data_world, drop=args.drop)
            if lead:
                emit(dict(event="cooldown: switched to annealing mix", step=step))

        # ---- LR: local warmup x global WSD
        gp = global_progress() if lead else 0.0
        if lead:
            if gp < outer.decay_start:
                f_glob = 1.0
            else:
                f_glob = max(0.0, 1 - (gp - outer.decay_start) / max(1.0, outer.total_tokens - outer.decay_start))
            lrf = torch.tensor([min(1.0, (step + 1) / args.warmup) * f_glob], device="cuda")
        else:
            lrf = torch.zeros(1, device="cuda")
        if world > 1:
            dist.broadcast(lrf, 0)
        f = lrf.item()
        for g in opt_muon.param_groups + opt_adam.param_groups:
            g["lr"] = g["base_lr"] * f
        for g in opt_muon.param_groups:
            g["momentum"] = 0.85 + 0.10 * min(1.0, step / 300)

        # ---- full optimizer-step profile, separate from normal throughput windows
        prof = None
        if step == args.profile_step:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            prof.__enter__()
        scope = torch.profiler.record_function if prof is not None else lambda _: contextlib.nullcontext()
        # ---- inner step
        loss_acc = torch.zeros((), device="cuda")
        for mi in range(args.accum):
            with scope("video_model/data_and_masks"):
                x, y = loader.next()
                masks = make_masks(x, c)
            sync = (mi == args.accum - 1) or world == 1
            with (contextlib.nullcontext() if sync else ddp.no_sync()):
                with scope("video_model/forward"), torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, aux = ddp(x, y, masks, ckpt_layers=args.ckpt_layers)
                with scope("video_model/backward"):
                    ((loss + aux) / args.accum).backward()
            loss_acc += loss.detach() / args.accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):  # skip this update (grads are all-reduced, so every rank agrees) instead of crashing
            opt_muon.zero_grad(set_to_none=args.zero_grad_none); opt_adam.zero_grad(set_to_none=args.zero_grad_none)
            for m in moes:
                m.load.zero_()
            if lead:
                emit(dict(event="skipped non-finite step", step=step, gnorm=str(gn.item())))
            last_beat[0] = time.time()
            continue
        with scope("video_model/optimizer"):
            opt_muon.step(); opt_adam.step()
        opt_muon.zero_grad(set_to_none=args.zero_grad_none); opt_adam.zero_grad(set_to_none=args.zero_grad_none)
        with torch.no_grad():
            loads = torch.stack([m.load for m in moes])
            if world > 1:
                dist.all_reduce(loads)
            imb = (loads.max(1).values / loads.mean(1)).mean()
            for m, l in zip(moes, loads):
                m.bias.add_(2e-3 * torch.sign(l.mean() - l))
                m.bias.sub_(m.bias.mean())  # top-k is shift-invariant; keep the bias centered instead of drifting
                m.load.zero_()
        if prof is not None:
            torch.cuda.synchronize()
            prof.__exit__(None, None, None)
            prof.export_chrome_trace(f"{args.out}/video_model_profile_{tag}_{step}_rank{rank}.json")
            if lead:
                with open(f"{args.out}/video_model_profile_{tag}_{step}.txt", "w") as fprof:
                    fprof.write(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=60))
        step += 1
        last_beat[0] = time.time()
        tok_since += tok_per_step
        round_tokens += tok_per_step
        consumed_tokens += tok_per_step
        session_tokens += tok_per_step
        if lead and step % 20 == 0:
            cleanup_shards(loader.root, f"{args.worker_id}", args.n_local_workers, loader.shard)

        if step % 10 == 0:
            if world > 1:
                dist.all_reduce(loss_acc, op=dist.ReduceOp.AVG)
            torch.cuda.synchronize()
            dt = time.time() - t0
            tps = tok_since / dt
            if lead:
                emit(dict(step=step, loss=round(loss_acc.item(), 4), gnorm=round(gn.item(), 3), lr=round(f * args.lr, 6),
                          tok_s=int(tps), mfu=round(tps * flops_per_tok / (world * peak), 3), imbalance=round(imb.item(), 3),
                          worker_tokens=consumed_tokens, session_e2e_tok_s=int(session_tokens / (time.time() - boot_time)),
                          run_e2e_tok_s=int(consumed_tokens / (time.time() - args.t0)),
                          confirmed_global_B=round(outer.global_tokens / 1e9, 3),
                          global_B=round(gp / 1e9, 3), round=outer.round, decay=in_decay, mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1)))
            t0, tok_since = time.time(), 0
        if step % args.eval_every == 0:
            vl, per = evaluate()
            if lead:
                emit(dict(step=step, val_loss=round(vl, 4), val_by_source=per))
            t0, tok_since = time.time(), 0
    if lead:
        checkpoint_writer.wait()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
