"""Epode Saga 7B on an Apple-silicon laptop (16 GB): batched generation with a key/value cache.

Weights: saga7b_*.q8.pt (q8.py): MoE expert matrices in int8 with one scale per output row, everything else fp16 / fp32.
The forward pass follows modeling_epode.py line by line (fp32 residual stream, fp32 norms and router, RoPE, grouped
key/value heads, gated attention output, value residual from layer 0, top-k routing with the balancing bias, shared
expert, soft-capped logits). Differences, all on purpose: attention and the experts are computed in fp32 (the server
uses bf16), expert weights are de-quantized only for the experts a step actually routes to, and all prompts run in one
left-padded batch (positions and masks make padding invisible to the real tokens).
"""
import json, math, os, time
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = torch.finfo(torch.float32).eps


class Saga:
    def __init__(self, weights, cfg=HERE + '/config.json', tok=HERE + '/tokenizer.json', device='mps'):
        self.c = c = json.load(open(cfg)); self.dev = device; t0 = time.time()
        ck = torch.load(weights, map_location='cpu', mmap=True, weights_only=False)
        self.p = {k: v.to(device) for k, v in ck['fp'].items()}                      # fp16 matrices, fp32 norms / router / bias
        self.q = {k: v.to(device) for k, v in ck['q'].items()}                       # int8 (E, rows, cols)
        self.s = {k: v.to(device) for k, v in ck['scale'].items()}                   # fp32 (E, rows, 1)
        self.meta = ck.get('meta'); del ck
        self.tok = Tokenizer.from_file(tok); self.eot = self.tok.token_to_id('<|eot|>')
        self.inv = 1.0 / (c['rope_theta'] ** (torch.arange(0, c['head_dim'], 2, device=device).float() / c['head_dim']))
        self.is_global = [(l % c['global_every'] == c['global_every'] - 1) or l == c['n_layer'] - 1 for l in range(c['n_layer'])]
        self.load_s = time.time() - t0

    # ---- pieces of modeling_epode.py
    @staticmethod
    def rms(x, w):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w

    @staticmethod
    def lin(x, w):
        return F.linear(x.to(w.dtype), w)

    def rope(self, x, pos):                                   # x (B, T, H, D), pos (B, T)
        f = pos.float()[..., None] * self.inv
        cos, sin = f.cos()[:, :, None], f.sin()[:, :, None]
        x1, x2 = x.float().chunk(2, -1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)

    def attn(self, l, x, pos, mask, v1, K, V, past):
        c, p = self.c, self.p; B, T = x.shape[:2]; H, G, hd = c['n_head'], c['n_kv'], c['head_dim']; pre = f'blocks.{l}.attn.'
        q, g = self.lin(x, p[pre + 'wqg.weight']).split(H * hd, -1)
        k, v = self.lin(x, p[pre + 'wkv.weight']).split(G * hd, -1)
        q = self.rope(self.rms(q.view(B, T, H, hd), p[pre + 'qn.weight']), pos)
        k = self.rope(self.rms(k.view(B, T, G, hd), p[pre + 'kn.weight']), pos)
        v = v.view(B, T, G, hd).float()
        if v1 is None: v1 = v
        else: v = torch.lerp(v, v1, p[pre + 'lam'].float())
        K[l][:, :, past:past + T] = k.transpose(1, 2).to(K[l].dtype); V[l][:, :, past:past + T] = v.transpose(1, 2).to(V[l].dtype)
        S = past + T; r = H // G
        ka = K[l][:, :, :S].float().repeat_interleave(r, 1); va = V[l][:, :, :S].float().repeat_interleave(r, 1)   # (B, H, S, hd)
        att = (q.transpose(1, 2) @ ka.transpose(-1, -2)) / math.sqrt(hd)
        att = att.masked_fill(~mask, float('-inf')).softmax(-1)
        y = (att @ va).transpose(1, 2).reshape(B, T, H * hd) * torch.sigmoid(g.float())
        return self.lin(y, p[pre + 'wo.weight']).float(), v1

    def mlp(self, x, w13, w2):
        a, b = self.lin(x, w13).chunk(2, -1)
        return self.lin(F.silu(a) * b, w2)

    def moe(self, l, x):
        c, p = self.c, self.p; shp = x.shape; x = x.reshape(-1, shp[-1]); pre = f'blocks.{l}.ffn.'; k = c['top_k']
        scores = torch.sigmoid(F.linear(x, p[pre + 'router'].float()))
        idx = torch.topk(scores + p[pre + 'bias'].float(), k, dim=-1).indices
        w = scores.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
        flat = idx.reshape(-1).cpu(); order = torch.argsort(flat, stable=True)             # (token, expert) pairs grouped by expert
        tok = torch.arange(x.size(0)).repeat_interleave(k)[order].to(x.device); ws = w.reshape(-1)[order.to(x.device)]
        counts = torch.bincount(flat, minlength=c['n_exp']).tolist()
        xs = x[tok]; outs = []; o = 0
        q13, s13, q2, s2 = self.q[pre + 'w13'], self.s[pre + 'w13'], self.q[pre + 'w2'], self.s[pre + 'w2']
        for e, n in enumerate(counts):
            if not n: continue
            a, b = F.linear(xs[o:o + n], q13[e].float() * s13[e]).chunk(2, -1)
            outs.append(F.linear(F.silu(a) * b, q2[e].float() * s2[e])); o += n
        y = torch.zeros_like(x).index_add_(0, tok, torch.cat(outs) * ws[:, None])
        y = y + self.mlp(x, p[pre + 'shared.w13.weight'], p[pre + 'shared.w2.weight']).float()
        return y.view(shp)

    def forward(self, ids, pos, mask_g, mask_l, K, V, past):
        """ids (B, T) new tokens, pos (B, T), masks (B, 1, T, past+T) bool, caches filled up to `past`. Returns last-token logits."""
        c, p = self.c, self.p
        x = F.embedding(ids, p['emb.weight']).float() * (c['d'] ** .5); v1 = None
        for l in range(c['n_layer']):
            pre = f'blocks.{l}.'
            a, v1 = self.attn(l, self.rms(x, p[pre + 'n1.weight']), pos, mask_g if self.is_global[l] else mask_l, v1, K, V, past)
            x = x + a; h = self.rms(x, p[pre + 'n2.weight'])
            x = x + (self.moe(l, h) if l >= c['n_dense'] else self.mlp(h, p[pre + 'ffn.w13.weight'], p[pre + 'ffn.w2.weight']).float())
        x = self.rms(x[:, -1], p['norm.weight'])
        logits = self.lin(x, p['emb.weight']).float()
        return c['softcap'] * torch.tanh(logits / c['softcap'])

    # ---- batched decoding with the decoding rules of gen7b50.py
    @torch.no_grad()
    def generate(self, prompts, sample, max_new=160, stop='\n\n\n', temperature=0.7, top_p=0.9, rep=1.15, rep_window=64, seed=1234, log=None):
        """prompts: list of str; sample: list of bool (same length). Returns list of str and timing."""
        c, dev = self.c, self.dev; B = len(prompts)
        enc = [[self.eot] + self.tok.encode(t, add_special_tokens=False).ids for t in prompts]; T0 = max(map(len, enc)); Smax = T0 + max_new
        ids = torch.full((B, T0), self.eot, dtype=torch.long); am = torch.zeros(B, Smax, dtype=torch.bool)
        for i, e in enumerate(enc): ids[i, T0 - len(e):] = torch.tensor(e); am[i, T0 - len(e):] = True        # left padding; later positions are real
        ids, am = ids.to(dev), am.to(dev); n_real = torch.tensor([len(e) for e in enc], device=dev)
        G, hd = c['n_kv'], c['head_dim']
        K = [torch.zeros(B, G, Smax, hd, dtype=torch.float16, device=dev) for _ in range(c['n_layer'])]; V = [torch.zeros_like(k) for k in K]
        qp = torch.arange(T0, device=dev)[:, None]; kp = torch.arange(T0, device=dev)[None, :]
        causal = (kp <= qp)[None, None] & am[:, None, None, :T0]; local = causal & (qp - kp < c['window'])[None, None]
        diag = (kp == qp)[None, None]; fix = lambda m: m | (diag & ~m.any(-1, keepdim=True))                    # a padded query row sees itself (no NaN)
        pos = (am[:, :T0].long().cumsum(-1) - 1).clamp(min=0)
        t0 = time.time(); logits = self.forward(ids, pos, fix(causal), fix(local), K, V, 0); t_pre = time.time() - t0
        out = [[] for _ in range(B)]; done = [False] * B; smp = torch.tensor(sample, device=dev)
        gen = torch.Generator(); gen.manual_seed(seed); past = T0; t1 = time.time(); steps = 0
        for step in range(max_new):
            nxt = logits.argmax(-1)
            if smp.any():
                rows = smp.nonzero().flatten(); lg = logits[rows].clone()
                recent = torch.full((len(rows), rep_window), -1, dtype=torch.long)
                for j, i in enumerate(rows.tolist()):
                    r = out[i][-rep_window:]
                    if r: recent[j, :len(r)] = torch.tensor(r)
                recent = recent.to(dev); valid = recent >= 0; ridx = recent.clamp(min=0)
                val = lg.gather(1, ridx); val = torch.where(val > 0, val / rep, val * rep)
                lg = lg.scatter(1, ridx, torch.where(valid, val, lg.gather(1, ridx)))
                p = torch.softmax(lg / temperature, -1); sp, si = p.topk(4096, dim=-1); sp, si = sp.cpu(), si.cpu()
                keep = (sp.cumsum(-1) - sp) < top_p; sp = sp * keep
                pick = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=gen)
                nxt[rows] = si.gather(1, pick).flatten().to(dev)
            nl = nxt.tolist(); tails = []
            for i in range(B):
                if done[i]: continue
                if nl[i] == self.eot: done[i] = True; continue
                out[i].append(nl[i]); tails.append(i)
            dec = self.tok.decode_batch([out[i][-12:] for i in tails]) if tails else []
            for i, t in zip(tails, dec):
                if stop in t: done[i] = True
            steps += 1
            if all(done) or step == max_new - 1: break
            n_real = n_real + 1; am[:, past] = True
            mask = am[:, None, None, :past + 1]; lmask = mask & ((past - torch.arange(past + 1, device=dev)) < c['window'])[None, None, None]
            logits = self.forward(nxt[:, None], (n_real - 1)[:, None], mask, lmask, K, V, past); past += 1
            if log and steps % 20 == 0: log(f'  step {steps}: {sum(done)} of {B} finished, {(time.time() - t1) / steps:.2f} s per step')
        t_dec = time.time() - t1
        texts = [self.tok.decode(o).split(stop)[0] for o in out]
        return texts, dict(prompt_tokens=sum(map(len, enc)), new_tokens=sum(map(len, out)), prefill_s=round(t_pre, 2), decode_s=round(t_dec, 2), steps=steps,
                           tokens_per_s=round(sum(map(len, out)) / max(t_dec, 1e-9), 1), s_per_step=round(t_dec / max(steps, 1), 3))
