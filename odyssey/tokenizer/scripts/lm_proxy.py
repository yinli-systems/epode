"""Tokenizer-fair quality proxy: an identical small GPT (d768, 12 layers, ctx 1024 tokens, tied embeddings, RoPE, SwiGLU) is trained
for ONE epoch over the same bytes (corpus/lm_train.jsonl, tokenised by lm_tokenize.py) with every tokenizer, then held-out
bits-per-byte is measured per domain: sum of token NLL (incl. the first token, conditioned on the separator) / (bytes * ln 2).
Only the vocabulary (embedding rows) and hence the number of tokens/steps differ between runs.
usage: lm_proxy.py <name> [seed]   (run under: flock /opt/pretrain_next/.gpu_lock)"""
import json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = '/opt/pretrain_next/tokenizer'
name = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
C = f'{ROOT}/cache/lm/{name}'; meta = json.load(open(f'{C}/meta.json'))
DM, L, NH, FF, CTX, BS, LR, WD = 768, 12, 12, 2048, 1024, 64, 2e-3, 0.1
torch.manual_seed(seed); np.random.seed(seed)
dev = 'cuda'
data = np.fromfile(f'{C}/train.u32', dtype=np.uint32).astype(np.int64)
held = np.load(f'{C}/held.npz')
V = int(max(meta['vocab'], data.max() + 1, max(held[k].max() + 1 for k in held.files if k.endswith('__ids') and held[k].size)))
V = (V + 127) // 128 * 128


def rope(T, hd):
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=dev).float() / hd)); t = torch.arange(T, device=dev).float()
    f = torch.outer(t, inv); return f.cos()[None, None], f.sin()[None, None]


class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.n1 = nn.RMSNorm(DM); s.n2 = nn.RMSNorm(DM)
        s.qkv = nn.Linear(DM, 3 * DM, bias=False); s.o = nn.Linear(DM, DM, bias=False)
        s.up = nn.Linear(DM, 2 * FF, bias=False); s.down = nn.Linear(FF, DM, bias=False)

    def forward(s, x, cs):
        B, T, _ = x.shape; hd = DM // NH
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, NH, hd).permute(2, 0, 3, 1, 4)
        cos, sin = cs
        def rot(z):
            z1, z2 = z[..., ::2], z[..., 1::2]
            return torch.stack((z1 * cos - z2 * sin, z1 * sin + z2 * cos), -1).flatten(-2)
        q, k = rot(q), rot(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, DM)
        x = x + s.o(y)
        a, b = s.up(s.n2(x)).chunk(2, -1)
        return x + s.down(F.silu(a) * b)


class GPT(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(V, DM); s.blocks = nn.ModuleList(Block() for _ in range(L)); s.nf = nn.RMSNorm(DM)
        nn.init.normal_(s.emb.weight, std=0.02)
        for b in s.blocks:
            for m in (b.qkv, b.up): nn.init.normal_(m.weight, std=0.02)
            for m in (b.o, b.down): nn.init.normal_(m.weight, std=0.02 / math.sqrt(2 * L))

    def forward(s, idx):
        cs = rope(idx.shape[1], DM // NH); x = s.emb(idx)
        for b in s.blocks: x = b(x, cs)
        return F.linear(s.nf(x), s.emb.weight)


model = GPT().to(dev)
nonemb = sum(p.numel() for n, p in model.named_parameters() if 'emb' not in n)
opt = torch.optim.AdamW([{'params': [p for p in model.parameters() if p.dim() >= 2], 'weight_decay': WD},
                         {'params': [p for p in model.parameters() if p.dim() < 2], 'weight_decay': 0.0}], lr=LR, betas=(0.9, 0.95), fused=True)
cmodel = torch.compile(model)
nseq = (len(data) - 1) // CTX; steps = nseq // BS; warm = max(50, steps // 20)
perm = np.random.permutation(nseq)
log = open(f'{C}/train_log_s{seed}.txt', 'w'); t0 = time.time()
print(f'START {name} V={V} nonemb={nonemb/1e6:.1f}M tokens={len(data)} steps={steps}', file=log, flush=True)
for step in range(steps):
    lr = LR * min(1, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, step / steps))))
    for g in opt.param_groups: g['lr'] = lr
    rows = perm[step * BS:(step + 1) * BS]
    idx = torch.from_numpy(np.stack([data[r * CTX:r * CTX + CTX + 1] for r in rows])).to(dev, non_blocking=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = cmodel(idx[:, :-1])
    loss = F.cross_entropy(logits.float().view(-1, V), idx[:, 1:].reshape(-1))
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    if step % 100 == 0 or step == steps - 1:
        print(f'step {step} loss {loss.item():.4f} lr {lr:.2e} {time.time()-t0:.0f}s', file=log, flush=True)
train_s = time.time() - t0
# held-out bits per byte
model.eval(); res = {}
sep = meta['sep']
with torch.no_grad():
    for k in held.files:
        if not k.endswith('__ids'): continue
        d = k[:-5]; ids, lens, nb = held[k].astype(np.int64), held[d + '__lens'], held[d + '__bytes']
        nll, off = 0.0, 0
        for n in lens:
            doc = np.concatenate([[sep], ids[off:off + n]]); off += n
            for s0 in range(0, len(doc) - 1, CTX):
                chunk = torch.from_numpy(doc[s0:s0 + CTX + 1]).to(dev)[None]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lg = model(chunk[:, :-1])
                nll += F.cross_entropy(lg.float()[0], chunk[0, 1:], reduction='sum').item()
        res[d] = round(nll / (nb.sum() * math.log(2)), 5)
out = dict(name=name, seed=seed, V=V, nonemb_M=round(nonemb / 1e6, 1), emb_M=round(V * DM / 1e6, 1), train_tokens=len(data), steps=steps,
           train_bytes=meta['train_bytes'], final_loss=round(loss.item(), 4), train_s=round(train_s), bpb=res)
json.dump(out, open(f'{ROOT}/results/lm_proxy_{name}_s{seed}.json', 'w'), indent=1)
print('LM_PROXY_DONE', json.dumps(out), file=log, flush=True); print('LM_PROXY_DONE', name, round(train_s), 's')
