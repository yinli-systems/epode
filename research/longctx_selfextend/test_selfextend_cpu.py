#!/usr/bin/env python3
"""CPU tests of the Self-Extend mode in modeling_epode.py (tiny random Epode with the real architecture code).

Contract tested:
  T1 lossless: every call whose total length <= threshold gives logits bit-identical (torch.equal) to self-extend off,
     both for a plain forward and step by step with a cache that is already in raw-key mode (generation announced long);
  T2 cache consistency beyond the threshold: incremental decoding with the raw-key cache == one full forward;
  T3 with G = 1 the self-extend attention reduces to ordinary attention (explicit path == SDPA path);
  T4 se_attention == a per-pair naive reference (exact positions if q-k < W, grouped positions otherwise);
  T5 left-padded batch == each sequence alone;
  T6 a cache filled in the normal mode is converted (inverse RoPE) and continues like a raw-key cache;
  T7 se_group keeps every grouped distance inside the trained length, and picks the smallest such G;
  T8 generate(): short request untouched (same tokens as self-extend off); long request runs through the SE path.
usage: python test_selfextend_cpu.py      (needs torch, transformers)
"""
import importlib.util, os, sys, types
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


cfgmod = load('configuration_epode', f'{HERE}/configuration_epode.py')
M = load('modeling_epode_se', f'{HERE}/modeling_epode.py')
from transformers.cache_utils import DynamicCache

torch.manual_seed(0)
L = 64          # "trained length" of the tiny model
cfg = cfgmod.EpodeConfig(vocab_size=320, d=64, n_layer=8, n_head=4, n_kv=2, head_dim=16, n_dense=2, dense_ff=128, n_exp=4,
                         moe_top_k=2, exp_ff=32, shared_ff=64, seq=L, window=16, global_every=4, rope_theta=1e4,
                         rope_theta_global=0.0, softcap=30.0)
model = M.EpodeForCausalLM(cfg).eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        if p.dim() >= 2:
            p.normal_(0, 0.08)
        elif n.endswith('lam'):
            p.fill_(0.5)
glob = [i for i, b in enumerate(model.blocks) if b.is_global]
results = []


def check(name, ok, detail=''):
    results.append((name, ok, detail)); print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))


def run(ids, se_on, **kw):
    os.environ['EPODE_SELF_EXTEND'] = '1' if se_on else '0'
    with torch.no_grad():
        return model(input_ids=ids, **kw)


def maxdiff(a, b):
    return (a - b).abs().max().item()


ids = torch.randint(1, 320, (1, 220))
os.environ['EPODE_SE_WINDOW'] = '24'      # W < L; threshold defaults to L = 64

# T1a: plain forward, length <= threshold
a = run(ids[:, :60], False).logits; b = run(ids[:, :60], True).logits
check('T1a short forward bit-identical (T=60 <= 64)', torch.equal(a, b))
# T1b: step-by-step decode with a raw-key cache (long generation announced) while S <= threshold
model._se_expect_len = 500
c_off, c_on = DynamicCache(), DynamicCache()
same = True
x0 = ids[:, :40]
a = run(x0, False, past_key_values=c_off, use_cache=True).logits; b = run(x0, True, past_key_values=c_on, use_cache=True).logits
same &= torch.equal(a, b); raw = getattr(c_on, '_epode_se_raw', False)
for t in range(40, 64):
    a = run(ids[:, t:t + 1], False, past_key_values=c_off, use_cache=True).logits
    b = run(ids[:, t:t + 1], True, past_key_values=c_on, use_cache=True).logits
    same &= torch.equal(a, b)
model._se_expect_len = 0
check('T1b raw-key cache decode bit-identical up to S = 64', same and raw, f'raw cache={raw}')

# T2: beyond the threshold, incremental (raw cache) == full forward. generate() fixes G from the announced length (here
# 200 -> G of S=200); a plain forward of length 200 uses the same G, so the two must agree
full = run(ids[:, :200], True).logits
c = DynamicCache(); model._se_expect_len = 200
inc = [run(ids[:, :150], True, past_key_values=c, use_cache=True).logits[:, -1:]]
for t in range(150, 199):
    inc.append(run(ids[:, t:t + 1], True, past_key_values=c, use_cache=True).logits)
model._se_expect_len = 0
inc = torch.cat(inc, 1)
d = maxdiff(inc, full[:, 149:199])
check('T2 incremental == full forward beyond threshold (S up to 200)', d < 1e-4, f'max |diff| {d:.2e}')

# T3: G = 1 -> ordinary attention (explicit path vs SDPA path of the original model, which has no length limit)
orig_group = M.se_group
M.se_group = lambda S, W, L: 1
e = run(ids[:, :200], True).logits
M.se_group = orig_group
o = run(ids[:, :200], False).logits
d = maxdiff(e, o)
check('T3 G=1 explicit SE attention == SDPA attention', d < 1e-4, f'max |diff| {d:.2e}')

# T4: se_attention against a per-pair naive reference
B, T, S, H, HK, D, W, G = 1, 7, 30, 4, 2, 16, 6, 3
qr, kr = torch.randn(B, T, H, D), torch.randn(B, HK, S, D)
v = torch.randn(B, HK, S, D); kpos = torch.arange(S)[None]; pos = kpos[:, -T:]
mask = (kpos[:, None, :] <= pos[:, :, None])[:, None]
inv = M._rope(cfg, 1e4, 'cpu')
y = M.se_attention(qr, kr, v, pos, kpos, inv, mask, W, G, torch.float32, 4)
ref = torch.zeros_like(y)
for h in range(H):
    hk = h // (H // HK)
    for i in range(T):
        qi = int(pos[0, i]); sc = []
        for j in range(S):
            if j > qi: sc.append(float('-inf')); continue
            if qi - j < W: qp, kp = qi, j
            else: qp, kp = qi // G + W - W // G, j // G
            qv = M.apply_rope(qr[:, i:i + 1, h:h + 1], torch.tensor([[qp]]), inv)[0, 0, 0]
            kv = M.apply_rope(kr[:, hk:hk + 1, j:j + 1].transpose(1, 2), torch.tensor([[kp]]), inv)[0, 0, 0]
            sc.append(float(qv @ kv) * D ** -0.5)
        p = torch.tensor(sc).softmax(-1)
        ref[0, i, h] = p @ v[0, hk]
d = maxdiff(y, ref)
check('T4 se_attention == per-pair naive reference', d < 1e-5, f'max |diff| {d:.2e}')

# T5: left padding
x = ids[:, :180]; pad = 13
xp = torch.cat([torch.zeros(1, pad, dtype=torch.long), x[:, :180 - pad]], 1)
am = torch.cat([torch.zeros(1, pad, dtype=torch.long), torch.ones(1, 180 - pad, dtype=torch.long)], 1)
batch = torch.cat([x, xp]); bam = torch.cat([torch.ones(1, 180, dtype=torch.long), am])
lb = run(batch, True, attention_mask=bam).logits
l0 = run(x, True).logits; l1 = run(x[:, :180 - pad], True).logits
d = max(maxdiff(lb[0], l0[0]), maxdiff(lb[1, pad:], l1[0]))
check('T5 left-padded batch == each sequence alone', d < 1e-4, f'max |diff| {d:.2e}')

# T6: a cache filled in the normal mode (nothing announced) is converted by inverse RoPE once it grows past the threshold.
# Reference: the same token-by-token run with a raw-key cache from the start (tokens before the threshold attend normally
# in both, so a full forward is NOT the reference). G is forced so both runs use the same grouping.
os.environ['EPODE_SE_GROUP'] = '4'
def stepwise(announce):
    c = DynamicCache(); model._se_expect_len = announce
    out = [run(ids[:, :60], True, past_key_values=c, use_cache=True).logits[:, -1:]]
    raw_at_start = getattr(c, '_epode_se_raw', False)
    for t in range(60, 120):
        out.append(run(ids[:, t:t + 1], True, past_key_values=c, use_cache=True).logits)
    model._se_expect_len = 0
    return torch.cat(out, 1), raw_at_start, getattr(c, '_epode_se_raw', False)
a, raw0_a, raw1_a = stepwise(0)          # normal mode, converted at S = 65
r, raw0_r, _ = stepwise(120)             # raw-key cache from the start
os.environ['EPODE_SE_GROUP'] = ''
d = maxdiff(a, r)
check('T6 normal cache converted past the threshold == raw-key cache run', (not raw0_a) and raw1_a and raw0_r and d < 1e-4,
      f'max |diff| {d:.2e}')

# T7: group size
ok = True
for S_ in (65, 100, 1000, 4097, 18431, 18432, 50000):
    for W_, L_ in ((24, 64), (2048, 4096), (1024, 4096)):
        G_ = M.se_group(S_, W_, L_)
        ok &= (S_ - 1) // G_ + W_ - W_ // G_ < L_ and (G_ == 2 or (S_ - 1) // (G_ - 1) + W_ - W_ // (G_ - 1) >= L_)
check('T7 se_group: smallest G with every grouped distance < trained length', ok,
      f'Saga W=2048: 16k->G={M.se_group(16384, 2048, 4096)}, 32k->G={M.se_group(32768, 2048, 4096)}, 64k->G={M.se_group(65536, 2048, 4096)}')

# T8: generate
os.environ['EPODE_SELF_EXTEND'] = '0'
with torch.no_grad():
    g0 = model.generate(input_ids=ids[:, :30], max_new_tokens=20, do_sample=False, eos_token_id=None, pad_token_id=0)
os.environ['EPODE_SELF_EXTEND'] = '1'
with torch.no_grad():
    g1 = model.generate(input_ids=ids[:, :30], max_new_tokens=20, do_sample=False, eos_token_id=None, pad_token_id=0)
    g2 = model.generate(input_ids=ids[:, :120], max_new_tokens=30, do_sample=False, eos_token_id=None, pad_token_id=0)
ref_next = run(g2[:, :149], True).logits[:, -1].argmax(-1)
check('T8 generate: short call same tokens as SE off; long call consistent with full forward',
      torch.equal(g0, g1) and int(ref_next) == int(g2[0, 149]), f'long output length {g2.size(1)}')

# T9: the same lossless checks with the release dtype layout (bf16 matrices, fp32 norms / router / lam)
keep = ('norm', 'n1', 'n2', 'qn', 'kn', 'router', 'lam')
with torch.no_grad():
    for n_, p_ in model.named_parameters():
        if not any(k in n_.split('.') for k in keep):
            p_.data = p_.data.bfloat16()
a = run(ids[:, :64], False).logits; b = run(ids[:, :64], True).logits
c_off, c_on = DynamicCache(), DynamicCache(); model._se_expect_len = 500; same = torch.equal(a, b)
a = run(ids[:, :30], False, past_key_values=c_off, use_cache=True).logits; b = run(ids[:, :30], True, past_key_values=c_on, use_cache=True).logits
same &= torch.equal(a, b)
for t in range(30, 64):
    same &= torch.equal(run(ids[:, t:t + 1], False, past_key_values=c_off, use_cache=True).logits,
                        run(ids[:, t:t + 1], True, past_key_values=c_on, use_cache=True).logits)
model._se_expect_len = 0
long_ok = bool(torch.isfinite(run(ids[:, :220], True).logits).all())
check('T9 bf16 weights: short forward and raw-cache decode bit-identical; long forward finite', same and long_ok)

bad = [r for r in results if not r[1]]
print(f'\nSELFEXTEND_CPU {"OK" if not bad else "FAIL"}: {len(results) - len(bad)}/{len(results)}')
sys.exit(0 if not bad else 1)
