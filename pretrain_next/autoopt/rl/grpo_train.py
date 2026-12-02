"""GRPO on an Epode base model, one MIG slice. GSM8K train (2-shot "Question/Answer" format), G sampled rollouts per prompt
(fast inference paths, no_grad), one on-policy update per batch (torch autograd path), fp32 master weights + AdamW (bf16
weights alone would swallow 1e-6 updates), KL to the frozen start model (k3), checkpoints every --save steps.

Reward per completion (text cut at the next "\n\nQuestion:"):
  +1.0 final answer correct, +0.1 "#### <n>" format, -0.2 no clean stop within max_new (rambling),
  -0.2 heavy repetition (distinct 4-gram ratio < 0.5).
"""
import argparse, json, os, re, sys, time, random, shutil

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--steps', type=int, default=400)
ap.add_argument('--prompts', type=int, default=8)
ap.add_argument('--G', type=int, default=8)
ap.add_argument('--max_new', type=int, default=256)
ap.add_argument('--mb', type=int, default=8)
ap.add_argument('--lr', type=float, default=1e-6)
ap.add_argument('--beta', type=float, default=0.04)
ap.add_argument('--save', type=int, default=100)
ap.add_argument('--lm_coef', type=float, default=0.0)   # CE on ref-model free-running samples (= KL(ref||policy) on general text)
ap.add_argument('--lm_pool', type=int, default=1024)
ap.add_argument('--lm_mb', type=int, default=8)
ap.add_argument('--init', default=None)          # resume: policy weights from this dir (ref, LM pool stay = --model)
ap.add_argument('--start_step', type=int, default=0)
ap.add_argument('--temp', type=float, default=1.0)
ap.add_argument('--skip_zero', action='store_true')   # drop groups whose G rewards are all equal (no signal)
A = ap.parse_args()
os.environ['EPODE_MOE_GROUPED'] = '0'

import torch, torch.nn.functional as F            # noqa: E402
import pandas as pd                                # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: E402

os.makedirs(A.out, exist_ok=True)
torch.manual_seed(0); random.seed(0)
tok = AutoTokenizer.from_pretrained(A.model, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(A.init or A.model, trust_remote_code=True, dtype=torch.bfloat16).cuda()
ref = AutoModelForCausalLM.from_pretrained(A.model, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
for p in ref.parameters():
    p.requires_grad_(False)
mod = sys.modules[type(model).__module__]
FAST = dict(FAST_GEN=False, FUSED_PREFILL=True, MOE_FUSED=True, FUSED_STEP=False, MOE_BMM_MAX=0)
SLOW = dict(FAST_GEN=False, FUSED_PREFILL=False, MOE_FUSED=False, FUSED_STEP=False, MOE_BMM_MAX=0)


def paths(d):
    for k, v in d.items():
        setattr(mod, k, v)


params = [p for p in model.parameters() if p.requires_grad]
master = [p.detach().float().clone().requires_grad_(True) for p in params]
opt = torch.optim.AdamW(master, lr=A.lr, betas=(0.9, 0.99), weight_decay=0.0)

df = pd.read_parquet([os.path.join(r, f) for r, _, fs in os.walk('/opt/hf_home/hub/datasets--gsm8k') for f in fs
                      if f.startswith('train') and f.endswith('.parquet')][0])
shots = ''.join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in zip(df.question[:2], df.answer[:2]))
data = list(zip(df.question[2:], df.answer[2:]))
random.shuffle(data)
NUM = re.compile(r'-?\d[\d,]*\.?\d*')


def reward(text, gold, stopped):
    g = gold.split('####')[-1].strip().replace(',', '')
    m = re.search(r'####\s*(-?[\d,\.]+)', text)
    pred = (m.group(1) if m else (NUM.findall(text) or [''])[-1]).replace(',', '').rstrip('.')
    r = (1.0 if pred == g else 0.0) + (0.1 if m else 0.0) - (0.0 if stopped else 0.2)
    w = text.split()
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    if len(grams) >= 8 and len(set(grams)) / len(grams) < 0.5:
        r -= 0.2
    return r


def tok_logp(m, ids, att):
    out = m(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    return torch.gather(F.log_softmax(out, -1), 2, ids[:, 1:, None])[..., 0]


def save(step):
    d = os.path.join(A.out, f'step_{step}')
    model.save_pretrained(d, safe_serialization=True)
    for f in os.listdir(A.model):
        if f.endswith('.py') or f.startswith('tokenizer') or f == 'generation_config.json':
            shutil.copy(os.path.join(A.model, f), d)
    print('SAVED', d, flush=True)


tok.padding_side = 'left'
pool = None
if A.lm_coef > 0:      # general-text anchor: the start model's own unconditional samples (no eval data, no extra corpus)
    paths(FAST)
    bos = tok.bos_token_id if tok.bos_token_id is not None else (tok.eos_token_id or 0)
    chunks = []
    with torch.no_grad():
        for i in range(0, A.lm_pool, 64):
            x = torch.full((64, 1), bos, device='cuda')
            chunks.append(ref.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=256, min_new_tokens=256,
                                       do_sample=True, temperature=1.0, top_p=1.0, pad_token_id=0, eos_token_id=None).cpu())
    pool = torch.cat(chunks)
    print('lm pool', tuple(pool.shape), flush=True)
pad = tok.pad_token_id if tok.pad_token_id is not None else 0
logf = open(os.path.join(A.out, 'train_log.jsonl'), 'a')
torch.cuda.reset_peak_memory_stats()
for step in range(A.start_step, A.steps):
    batch = [data[(step * A.prompts + i) % len(data)] for i in range(A.prompts)]
    enc = tok([shots + f"Question: {q}\nAnswer:" for q, _ in batch], return_tensors='pt', padding=True).to('cuda')
    t0 = time.time()
    model.eval(); paths(FAST)
    with torch.no_grad():
        gen = model.generate(input_ids=enc.input_ids.repeat_interleave(A.G, 0),
                             attention_mask=enc.attention_mask.repeat_interleave(A.G, 0), max_new_tokens=A.max_new,
                             do_sample=True, temperature=A.temp, top_p=1.0, pad_token_id=pad, eos_token_id=tok.eos_token_id)
    plen = enc.input_ids.size(1)
    comp = gen[:, plen:]
    texts = tok.batch_decode(comp, skip_special_tokens=True)
    att = torch.cat([enc.attention_mask.repeat_interleave(A.G, 0), torch.ones_like(comp)], 1)
    R = []
    for i, t in enumerate(texts):
        cut = t.find('\n\nQuestion:')
        stopped = cut >= 0 or (tok.eos_token_id is not None and (comp[i] == tok.eos_token_id).any().item())
        if cut >= 0:
            n = len(tok(t[:cut], add_special_tokens=False).input_ids)
            att[i, plen + n + 1:] = 0          # keep the first "\n" as the stop signal
            t = t[:cut]
        R.append(reward(t, batch[i // A.G][1], stopped))
    R = torch.tensor(R, device='cuda')
    Rg = R.view(A.prompts, A.G)
    adv = ((Rg - Rg.mean(1, keepdim=True)) / (Rg.std(1, keepdim=True) + 1e-4)).view(-1)
    keep = (Rg.std(1) > 1e-6).repeat_interleave(A.G) if A.skip_zero else torch.ones_like(adv, dtype=torch.bool)
    n_live = int(keep.view(A.prompts, A.G)[:, 0].sum())
    paths(SLOW)                                   # ref and policy log-probs on the same (autograd) path
    with torch.no_grad():
        lref = torch.cat([tok_logp(ref, gen[i:i + A.mb], att[i:i + A.mb]) for i in range(0, gen.size(0), A.mb)])
    t_roll = time.time() - t0
    t1 = time.time()
    model.train(); paths(SLOW)
    mask = att[:, 1:].clone(); mask[:, :plen - 1] = 0
    mask = mask * keep[:, None]
    ntok = mask.sum().clamp(min=1)
    kl_sum = 0.0
    for p in params:
        p.grad = None
    rows = keep.nonzero()[:, 0]
    gen, att, adv, lref, mask = gen[rows], att[rows], adv[rows], lref[rows], mask[rows]
    for i in range(0, gen.size(0), A.mb):
        lp = tok_logp(model, gen[i:i + A.mb], att[i:i + A.mb])
        m = mask[i:i + A.mb]
        d = lref[i:i + A.mb] - lp
        kl = torch.exp(d) - d - 1
        loss = ((-lp * adv[i:i + A.mb, None] + A.beta * kl) * m).sum() / ntok
        loss.backward()
        kl_sum += (kl * m).sum().item()
    lm_l = 0.0
    if pool is not None:
        xb = pool[torch.randint(0, pool.size(0), (A.lm_mb,))].cuda()
        out = model(input_ids=xb).logits[:, :-1].float()
        ce = F.cross_entropy(out.reshape(-1, out.size(-1)), xb[:, 1:].reshape(-1))
        (A.lm_coef * ce).backward(); lm_l = ce.item(); del out
    for mp, p in zip(master, params):
        mp.grad = p.grad.float() if p.grad is not None else None
    gn = torch.nn.utils.clip_grad_norm_(master, 1.0).item() if (rows.numel() or pool is not None) else 0.0
    if rows.numel() or pool is not None:
        opt.step()
    with torch.no_grad():
        for mp, p in zip(master, params):
            p.copy_(mp)
    t_train = time.time() - t1
    rec = dict(step=step, acc=(R >= 1).float().mean().item(), reward=R.mean().item(),
               len=(att[:, plen:].sum(1).float().mean().item() if rows.numel() else 0.0), live=n_live, lm=lm_l, kl=kl_sum / ntok.item(), gnorm=gn,
               t_roll=round(t_roll, 1), t_train=round(t_train, 1), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    logf.write(json.dumps(rec) + '\n'); logf.flush()
    if step % 10 == 0:
        print(json.dumps(rec), flush=True)
    if (step + 1) % A.save == 0:
        save(step + 1)
print('TRAIN_DONE', flush=True)
