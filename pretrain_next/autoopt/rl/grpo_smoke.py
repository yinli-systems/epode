"""Minimal GRPO feasibility smoke on one MIG slice: GSM8K train prompts (2-shot, base model), G sampled rollouts per
prompt with the fast inference paths (no_grad), then a policy-gradient step with group-normalised advantages through the
torch (autograd) path. Optional LoRA. Reports peak memory, rollout / train seconds per step, reward trend. No checkpoint
is saved (feasibility only)."""
import argparse, json, os, re, sys, time, random

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--steps', type=int, default=20)
ap.add_argument('--prompts', type=int, default=8)
ap.add_argument('--G', type=int, default=8)
ap.add_argument('--max_new', type=int, default=256)
ap.add_argument('--mb', type=int, default=8)
ap.add_argument('--lr', type=float, default=1e-6)
ap.add_argument('--lora', type=int, default=0)        # rank; 0 = full fine-tune
ap.add_argument('--gc', action='store_true')          # gradient checkpointing per block
ap.add_argument('--out', required=True)
A = ap.parse_args()
os.environ['EPODE_MOE_GROUPED'] = '0'

import torch, torch.nn.functional as F            # noqa: E402
import pandas as pd                                # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: E402

torch.manual_seed(0); random.seed(0)
tok = AutoTokenizer.from_pretrained(A.model, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(A.model, trust_remote_code=True, dtype=torch.bfloat16).cuda()
mod = sys.modules[type(model).__module__]
FAST = dict(FAST_GEN=False, FUSED_PREFILL=True, MOE_FUSED=True, FUSED_STEP=False, MOE_BMM_MAX=0)   # sampling: no greedy graph
SLOW = dict(FAST_GEN=False, FUSED_PREFILL=False, MOE_FUSED=False, FUSED_STEP=False, MOE_BMM_MAX=0)


def paths(d):
    for k, v in d.items():
        setattr(mod, k, v)


if A.lora:   # Epode calls lin(x, m.weight) functionally, so wrap the weight itself: W' = W + B@A * (2) via parametrize
    import torch.nn.utils.parametrize as P

    class LoRA(torch.nn.Module):
        def __init__(s, o, i, r):
            super().__init__()
            s.A = torch.nn.Parameter(torch.randn(r, i, device='cuda', dtype=torch.bfloat16) / i ** .5)
            s.B = torch.nn.Parameter(torch.zeros(o, r, device='cuda', dtype=torch.bfloat16))

        def forward(s, W):
            return W + 2.0 * (s.B @ s.A)
    for p_ in model.parameters():
        p_.requires_grad_(False)
    n_l = 0
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and 'head' not in n:
            P.register_parametrization(m, 'weight', LoRA(*m.weight.shape, A.lora)); n_l += 1
    print('lora modules', n_l, flush=True)
if A.gc:
    base = model
    from torch.utils.checkpoint import checkpoint
    for b in base.blocks:
        f = b.forward
        b.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else f(*a, **k))(f)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=A.lr, betas=(0.9, 0.99), weight_decay=0.0)

df = pd.read_parquet([os.path.join(r, f) for r, _, fs in os.walk('/opt/hf_home/hub/datasets--gsm8k') for f in fs
                      if f.startswith('train') and f.endswith('.parquet')][0])
shots = ''.join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in zip(df.question[:2], df.answer[:2]))
data = list(zip(df.question[2:], df.answer[2:]))
random.shuffle(data)
NUM = re.compile(r'-?\d[\d,]*\.?\d*')


def reward(text, gold):
    text = text.split('\n\nQuestion:')[0]
    g = gold.split('####')[-1].strip().replace(',', '')
    m = re.search(r'####\s*(-?[\d,\.]+)', text)
    pred = m.group(1) if m else (NUM.findall(text) or [''])[-1]
    pred = pred.replace(',', '').rstrip('.')
    fmt = 0.1 if m else 0.0
    return (1.0 if pred == g else 0.0) + fmt


def logp(ids, att, plen):
    out = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    lp = torch.gather(F.log_softmax(out, -1), 2, ids[:, 1:, None])[..., 0]
    mask = att[:, 1:].clone(); mask[:, :plen - 1] = 0
    return lp, mask


log = []
tok.padding_side = 'left'
pad = tok.pad_token_id if tok.pad_token_id is not None else 0
torch.cuda.reset_peak_memory_stats()
for step in range(A.steps):
    batch = data[step * A.prompts:(step + 1) * A.prompts]
    prompts = [shots + f"Question: {q}\nAnswer:" for q, _ in batch]
    enc = tok(prompts, return_tensors='pt', padding=True).to('cuda')
    t0 = time.time()
    model.eval(); paths(FAST)
    with torch.no_grad():
        gen = model.generate(
            input_ids=enc.input_ids.repeat_interleave(A.G, 0), attention_mask=enc.attention_mask.repeat_interleave(A.G, 0),
            max_new_tokens=A.max_new, do_sample=True, temperature=1.0, top_p=1.0, pad_token_id=pad,
            eos_token_id=tok.eos_token_id)
    torch.cuda.synchronize(); t_roll = time.time() - t0
    plen = enc.input_ids.size(1)
    comp = gen[:, plen:]
    texts = tok.batch_decode(comp, skip_special_tokens=True)
    # cut each completion at the next "Question:" (the base model keeps writing few-shot items)
    att = torch.cat([enc.attention_mask.repeat_interleave(A.G, 0), torch.ones_like(comp)], 1)
    for i, t in enumerate(texts):
        cut = t.find('\n\nQuestion:')
        if cut >= 0:
            n = len(tok(t[:cut], add_special_tokens=False).input_ids)
            att[i, plen + n + 1:] = 0
    R = torch.tensor([reward(t, batch[i // A.G][1]) for i, t in enumerate(texts)], device='cuda')
    Rg = R.view(A.prompts, A.G)
    adv = ((Rg - Rg.mean(1, keepdim=True)) / (Rg.std(1, keepdim=True) + 1e-4)).view(-1)
    t1 = time.time()
    model.train(); paths(SLOW)
    opt.zero_grad(set_to_none=True)
    ntok = att[:, plen:].sum().clamp(min=1)
    for i in range(0, gen.size(0), A.mb):
        lp, m = logp(gen[i:i + A.mb], att[i:i + A.mb], plen)
        loss = -(lp * m * adv[i:i + A.mb, None]).sum() / ntok        # on-policy: ratio = 1, grad of ratio*A = grad logp * A
        loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    torch.cuda.synchronize(); t_train = time.time() - t1
    rec = dict(step=step, acc=(R >= 1).float().mean().item(), reward=R.mean().item(), comp_len=att[:, plen:].sum(1).float().mean().item(),
               t_roll=round(t_roll, 1), t_train=round(t_train, 1), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    log.append(rec); print(json.dumps(rec), flush=True)
json.dump(dict(args=vars(A), log=log, trainable=sum(p.numel() for p in params)), open(A.out, 'w'), indent=1)
print('SMOKE_DONE')
