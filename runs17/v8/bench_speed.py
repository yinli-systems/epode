"""Inference speed of one model on this GPU, alone on it (2026-11-14), bf16, same random token inputs for every model:
  prefill  tokens/s of a full forward pass (what log-likelihood scoring costs): batch 8 x 2048 and batch 32 x 512
  decode   new tokens/s of greedy generation with the KV cache, prompt 256, 256 new tokens: batch 1 and batch 32
  memory   peak GPU memory of each phase; parameters total and active per token
Ours is read from the .pt like fulleval7b.py; EPODE_FAST_GEN=1 in the environment selects our CUDA-graph greedy decoder.
usage: bench_speed.py (--model HF_ID | --ckpt X.pt) --out result.json [--label NAME]"""
import argparse, json, os, sys, time
sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17'); sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/剪辑小模型')
ap = argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--ckpt'); ap.add_argument('--out', required=True); ap.add_argument('--label', default='')
a = ap.parse_args()
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
R = '/opt/keyframe-v12-20261106'
if a.ckpt:
    from lm_eval17 import build_direct
    model = build_direct(a.ckpt, R + '/kf7b65_cfg.json').eval(); vocab = 65536; pad = 0
    cfg = json.load(open(R + '/kf7b65_cfg.json'))
    total = sum(p.numel() for p in model.parameters())
    active = int(os.environ.get('KF_ACTIVE_PARAMS', '1390000000'))          # 6.93B total / 1.39B active (model card)
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    vocab = model.config.vocab_size; pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    total = active = sum(p.numel() for p in model.parameters())
g = torch.Generator().manual_seed(0)
ids = lambda b, n: torch.randint(1000, min(vocab, 32000) - 1, (b, n), generator=g).cuda()
last = {}
def timed(fn, reps):
    fn(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
    for _ in range(reps): last['y'] = fn()
    torch.cuda.synchronize(); return (time.time() - t) / reps, torch.cuda.max_memory_allocated() / 2 ** 30
out = dict(label=a.label or a.model or os.path.basename(a.ckpt), params_total=total, params_active=active,
           gpu=torch.cuda.get_device_name(), fast_gen=os.environ.get('EPODE_FAST_GEN', '0'))
with torch.no_grad():
    for b, n in ((8, 2048), (32, 512)):
        x = ids(b, n); s, m = timed(lambda: model(input_ids=x, use_cache=False).logits, 5)
        out[f'prefill_b{b}x{n}_tok_s'] = round(b * n / s); out[f'prefill_b{b}x{n}_gb'] = round(m, 1)
        print(out, flush=True)
    for b in (1, 32):
        x = ids(b, 256); mask = torch.ones_like(x)
        gen = lambda: model.generate(input_ids=x, attention_mask=mask, max_new_tokens=256, min_new_tokens=256, do_sample=False,
                                     pad_token_id=pad, eos_token_id=None)
        s, m = timed(gen, 2); new = last['y'].shape[1] - 256                 # tokens actually generated (a stop would shorten it)
        out[f'decode_b{b}_tok_s'] = round(b * new / s, 1); out[f'decode_b{b}_gb'] = round(m, 1); out[f'decode_b{b}_new'] = new
        print(out, flush=True)
json.dump(out, open(a.out, 'w'), indent=1); print('BENCH_DONE', json.dumps(out), flush=True)
