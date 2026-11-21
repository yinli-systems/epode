"""Positive control for a release folder: the folder loaded the way the model card says
(AutoModelForCausalLM.from_pretrained(dir, trust_remote_code=True, torch_dtype=bfloat16) + AutoTokenizer) against the
native training model on the same text: logits, top-1 agreement, mean log-prob; greedy generation with and without the
KV cache; fp32 dtypes of norms / router; the tokenizer's BOS; and (--cpu) a CPU forward with the torch paths.
Same thresholds as runs17/chat/parity_chat.py.
usage: parity_release.py note|verse|canto NATIVE.pt RELEASE_DIR [--cfg CFG.json] [--cpu]"""
import argparse, os, sys, numpy as np, torch
R = '/opt/keyframe-v12-20261106'
sys.path[:0] = [R]
ap = argparse.ArgumentParser(); ap.add_argument('kind'); ap.add_argument('ckpt'); ap.add_argument('rel')
ap.add_argument('--cfg'); ap.add_argument('--cpu', action='store_true'); a = ap.parse_args()
import keyframe_extreme_backend as backend
ORIG_MASKS = backend.masks_from_cpu
import keyframe_train_take5_v4 as K
ORIG_EOT = K.EOT
backend.configure_performance(True); backend.enable_fa4()
import eval_kf12 as E
if a.kind in ('note', 'verse'):
    ref, c = E.load(a.ckpt, a.cfg)
else:
    K.EOT, backend.masks_from_cpu = ORIG_EOT, ORIG_MASKS
    from keyframe_extreme_bench import load_model
    ref, c, _ = load_model(a.ckpt, E.SEQ)
masks = lambda ids: backend.masks_from_cpu(np.array([ids]), c)
ref.eval()
from transformers import AutoModelForCausalLM, AutoTokenizer
hf = AutoModelForCausalLM.from_pretrained(a.rel, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
tok = AutoTokenizer.from_pretrained(a.rel)
eot = hf.config.bos_token_id
dt = {n: p.dtype for n, p in hf.named_parameters()}
bad = [n for n, d in dt.items() if (n.endswith('norm.weight') or n.endswith('n1.weight') or n.endswith('router')) and d != torch.float32]
bad += [n for n, b in hf.named_buffers() if n.endswith('ffn.bias') and b.dtype != torch.float32]
print('DTYPES fp32 params', sum(d == torch.float32 for d in dt.values()), 'bf16', sum(d == torch.bfloat16 for d in dt.values()),
      'norm/router not fp32:', bad[:3], 'tied:', hf.head.weight.data_ptr() == hf.emb.weight.data_ptr(), flush=True)
text = ("The mitochondrion is the powerhouse of the cell. It produces ATP through oxidative phosphorylation, a process that "
        "depends on the electron transport chain embedded in the inner membrane. 线粒体是细胞的能量工厂。 def f(x):\n    return x * 2\n") * 10
ids = tok(text)['input_ids'][:1500]
assert ids[0] == eot and ids[1] != eot, 'tokenizer must prepend exactly one end-of-text token'
assert tok(text, add_special_tokens=False)['input_ids'][:20] == ids[1:21]
x = torch.tensor([ids], device='cuda')
with torch.no_grad():
    with K.Shadow(ref).on(), torch.autocast('cuda', dtype=torch.bfloat16):
        h = ref.hidden(x, masks(ids))
    lr = (h.bfloat16() @ ref.head.weight.bfloat16().t()).float(); lr = c.softcap * torch.tanh(lr / c.softcap)
    lh = hf(input_ids=x).logits.float()
V = min(lr.shape[-1], lh.shape[-1]); lr, lh = lr[..., :V], lh[..., :V]
rel = ((lh - lr).norm() / lr.norm()).item(); agree = (lh.argmax(-1) == lr.argmax(-1)).float().mean().item()
lp = lambda l: torch.log_softmax(l[0, :-1], -1).gather(-1, x[0, 1:, None]).mean().item()
print(f'PARITY {a.kind} LOGITS rel_err {rel:.4f} top1_agree {agree:.4f} mean_logp ref {lp(lr):.4f} hf {lp(lh):.4f} (T={len(ids)})', flush=True)
p = tok('Question: What is the capital of France?\nAnswer:', return_tensors='pt').to('cuda')
with torch.no_grad():
    g1 = hf.generate(**p, max_new_tokens=16, do_sample=False, use_cache=True)
    g0 = hf.generate(**p, max_new_tokens=16, do_sample=False, use_cache=False)
n0 = p['input_ids'].shape[1]
print('GEN cache  ', repr(tok.decode(g1[0, n0:])))
print('GEN nocache', repr(tok.decode(g0[0, n0:])), 'same:', torch.equal(g1, g0), flush=True)
ok = rel < 0.03 and agree > 0.97 and abs(lp(lr) - lp(lh)) < 0.02 and not bad and torch.equal(g1, g0)
if a.cpu:
    del ref, hf; torch.cuda.empty_cache()
    hc = AutoModelForCausalLM.from_pretrained(a.rel, trust_remote_code=True, torch_dtype=torch.bfloat16).eval()
    q = tok('The capital of France is', return_tensors='pt')
    with torch.no_grad():
        gc = hc.generate(**q, max_new_tokens=8, do_sample=False)
    print('CPU GEN', repr(tok.decode(gc[0, q['input_ids'].shape[1]:])), flush=True)
print('PARITY_OK' if ok else 'PARITY_FAIL', a.kind, flush=True)
