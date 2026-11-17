"""HF port (hf_port.build) vs the native training model on real text: logits, top-1 agreement, mean log-prob, and greedy
generation with / without the KV cache. Positive control for every lm-eval / chat number of Verse 1B and Canto 3.3B.
usage: parity_chat.py verse1b|canto3b CKPT.pt"""
import os, sys, numpy as np, torch
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), '/opt/keyframe-v12-20261106']
kind, ck = sys.argv[1:3]
import keyframe_extreme_backend as backend
ORIG_MASKS = backend.masks_from_cpu
import keyframe_train_take5_v4 as K
ORIG_EOT = K.EOT
import hf_port
backend.configure_performance(True); backend.enable_fa4()
if kind == 'verse1b':
    import eval_kf12 as E
    ref, c = E.load(ck, hf_port.KINDS['verse1b']['cfg'])
    masks = lambda ids: backend.masks_from_cpu(np.array([ids]), c)
    head = ref.head.weight
else:
    import eval_kf12 as E                       # same side effects as eval_e06.py, then restored
    K.EOT, backend.masks_from_cpu = ORIG_EOT, ORIG_MASKS
    from keyframe_extreme_bench import load_model
    ref, c, _ = load_model(ck, E.SEQ)
    masks = lambda ids: backend.masks_from_cpu(np.array([ids]), c)
    head = ref.head.weight
ref.eval()
hf = hf_port.build(kind, ck)
tok = hf_port.tokenizer(kind)
eot = hf_port.KINDS[kind]['eot']
text = ("The mitochondrion is the powerhouse of the cell. It produces ATP through oxidative phosphorylation, a process that "
        "depends on the electron transport chain embedded in the inner membrane. 线粒体是细胞的能量工厂。 def f(x):\n    return x * 2\n") * 10
ids = ([eot] + tok.encode(text, add_special_tokens=False))[:1500]
x = torch.tensor([ids], device='cuda')
with torch.no_grad():
    with K.Shadow(ref).on(), torch.autocast('cuda', dtype=torch.bfloat16):
        h = ref.hidden(x, masks(ids))
    lr = (h.bfloat16() @ head.bfloat16().t()).float(); lr = c.softcap * torch.tanh(lr / c.softcap)
    lh = hf(input_ids=x).logits
V = min(lr.shape[-1], lh.shape[-1]); lr, lh = lr[..., :V], lh[..., :V]
rel = ((lh - lr).norm() / lr.norm()).item(); agree = (lh.argmax(-1) == lr.argmax(-1)).float().mean().item()
lp = lambda l: torch.log_softmax(l[0, :-1], -1).gather(-1, x[0, 1:, None]).mean().item()
print(f'PARITY {kind} LOGITS rel_err {rel:.4f} top1_agree {agree:.4f} mean_logp ref {lp(lr):.4f} hf {lp(lh):.4f} (T={len(ids)})', flush=True)
prompt = [eot] + tok.encode('Question: What is the capital of France?\nAnswer:', add_special_tokens=False)
with torch.no_grad():
    g1 = hf.generate(torch.tensor([prompt], device='cuda'), max_new_tokens=16, do_sample=False, use_cache=True, pad_token_id=eot)
    g0 = hf.generate(torch.tensor([prompt], device='cuda'), max_new_tokens=16, do_sample=False, use_cache=False, pad_token_id=eot)
print('GEN cache  ', repr(tok.decode(g1[0, len(prompt):].tolist())))
print('GEN nocache', repr(tok.decode(g0[0, len(prompt):].tolist())), 'same:', torch.equal(g1, g0))
ok = rel < 0.03 and agree > 0.97 and abs(lp(lr) - lp(lh)) < 0.02
print('PARITY_OK' if ok else 'PARITY_FAIL', kind, flush=True)
