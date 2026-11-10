"""HF port vs training-model evaluation path: logits on real text, and greedy generation with the KV cache."""
import sys, json, numpy as np, torch
sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17')
import eval_kf12 as E, keyframe_train_take5_v4 as K, keyframe_extreme_backend as backend
from modeling_epode import EpodeConfig, EpodeForCausalLM
from tokenizers import Tokenizer
ck, cfgp, tokp = sys.argv[1:4]
backend.configure_performance(True); backend.enable_fa4()
ref, c = E.load(ck, cfgp)
cfg = json.load(open(cfgp))
hc = EpodeConfig(vocab_size=cfg["vocab"], moe_top_k=cfg["top_k"], **{k: v for k, v in cfg.items() if k not in ("vocab", "aux_alpha", "top_k")})
hf = EpodeForCausalLM(hc)
sd = {k.replace('emb.base.', 'emb.'): v for k, v in ref.state_dict().items() if not k.endswith('.load') and k != 'head.weight'}
missing, unexpected = hf.load_state_dict(sd, strict=False)
print('missing', [m for m in missing if m != 'head.weight'][:5], 'unexpected', unexpected[:5])
hf = hf.to(torch.bfloat16).cuda().eval()
for n, p in hf.named_parameters():                        # norms, router, lam stay fp32 as in eval
    if p.dim() < 2 or n.endswith('router'): p.data = p.data.float()
tok = Tokenizer.from_file(tokp)
text = ("The mitochondrion is the powerhouse of the cell. It produces ATP through oxidative phosphorylation, a process that "
        "depends on the electron transport chain embedded in the inner membrane. ") * 12
ids = [0] + tok.encode(text, add_special_tokens=False).ids
ids = ids[:1500]
x = torch.tensor([ids], device='cuda')
with torch.no_grad():
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = ref.hidden(x, backend.masks_from_cpu(np.array([ids]), c))
    lr = (h.bfloat16() @ ref.head.weight.bfloat16().t()).float(); lr = c.softcap * torch.tanh(lr / c.softcap)
    lh = hf(input_ids=x).logits
rel = ((lh - lr).norm() / lr.norm()).item(); agree = (lh.argmax(-1) == lr.argmax(-1)).float().mean().item()
lp_r = torch.log_softmax(lr[0, :-1], -1).gather(-1, x[0, 1:, None]).mean().item(); lp_h = torch.log_softmax(lh[0, :-1], -1).gather(-1, x[0, 1:, None]).mean().item()
print(f'LOGITS rel_err {rel:.4f}  top1_agree {agree:.4f}  mean_logp ref {lp_r:.4f} hf {lp_h:.4f}  (T={len(ids)}, crosses the {cfg["window"]}-token window)')
prompt = [0] + tok.encode('Question: What is the capital of France?\nAnswer:', add_special_tokens=False).ids
with torch.no_grad():
    g1 = hf.generate(torch.tensor([prompt], device='cuda'), max_new_tokens=12, do_sample=False, use_cache=True, pad_token_id=0)
    g0 = hf.generate(torch.tensor([prompt], device='cuda'), max_new_tokens=12, do_sample=False, use_cache=False, pad_token_id=0)
print('GEN cache  ', repr(tok.decode(g1[0, len(prompt):].tolist())))
print('GEN nocache', repr(tok.decode(g0[0, len(prompt):].tolist())), 'same:', torch.equal(g1, g0))
print('PARITY_DONE')

