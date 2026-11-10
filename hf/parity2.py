"""Long context (crosses the 1024 sliding window) and batched left-padded greedy generation vs single-sequence."""
import sys, json, numpy as np, torch
sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17')
import eval_kf12 as E, keyframe_extreme_backend as backend
from modeling_epode import EpodeConfig, EpodeForCausalLM
from tokenizers import Tokenizer
ck, cfgp, tokp = sys.argv[1:4]
backend.configure_performance(True); backend.enable_fa4()
ref, c = E.load(ck, cfgp); cfg = json.load(open(cfgp))
hf = EpodeForCausalLM(EpodeConfig(vocab_size=cfg['vocab'], moe_top_k=cfg['top_k'], **{k: v for k, v in cfg.items() if k not in ('vocab', 'aux_alpha', 'top_k')}))
hf.load_state_dict({k.replace('emb.base.', 'emb.'): v for k, v in ref.state_dict().items() if not k.endswith('.load') and k != 'head.weight'}, strict=False)
hf = hf.to(torch.bfloat16).cuda().eval()
for n, p in hf.named_parameters():
    if p.dim() < 2 or n.endswith('router'): p.data = p.data.float()
tok = Tokenizer.from_file(tokp)
src = open('/opt/keyframe-v12-20261106/tok/heldout/wiki_en.jsonl').read(200000)
docs = [json.loads(l) for l in src.splitlines()[:40] if l.strip()]
text = ' '.join(docs)
ids = ([0] + tok.encode(text, add_special_tokens=False).ids)[:3000]
x = torch.tensor([ids], device='cuda')
with torch.no_grad():
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = ref.hidden(x, backend.masks_from_cpu(np.array([ids]), c))
    lr = (h.bfloat16() @ ref.head.weight.bfloat16().t()).float(); lr = c.softcap * torch.tanh(lr / c.softcap)
    lh = hf(input_ids=x).logits
for a, b in ((0, 1024), (1024, 3000)):
    agree = (lh[0, a:b].argmax(-1) == lr[0, a:b].argmax(-1)).float().mean().item()
    lpr = torch.log_softmax(lr[0, a:b - 1], -1).gather(-1, x[0, a + 1:b, None]).mean().item(); lph = torch.log_softmax(lh[0, a:b - 1], -1).gather(-1, x[0, a + 1:b, None]).mean().item()
    print(f'LONG positions {a}-{b}: top1_agree {agree:.4f} mean_logp ref {lpr:.4f} hf {lph:.4f}')
prompts = ['Question: What is the capital of France?\nAnswer:', 'The chemical symbol for gold is', 'In 1969, the first person to walk on the Moon was']
single = []
with torch.no_grad():
    for p in prompts:
        ii = torch.tensor([[0] + tok.encode(p, add_special_tokens=False).ids], device='cuda')
        single.append(tok.decode(hf.generate(ii, attention_mask=torch.ones_like(ii), max_new_tokens=10, do_sample=False, pad_token_id=0)[0, ii.shape[1]:].tolist()))
    enc = [[0] + tok.encode(p, add_special_tokens=False).ids for p in prompts]; m = max(map(len, enc))
    ii = torch.tensor([[0] * (m - len(e)) + e for e in enc], device='cuda'); am = torch.tensor([[0] * (m - len(e)) + [1] * len(e) for e in enc], device='cuda')
    out = hf.generate(ii, attention_mask=am, max_new_tokens=10, do_sample=False, pad_token_id=0)
    batch = [tok.decode(o[m:].tolist()) for o in out]
for s, b in zip(single, batch): print('GEN', repr(s), '| batch', repr(b), 'same' if s == b else 'DIFF')
print('PARITY2_DONE')

