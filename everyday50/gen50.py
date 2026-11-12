"""Everyday generations of the best 500M, 1B and 3.3B (E06) checkpoints: 50 prompts, greedy (KV decoder, as in the
benchmarks) and sampled (temperature 0.7, top-p 0.9, repetition penalty 1.15). Writes one JSON line per prompt."""
import argparse, json, os, sys, time, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--model', choices=['kf', 'e06'], required=True); ap.add_argument('--ckpt', required=True)
ap.add_argument('--cfg'); ap.add_argument('--name', required=True); ap.add_argument('--prompts', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--max-new', type=int, default=160); ap.add_argument('--check-mc', action='store_true')
a = ap.parse_args()
ap2 = a
import keyframe_extreme_backend as backend
import eval_kf12_sdpa_patch                       # flash-attn 4 fallback (torch SDPA per document)
ORIG_MASKS = backend.masks_from_cpu
import keyframe_train_take5_v4 as K
ORIG_EOT = K.EOT
import eval_kf12 as E                             # rewrites K.EOT and the masks for the 49152 tokenizer
if a.model == 'e06':                              # as eval_e06.py: E06 keeps cl100k EOT 100257, its own masks, the recompute decoder
    K.EOT, backend.masks_from_cpu = ORIG_EOT, ORIG_MASKS
    E.generate = E.generate_recompute
backend.configure_performance(True); backend.enable_fa4()
if a.model == 'kf':
    import kf12_model as KF
    tok = KF.load_tokenizer('tok/bpe49152.json')
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
    model, c = E.load(a.ckpt, a.cfg)
else:
    import tiktoken
    from keyframe_extreme_bench import load_model
    t = tiktoken.get_encoding('cl100k_base')
    enc = lambda s: t.encode(s, disallowed_special=())
    decode = lambda ids: t.decode([i for i in ids if i < t.n_vocab])
    model, c, _ = load_model(a.ckpt, E.SEQ); model.eval()
    assert K.EOT == 100257 and backend.masks_from_cpu is ORIG_MASKS
P = json.load(open(a.prompts)); STOP = '\n\n\n'


@torch.no_grad()
def sample(ids, g):
    """Sampled decode by recomputation, one prompt at a time."""
    w = model.head.weight.bfloat16(); x = list(ids); out = []
    for _ in range(a.max_new):
        arr = torch.tensor([x], device='cuda'); m = arr.cpu().numpy().copy(); m[m == K.EOT] = 3; m[:, 0] = K.EOT
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = model.hidden(arr, backend.masks_from_cpu(m, c))
        logits = F.linear(h[0, -1].bfloat16(), w).float()
        for tkn in set(out[-64:]): logits[tkn] = logits[tkn] / 1.15 if logits[tkn] > 0 else logits[tkn] * 1.15
        p = torch.softmax(logits / 0.7, -1); sp, si = p.sort(descending=True); keep = sp.cumsum(0) - sp < 0.9
        nxt = int(si[keep][torch.multinomial(sp[keep] / sp[keep].sum(), 1, generator=g)])
        if nxt == K.EOT: break
        x.append(nxt); out.append(nxt)
        if STOP in decode(out[-12:]): break
    return decode(out).split(STOP)[0]


t0 = time.time(); prompts = [[K.EOT] + enc(p['prompt']) for p in P]
with K.Shadow(model).on():
    if a.check_mc:                                # sanity check: the loaded model must reproduce its known multiple-choice score
        r = E.eval_mc(model, c, enc, 100000); print('CHECK_MC', a.name, 'avg8', r.get('avg8'), 'mmlu', r.get('mmlu'), flush=True)
    greedy = E.generate(model, c, enc, prompts, a.max_new, STOP, decode)
    g = torch.Generator(device='cuda'); g.manual_seed(1234)
    with open(a.out, 'w') as f:
        for p, ids, gr in zip(P, prompts, greedy):
            f.write(json.dumps(dict(model=a.name, id=p['id'], cat=p['cat'], prompt=p['prompt'], greedy=gr, sampled=sample(ids, g)), ensure_ascii=False) + '\n')
print('GEN50_DONE', a.name, round(time.time() - t0), 's', flush=True)
