# OLMo-style "unconditional normalization" for multiple-choice tasks (OLMo paper, sec. 4.1: arc and openbookqa): each
# choice is scored by log P(choice | question prompt) - log P(choice | "Answer:"), highest wins. Same prompts, choices
# and BOS handling as lm-eval (the task configs are read through lm-eval's TaskManager); the scorer also reports lm-eval's
# acc and acc_norm from the same log-likelihoods, which must reproduce our fulleval7b scores (positive control).
# usage: unc_score.py --ckpt X.f16.pt --out res.json [--tasks openbookqa,arc_challenge,arc_easy] [--mem-frac F]
import argparse, json, sys, time
R = '/opt/keyframe-v12-20261106'; sys.path.insert(0, R + '/hf17'); sys.path.insert(0, R)
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--tasks', default='openbookqa,arc_challenge,arc_easy'); ap.add_argument('--mem-frac', type=float, default=0.0)
ap.add_argument('--batch', type=int, default=32)
ap.add_argument('--uncond', type=int, default=1, help='0 skips the unconditional pass (per-token tasks)')
ap.add_argument('--bos', type=int, default=0, help='1 = prepend <|eot|>; 0 = like lm-eval with our tokenizer, which adds no BOS (found 2026-11-14)')
a = ap.parse_args()
import torch, torch.nn.functional as F
if a.mem_frac: torch.cuda.set_per_process_memory_fraction(a.mem_frac)
torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import PreTrainedTokenizerFast
from lm_eval.tasks import TaskManager, get_task_dict
from lm_eval17 import build_direct
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
BOS = tok.convert_tokens_to_ids('<|eot|>')
model = build_direct(a.ckpt, R + '/kf7b65_cfg.json').eval()
def split(ctx, cont):                       # lm-eval: trailing spaces of the context move to the continuation
    n = len(ctx) - len(ctx.rstrip()); ctx, cont = (ctx[:-n], ctx[-n:] + cont) if n else (ctx, cont)
    whole = tok.encode(ctx + cont, add_special_tokens=False); c = tok.encode(ctx, add_special_tokens=False)
    return ([BOS] if a.bos else []) + c, whole[len(c):]
ntok = lambda ctx, cont: len(split(ctx, cont)[1])
cache = {}
def lls(pairs):
    todo = [p for p in dict.fromkeys(pairs) if p not in cache]
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]; enc = [split(c, x) for c, x in chunk]
        seqs = [c + x for c, x in enc]; L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), BOS, dtype=torch.long)
        for j, s in enumerate(seqs): ids[j, :len(s)] = torch.tensor(s)
        with torch.no_grad():
            lp = F.log_softmax(model(input_ids=ids.cuda()).logits.float(), -1)
        for j, ((c, x), p) in enumerate(zip(enc, chunk)):
            pos = torch.arange(len(c) - 1, len(c) + len(x) - 1, device=lp.device)
            cache[p] = float(lp[j, pos, torch.tensor(x, device=lp.device)].sum())
    return [cache[p] for p in pairs]
tm = TaskManager(); out = {}
for name in a.tasks.split(','):
    t0 = time.time(); task = get_task_dict([name], tm)[name]
    docs = list(task.eval_docs); n = {'acc': 0, 'acc_norm': 0, 'acc_uncond': 0, 'acc_per_token': 0}
    for d in docs:
        ctx, ch, g = task.doc_to_text(d), task.doc_to_choice(d), task.doc_to_target(d)
        g = ch.index(g) if isinstance(g, str) else int(g)
        conts = [task.config.target_delimiter + c for c in ch]
        cond = lls([(ctx, c) for c in conts]); unc = lls([('Answer:', c) for c in conts]) if a.uncond else [0.0] * len(conts)
        nt = [max(1, ntok(ctx, c)) for c in conts]
        n['acc'] += max(range(len(ch)), key=lambda k: cond[k]) == g
        n['acc_norm'] += max(range(len(ch)), key=lambda k: cond[k] / len(ch[k])) == g   # lm-eval: length of the choice string
        n['acc_uncond'] += max(range(len(ch)), key=lambda k: cond[k] - unc[k]) == g
        n['acc_per_token'] += max(range(len(ch)), key=lambda k: cond[k] / nt[k]) == g   # OLMo: hellaswag / piqa / winogrande
    out[name] = {k: round(100 * v / len(docs), 2) for k, v in n.items()} | {'n': len(docs), 's': round(time.time() - t0)}
    print('UNC', name, json.dumps(out[name]), flush=True)
json.dump(out, open(a.out, 'w'), indent=1); print('UNC_DONE', json.dumps(out), flush=True)
