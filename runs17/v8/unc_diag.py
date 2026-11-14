# Why does unc_score.py's raw acc on OpenBookQA differ from lm-eval's (31.2 vs 28.2) while acc_norm matches (41.6)?
# Recompute every choice's log-likelihood one at a time and compare with the log-likelihoods lm-eval saved for the same
# model (fulleval7b samples). Also rebuild lm-eval's own request strings and token splits through HFLM._encode_pair.
# usage: unc_diag.py --ckpt X.f16.pt --samples avg8/hellaswag.samples.jsonl [--task openbookqa]
import argparse, json, sys
R = '/opt/keyframe-v12-20261106'; sys.path.insert(0, R + '/hf17'); sys.path.insert(0, R)
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--samples', required=True)
ap.add_argument('--task', default='openbookqa'); a = ap.parse_args()
import torch, torch.nn.functional as F
from transformers import PreTrainedTokenizerFast
from lm_eval.tasks import TaskManager, get_task_dict
from lm_eval.models.huggingface import HFLM
from lm_eval17 import build_direct
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
BOS = tok.convert_tokens_to_ids('<|eot|>')
model = build_direct(a.ckpt, R + '/kf7b65_cfg.json').eval()
lm = HFLM(pretrained=model, tokenizer=tok, batch_size=1, max_length=4096, add_bos_token=True)
lmev = {}
for l in open(a.samples):
    x = json.loads(l)
    if x['task'] == a.task: lmev[x['doc_id']] = (json.loads(x['resps']), x['target'], x['acc'], x['acc_norm'])
task = get_task_dict([a.task], TaskManager())[a.task]
docs = list(task.eval_docs)
def mine_split(ctx, cont):
    n = len(ctx) - len(ctx.rstrip()); ctx, cont = (ctx[:-n], ctx[-n:] + cont) if n else (ctx, cont)
    whole = tok.encode(ctx + cont, add_special_tokens=False); c = tok.encode(ctx, add_special_tokens=False)
    return [BOS] + c, whole[len(c):]
def ll(c, x):
    ids = torch.tensor([c + x], device='cuda')
    with torch.no_grad(): lp = F.log_softmax(model(input_ids=ids).logits.float(), -1)[0]
    return float(sum(lp[len(c) - 1 + i, t] for i, t in enumerate(x)))
diff_items, maxd, shown = 0, 0.0, 0
acc_mine = acc_lmev = 0
for i, d in enumerate(docs):
    ctx, ch = task.doc_to_text(d), task.doc_to_choice(d); g = task.doc_to_target(d); g = ch.index(g) if isinstance(g, str) else int(g)
    conts = [task.config.target_delimiter + c for c in ch]
    mine = [ll(*mine_split(ctx, c)) for c in conts]
    lev = [r[0] for r in lmev[i][0]]
    acc_mine += max(range(len(ch)), key=lambda k: mine[k]) == g; acc_lmev += lmev[i][2]
    dd = max(abs(p - q) for p, q in zip(mine, lev)); maxd = max(maxd, dd)
    if max(range(len(ch)), key=lambda k: mine[k]) != max(range(len(ch)), key=lambda k: lev[k]):
        diff_items += 1
        if shown < 4:
            shown += 1
            print('DIFF doc', i, 'gold', g, 'target(lm-eval)', lmev[i][1], flush=True)
            for k, c in enumerate(conts):
                cm, xm = mine_split(ctx, c); ce, xe = lm._encode_pair(ctx, c)
                print('  choice', k, repr(c[:40]), 'mine %.3f lmev %.3f' % (mine[k], lev[k]), 'cont mine', xm, 'cont lmev', xe,
                      'ctx_len mine', len(cm), 'lmev', len(ce), 'ctx first lmev', ce[:2], flush=True)
print('DIAG', a.task, 'items', len(docs), 'argmax differs on', diff_items, 'max |dll|', round(maxd, 3),
      'acc mine', round(100 * acc_mine / len(docs), 2), 'acc lm-eval samples', round(100 * acc_lmev / len(docs), 2), flush=True)
