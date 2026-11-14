"""Memorization probe (2026-11-14): is a benchmark's TEST split as familiar to the model as text it was trained on?
For each task, 300 items of the evaluation split and 300 of the train split are written as "prompt + correct answer" with
lm-eval's own templates (gsm8k: question + reference solution). The model reads each item once; on the second half of
the tokens (up to 48) we measure how often its top-1 next-token prediction is exactly the true token (teacher-forced, no
generation), the share of items where >= 90% of those tokens are predicted exactly (verbatim recall), and the mean loss.
Our model trained on the train splits as format samples, so train items are "seen"; a clean test split should look like
the test split does for models that never saw it, and clearly less familiar than our train split.
usage: probe_mem.py (--model HF_ID | --ckpt X.pt) --out result.json [--label NAME] [--n 300]"""
import argparse, json, os, random, sys
sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17'); sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/剪辑小模型')
ap = argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--ckpt'); ap.add_argument('--out', required=True)
ap.add_argument('--label', default=''); ap.add_argument('--n', type=int, default=300)
a = ap.parse_args()
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
from lm_eval.tasks import TaskManager, get_task_dict
R = '/opt/keyframe-v12-20261106'
if a.ckpt:
    from transformers import PreTrainedTokenizerFast
    from lm_eval17 import build_direct
    tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
    model = build_direct(a.ckpt, R + '/kf7b65_cfg.json').eval(); bos = tok.bos_token_id
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    bos = tok.bos_token_id if getattr(tok, 'add_bos_token', False) else None
tm = TaskManager(include_path=R + '/evals17/tasks')
TASKS = {'gsm8k': 'test', 'arc_challenge': 'test', 'arc_easy': 'test', 'hellaswag': 'validation', 'openbookqa': 'test', 'piqa': 'validation', 'sciq': 'test'}
td = get_task_dict(list(TASKS), tm)
def text(task, doc):
    x = task.doc_to_text(doc); y = task.doc_to_target(doc)
    if task.OUTPUT_TYPE == 'multiple_choice':
        ch = task.doc_to_choice(doc); y = ch[y] if isinstance(y, int) else y
    sep = task.config.target_delimiter if getattr(task, 'config', None) is not None else ' '
    return f'{x}{sep}{y}'
def score(texts, bs=32):
    res = []
    for i in range(0, len(texts), bs):
        enc = [([bos] if bos is not None else []) + tok(t, add_special_tokens=False)['input_ids'] for t in texts[i:i + bs]]
        enc = [e[:512] for e in enc]
        L = max(len(e) for e in enc); pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        x = torch.tensor([e + [pad] * (L - len(e)) for e in enc]).cuda()
        with torch.no_grad():
            lg = model(input_ids=x, use_cache=False).logits.float()
        for j, e in enumerate(enc):
            n = len(e); s = max(1, n // 2); t = min(n, s + 48)
            if t - s < 8: continue
            tgt = x[j, s:t]; lp = torch.log_softmax(lg[j, s - 1:t - 1], -1)
            acc = (lp.argmax(-1) == tgt).float().mean().item(); nll = -lp.gather(1, tgt[:, None]).mean().item()
            res.append((acc, nll))
    return res
out = dict(label=a.label or a.model or os.path.basename(a.ckpt), n=a.n, tasks={})
for name, ev in TASKS.items():
    task = td[name]; row = {}
    for split, docs in (('eval', getattr(task, f'{ev}_docs')()), ('train', task.training_docs() if task.has_training_docs() else None)):
        if docs is None: continue
        docs = list(docs); random.Random(1234).shuffle(docs)
        r = score([text(task, d) for d in docs[:a.n]])
        if not r: continue
        row[split] = dict(n=len(r), top1=round(100 * sum(x for x, _ in r) / len(r), 1), verbatim90=round(100 * sum(x >= 0.9 for x, _ in r) / len(r), 1),
                          nll=round(sum(y for _, y in r) / len(r), 3))
    out['tasks'][name] = row; print(name, row, flush=True)
json.dump(out, open(a.out, 'w'), indent=1); print('PROBE_DONE', json.dumps(out), flush=True)
