"""C-Eval option-rotation test (letter bias) for released Epode models, on lm-eval 0.4.13's ceval-valid prompts:
5-shot (the task's own first_n dev examples and description), letter answer scored by log-likelihood of " A".." D".
Every question is asked four times with the options cyclically rotated (the gold letter moves with its option; the
few-shot examples stay fixed). Reports, per model:
  acc_rot0      accuracy with the original order (positive control: must equal lm-eval ceval-valid acc)
  acc_mean      accuracy averaged over the four orders
  all4          share of questions answered correctly in all four orders (the "survives all four orders" number)
  pick          how often each letter is chosen over all 4 x N prompts (gold letters are uniform over rotations)
usage: ceval_rotation.py OUT.json NAME=RELEASE_DIR [NAME=RELEASE_DIR ...]"""
import json, sys, time, collections
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lm_eval.tasks import TaskManager, get_task_dict

L = 'ABCD'


def leaves(d):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from leaves(v)
        else:
            yield (k if isinstance(k, str) else getattr(k, 'group_name', str(k))), v


def items():
    tm = TaskManager()
    out = []
    for name, task in sorted(leaves(get_task_dict(['ceval-valid'], tm))):
        task.set_config(key='num_fewshot', value=5); task.set_fewshot_seed(seed=1234)
        for doc in task.eval_docs:
            gold = L.index(doc['answer'].strip())
            for r in range(4):
                perm = [(i + r) % 4 for i in range(4)]            # new slot j shows old option perm[j]
                d = dict(doc); d.update({L[j]: doc[L[perm[j]]] for j in range(4)}); d['answer'] = L[perm.index(gold)]
                ctx = task.fewshot_context(d, num_fewshot=5)
                out.append((name, len(out) // 4, r, ctx, perm.index(gold)))
    return out


def main():
    dst = sys.argv[1]; models = [x.split('=', 1) for x in sys.argv[2:]]
    t0 = time.time(); data = items()
    print('CEVAL_ROT', len(data) // 4, 'questions x 4 orders, built in %.0f s' % (time.time() - t0), flush=True)
    res = {}
    for name, path in models:
        tok = AutoTokenizer.from_pretrained(path)
        hf = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
        cand = [tok(' ' + x, add_special_tokens=False)['input_ids'] for x in L]
        assert all(len(c) == 1 for c in cand), cand
        cand = [c[0] for c in cand]
        enc = [tok(d[3], add_special_tokens=False)['input_ids'][-4096:] for d in data]   # no BOS: the family's lm-eval convention
        order = sorted(range(len(data)), key=lambda i: -len(enc[i]))
        pred = [None] * len(data); t1 = time.time(); B = 16
        with torch.no_grad():
            for s in range(0, len(order), B):
                idx = order[s:s + B]; T = max(len(enc[i]) for i in idx)
                x = torch.full((len(idx), T), tok.pad_token_id); m = torch.zeros((len(idx), T), dtype=torch.long)
                for b, i in enumerate(idx):                          # left padding: the last position is the answer slot
                    x[b, T - len(enc[i]):] = torch.tensor(enc[i]); m[b, T - len(enc[i]):] = 1
                lg = hf(input_ids=x.cuda(), attention_mask=m.cuda(), logits_to_keep=1).logits[:, -1].float()
                for b, i in enumerate(idx):
                    pred[i] = int(lg[b, cand].argmax())
        q = collections.defaultdict(list); subj = collections.defaultdict(list); pick = collections.Counter()
        for (sub, qi, r, _, g), p in zip(data, pred):
            q[qi].append((r, p == g)); pick[L[p]] += 1
            if r == 0:
                subj[sub].append(p == g)
        n = len(q)
        r0 = sum(c for v in q.values() for r, c in v if r == 0) / n
        res[name] = dict(path=path, questions=n, acc_rot0=round(100 * r0, 2),
                         acc_rot0_subject_macro=round(100 * sum(sum(v) / len(v) for v in subj.values()) / len(subj), 2),
                         acc_mean=round(100 * sum(c for v in q.values() for _, c in v) / (4 * n), 2),
                         all4=round(100 * sum(all(c for _, c in v) for v in q.values()) / n, 2),
                         pick={k: round(100 * pick[k] / (4 * n), 1) for k in L}, seconds=round(time.time() - t1))
        print('CEVAL_ROT_DONE', name, json.dumps(res[name]), flush=True)
        del hf; torch.cuda.empty_cache()
    json.dump(res, open(dst, 'w'), indent=1); print('CEVAL_ROT_ALL_DONE', dst, flush=True)


if __name__ == '__main__':
    main()
