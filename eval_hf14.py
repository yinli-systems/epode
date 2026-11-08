#!/usr/bin/env python3
"""Score any Hugging Face causal LM under exactly the v13 protocol, so results compare with eval_kf12.py line by line.

Same items, prompts, truncation, scoring and extraction as eval_kf12.py:
  mc         every item of keyframe_evalset_v4, context cut to 1000 tokens, scored by K.score_items (acc or acc_norm per item)
  bpb        300 held-out documents per domain, first 6000 characters, bits per UTF-8 byte (tokenizer-independent)
  gsm8k      400 items, same few-shot prefix, greedy, same answer extraction
  humaneval  164 items, greedy, executed in the pt_exec sandbox
  mbpp       200 items, same 3-shot prompt, executed in the pt_exec sandbox
Each document or prompt starts with the model's BOS token, or EOS when it has none, where v13 uses its EOT.
Weights are downloaded without a token, so gated models fail instead of using any stored login.

usage: eval_hf14.py <model> <out.json> [--mc N] [--docs N] [--gsm N] [--humaneval N] [--mbpp N] [--tasks mc,bpb,gsm8k,humaneval,mbpp]
"""
import argparse, collections, glob, json, math, multiprocessing as mp, os, random, re, time
import torch
import torch.nn.functional as F
import keyframe_train_take5_v4 as K
import pt_exec

EVAL = '/opt/omni-tide-20261102/data/keyframe_evalset_v4.json'
GEN = '/opt/omni-tide-20261102/data/keyframe_genevalset_v2.json'
CODE = '/opt/omni-tide-20261102/data/codeset.json'
HELDOUT = '/opt/keyframe-v12-20261106/tok/heldout'
SEQ = 4096
BUDGET = 16384          # tokens per scoring batch; halved on OOM
torch.backends.cuda.enable_cudnn_sdp(False)   # cuDNN has no engine for masked SDPA on B300 (sm_103); use flash / efficient kernels


class LM:
    def __init__(self, name):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name, _, rev = name.partition('@')          # "org/model@step14000" loads that branch (Pythia intermediate checkpoints)
        kw = dict(revision=rev) if rev else {}
        self.tok = AutoTokenizer.from_pretrained(name, token=False, **kw)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, token=False, **kw).cuda().eval()
        t = self.tok
        self.start = next((i for i in (t.bos_token_id, t.eos_token_id, t.pad_token_id) if i is not None), 0)   # some tokenizers define none
        self.pad = t.pad_token_id if t.pad_token_id is not None else self.start
        self.ctx = min(SEQ, getattr(self.model.config, 'max_position_embeddings', SEQ) or SEQ)
        self.budget, self.gen_batch = BUDGET, 64

    def enc(self, s):
        return self.tok(s, add_special_tokens=False)['input_ids']

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    @torch.inference_mode()
    def logprobs(self, segs):
        """segs: (ids, start). Sum of log p(ids[t]) for t >= start, batched by length; the batch halves on OOM."""
        out = [0.0] * len(segs)
        order = sorted(range(len(segs)), key=lambda i: len(segs[i][0]))
        i = 0
        while i < len(order):
            L = len(segs[order[min(i + 1023, len(order) - 1)]][0])
            part = order[i:i + max(1, min(1024, self.budget // max(L, 1)))]
            try:
                self._score(segs, part, out)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.budget <= 512:
                    raise
                self.budget //= 2
                continue
            i += len(part)
        return out

    def _score(self, segs, part, out):
        L = max(len(segs[j][0]) for j in part)
        x = torch.full((len(part), L), self.pad, dtype=torch.long, device='cuda'); m = torch.zeros_like(x)
        for r, j in enumerate(part):
            ids = segs[j][0]; x[r, :len(ids)] = torch.tensor(ids, device='cuda'); m[r, :len(ids)] = 1
        logits = self.model(input_ids=x, attention_mask=m, use_cache=False).logits
        for r, j in enumerate(part):
            ids, st = segs[j]
            t = torch.tensor(ids[st:], device='cuda')
            lp = torch.log_softmax(logits[r, st - 1:len(ids) - 1].float(), -1)
            out[j] = float(lp.gather(1, t[:, None]).sum())
        del logits

    @torch.inference_mode()
    def generate(self, prompts, max_new, stop):
        """Greedy, left-padded; each output is cut at the first stop string, as in eval_kf12. The batch halves on OOM."""
        outs = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        s = 0
        while s < len(order):
            part = order[s:s + self.gen_batch]
            try:
                self._gen(prompts, part, max_new, stop, outs)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.gen_batch <= 1:
                    raise
                self.gen_batch //= 2
                continue
            s += len(part)
        return outs

    def _gen(self, prompts, part, max_new, stop, outs):
        L = max(len(prompts[j]) for j in part)
        x = torch.full((len(part), L), self.pad, dtype=torch.long, device='cuda'); m = torch.zeros_like(x)
        for r, j in enumerate(part):
            p = prompts[j]; x[r, L - len(p):] = torch.tensor(p, device='cuda'); m[r, L - len(p):] = 1
        g = self.model.generate(input_ids=x, attention_mask=m, max_new_tokens=max_new, do_sample=False,
                                pad_token_id=self.pad, eos_token_id=self.tok.eos_token_id, stop_strings=[stop], tokenizer=self.tok)
        for r, j in enumerate(part):
            outs[j] = self.decode(g[r, L:].tolist()).split(stop)[0]


def eval_mc(lm, per_task):
    items = json.load(open(EVAL))
    rng = random.Random(7)
    by = collections.defaultdict(list)
    for it in items:
        by[it['task']].append(it)
    chosen = [it for t, v in sorted(by.items()) for it in rng.sample(v, min(per_task, len(v)))]
    segs, index = [], []
    for ii, it in enumerate(chosen):
        for ci, (ctx, cont) in enumerate(it['choices']):
            a, b = lm.enc(ctx), lm.enc(cont)
            a = a[-(1000 - len(b)):]
            segs.append(([lm.start] + a + b, 1 + len(a))); index.append((ii, ci, max(1, len(cont))))
    lp = lm.logprobs(segs)
    sc = collections.defaultdict(dict)
    for (ii, ci, chars), v in zip(index, lp):
        sc[ii][ci] = (float(v), chars)
    res, _ = K.score_items(chosen, sc)
    res = {k: round(v, 2) for k, v in res.items()}
    res.update(K.avg8(res))
    return res


def eval_bpb(lm, docs):
    res = {}
    files = sorted(glob.glob(HELDOUT + '/*.jsonl'))
    if len(files) != 7:
        raise SystemExit(f'expected 7 held-out domains in {HELDOUT}, found {len(files)}')
    for f in files:
        texts = [json.loads(l)[:6000] for _, l in zip(range(docs), open(f))]
        segs = [([lm.start] + lm.enc(t)[:lm.ctx - 2], 1) for t in texts]
        res[os.path.basename(f)[:-6]] = round(-sum(lm.logprobs(segs)) / math.log(2) / sum(len(t.encode()) for t in texts), 4)
    return res


def eval_gsm(lm, n):
    t = json.load(open(GEN))['gsm8k']
    items = t['items'][:n]
    pre = lm.enc(t['prefix'])
    outs = lm.generate([[lm.start] + pre + lm.enc(i['q']) for i in items], min(t['max_new'], 256), t['stop'])
    ok = sum(1 for o, i in zip(outs, items) if (lambda a, b: a is not None and b is not None and abs(a - b) < 1e-6 * max(1, abs(b)))(K._num(K.gsm_extract(o)), K._num(i['gold'])))
    return round(100 * ok / max(1, len(items)), 2)


def run_tests(lines):
    with mp.get_context('spawn').Pool(8) as pool:
        res = pool.map(pt_exec.run, lines)
    return round(100 * sum(s == 'pass' for _, s in res) / max(1, len(res)), 2)


def eval_humaneval(lm, n, strip=True):
    items = json.load(open(CODE))['humaneval'][:n]
    prompt = (lambda s: s.rstrip()) if strip else (lambda s: s)
    # Prompts end in a newline; split there, BPE tokenizers that merge newline+indent make some models stop at once,
    # so trailing whitespace is stripped, as in bigcode-evaluation-harness. eval_kf12 --he-strip does the same for v13.
    outs = lm.generate([[lm.start] + lm.enc(prompt(i['prompt'])) for i in items], 384, '\ndef ')
    trim = lambda o: re.split(r'\n(?:if __name__|print\(|class |#)', o)[0]
    return run_tests([json.dumps(dict(uid=i['task_id'], code=prompt(i['prompt']) + trim(o), tests=[i['test'] + f"\ncheck({i['entry_point']})", 'assert True', 'assert True'])) for o, i in zip(outs, items)])


def eval_mbpp(lm, n):
    d = json.load(open(CODE))
    shots = ''.join(f"Question: {s['text']}\nAnswer:\n```python\n{s['code'].strip()}\n```\n\n" for s in d['mbpp_shots'])
    items = d['mbpp'][:n]
    prompts = [[lm.start] + lm.enc(shots + f"Question: {i['text']}\nTests:\n" + '\n'.join(i['test_list'][:1]) + '\nAnswer:\n```python\n') for i in items]
    outs = lm.generate(prompts, 256, '```')
    return run_tests([json.dumps(dict(uid=str(i['task_id']), code=o, tests=i['test_list'] + ['assert True'] * 2)) for o, i in zip(outs, items)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('out')
    ap.add_argument('--mc', type=int, default=100000); ap.add_argument('--docs', type=int, default=300); ap.add_argument('--gsm', type=int, default=400)
    ap.add_argument('--humaneval', type=int, default=164); ap.add_argument('--mbpp', type=int, default=200)
    ap.add_argument('--tasks', default='mc,bpb,gsm8k,humaneval,mbpp')
    a = ap.parse_args()
    t0 = time.time()
    frac = float(os.environ.get('KF_MEM_FRAC', '0') or 0)
    if frac:                              # several evals share one GPU: each OOMs alone instead of starving the others
        torch.cuda.set_per_process_memory_fraction(frac)
    lm = LM(a.model)
    tasks = a.tasks.split(',')
    res = dict(model=a.model, params=sum(p.numel() for p in lm.model.parameters()), protocol='v13', humaneval_prompt='rstrip')
    if 'mc' in tasks:
        res['mc'] = eval_mc(lm, a.mc)
    if 'bpb' in tasks:
        res['bpb'] = eval_bpb(lm, a.docs)
    for name, fn, n in (('gsm8k', eval_gsm, a.gsm), ('humaneval', eval_humaneval, a.humaneval), ('mbpp', eval_mbpp, a.mbpp),
                        ('humaneval_raw', lambda lm, n: eval_humaneval(lm, n, strip=False), a.humaneval), ('humaneval_rstrip', eval_humaneval, a.humaneval)):
        if name in tasks:
            res[name] = fn(lm, n)
    res['seconds'] = round(time.time() - t0)
    if os.path.exists(a.out) and not {'mc', 'bpb', 'gsm8k', 'mbpp'} <= set(tasks):
        res = {**json.load(open(a.out)), **{k: v for k, v in res.items() if k != 'seconds'}}
    json.dump(res, open(a.out, 'w'), indent=1)
    print('HF_EVAL', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
