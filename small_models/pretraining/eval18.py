#!/usr/bin/env python3
"""Subset eval of one 7B checkpoint, cheap enough to run on the training GPU at every 1000-step checkpoint (~1%).

One process, bf16 weights loaded directly (14 GB), capped with --mem-frac. Prompts are lm-eval's own (0.4.13), so the
numbers line up with the full suites (heldout17.sh) and with competitors scored through lm-eval.
Every block runs on its own: on CUDA out-of-memory its batch is halved and it is tried again (full-sequence logits
are batch x tokens x 65K floats: 3.2 GiB for five 2.6K-token 5-shot prompts), a block that still fails is recorded
under "errors" and the others are kept.

  cloze / ranked (0-shot, first --mc items): hellaswag, arc_challenge, arc_easy, piqa, openbookqa, sciq  -> acc_norm
                                             winogrande, boolq, commonsense_qa (letters)                  -> acc
  MMLU both ways (5-shot, first --mc5 items of each of the 57 subjects): mmlu_continuation (cloze: each option's text
      is scored) and mmlu (letters A-D in the prompt); ceval-valid (5-shot letters, Chinese)
  continuous scores for every multiple-choice task, from the same log-likelihoods: p_gold (softmax probability of the
      right choice; over per-character scores where acc_norm is the metric), brier, nll_per_char of the gold choice.
      These move long before accuracy leaves chance.
  generation: gsm8k_cot (8-shot CoT, strict "The answer is N." + flexible), triviaqa and nq_open (5-shot exact match)
  code (own runner, lm-eval's prompts, sandboxed execution with pt_exec): humaneval + humaneval_plus tests (0-shot),
      mbpp_plus problems with their base tests and their plus tests (3-shot, "[BEGIN] ... [DONE]")

usage: eval18.py --ckpt X.pt --out out.json [--cfg kf7b65_cfg.json --tok tok17/bpe65536_r1.json --mem-frac 0.1]
                 [--mc 150 --mc5 3 --gen 40 --qa 50 --he 41 --mbpp 50 and the --*-toks limits]        (0 skips a block)
"""
import argparse, ast, gc, glob, json, math, multiprocessing as mp, os, re, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # the eval lives under a small memory cap beside the trainer
import torch

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R); sys.path.insert(0, R + '/hf17')
NORM = ('hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'openbookqa', 'sciq')
PLAIN = ('winogrande', 'boolq', 'commonsense_qa')
HE_STOP = ['\nclass', '\ndef', '\n#', '\nif', '\nprint']
MBPP_TMPL = "You are an expert Python programmer, and here is your task: {text} Your code should pass these tests:\n\n{t0}\n{t1}\n{t2}\n[BEGIN]\n"


def gold_index(sample, choices):
    t = sample['target']
    if isinstance(t, (int, float)) or (isinstance(t, str) and t.strip().lstrip('-').isdigit()):
        return int(t)
    t = str(t).strip()
    for i, c in enumerate(choices):
        if c.strip() == t:
            return i
    return 'ABCDEFGHIJ'.index(t) if len(t) == 1 and t in 'ABCDEFGHIJ' else -1


def mc_stats(samples, norm):
    """acc / acc_norm and the continuous scores from lm-eval's per-choice log-likelihoods."""
    n = acc = accn = pg = br = nll = bad = 0
    for s in samples:
        conts = [a[1] for a in s['arguments']]
        ll = [float(r[0]) for r in s['filtered_resps']]
        g = gold_index(s, conts)
        if g < 0 or g >= len(ll):
            bad += 1; continue
        ln = [max(1, len(c)) for c in conts]
        sc = [l / k for l, k in zip(ll, ln)] if norm else ll
        m = max(sc); p = [math.exp(x - m) for x in sc]; z = sum(p); p = [x / z for x in p]
        n += 1; acc += ll.index(max(ll)) == g; accn += max(range(len(ll)), key=lambda i: ll[i] / ln[i]) == g
        pg += p[g]; br += sum((x - (i == g)) ** 2 for i, x in enumerate(p)); nll += -ll[g] / ln[g]
    if not n:
        return dict(n=0, unparsed=bad)
    return dict(n=n, acc=round(100 * acc / n, 2), acc_norm=round(100 * accn / n, 2), p_gold=round(pg / n, 4), brier=round(br / n, 4),
                nll_per_char=round(nll / n, 4), chance=round(100 / max(1, len(samples[0]['arguments'])), 1), unparsed=bad)


def lean_hflm_class():
    """lm-eval's HFLM, but loglikelihood requests compute logits only for the continuation tokens (logits_to_keep) on
    left-padded batches with an attention mask, instead of full-vocabulary log-softmax over every prompt position.
    Same tokenization (lm-eval's _encode_pair, BOS, left truncation to max_length) and the same (logprob, is_greedy)
    results; a 2.6K-token 5-shot prompt needs a few MB of logits instead of ~1.4 GB, so MMLU 5-shot fits beside the trainer."""
    import torch
    from lm_eval.models.huggingface import HFLM

    class LeanHFLM(HFLM):
        def _loglikelihood_tokens(self, requests, disable_tqdm=False, override_bs=None):
            groups = {}                                          # identical inputs (e.g. the 4 letters of one MMLU question): one forward
            for i, (_, ctx, cont) in enumerate(requests):
                inp = (ctx + cont)[-(self.max_length + 1):][:-1]
                groups.setdefault(tuple(inp), []).append((i, cont[-len(inp):] if len(cont) > len(inp) else cont))
            order = sorted(((list(key), members) for key, members in groups.items()), key=lambda x: -len(x[0]))
            res = [None] * len(requests); k, bs = 0, self.batch_size_per_gpu
            pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
            while k < len(order):
                chunk = order[k:k + bs]
                try:
                    T = max(len(inp) for inp, _ in chunk); K = max(len(cont) for _, members in chunk for _, cont in members)
                    ids = torch.full((len(chunk), T), pad, dtype=torch.long); att = torch.zeros((len(chunk), T), dtype=torch.long)
                    for j, (inp, _) in enumerate(chunk):
                        ids[j, T - len(inp):] = torch.tensor(inp); att[j, T - len(inp):] = 1
                    with torch.no_grad():
                        lg = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device), logits_to_keep=K).logits.float()
                    lp = torch.log_softmax(lg, -1)
                    for j, (_, members) in enumerate(chunk):
                        for i, cont in members:
                            c = len(cont); x = lp[j, K - c:]                  # the last c positions predict the c continuation tokens
                            t = torch.tensor(cont, device=x.device)
                            res[i] = (float(x.gather(1, t[:, None]).sum()), bool((x.argmax(-1) == t).all()))
                    k += len(chunk)
                except torch.OutOfMemoryError:
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2); gc.collect(); torch.cuda.empty_cache()
            return res

    return LeanHFLM


def clean_bpb(model, tok, d, n_docs):
    """Bits per byte on held-out documents verified absent from the training reels (val_clean18.py), the same way the
    trainer computes its validation BPB: <|eot|> + the first 6,000 characters (at most 2,048 tokens), total nats / (UTF-8 bytes x ln 2).
    The trainer's own validation set is not clean: about half of its documents are in the training data."""
    import torch, torch.nn.functional as Fn
    bos = tok.convert_tokens_to_ids('<|eot|>'); out = {}
    for f in sorted(glob.glob(f'{d}/*.jsonl')):
        nats = byts = 0.0
        for line in list(open(f))[:n_docs]:
            t = json.loads(line)['t'][:6000]
            enc = tok.encode(t, add_special_tokens=False)
            if len(enc) > 2048:                                  # full-vocabulary logits of 2K positions are ~0.5 GB: stay well inside the cap
                enc = enc[:2048]; t = tok.decode(enc)
            ids = torch.tensor([[bos] + enc], device='cuda')
            with torch.no_grad():
                lg = model(input_ids=ids).logits[0, :-1].float()
            nats += float(Fn.cross_entropy(lg, ids[0, 1:], reduction='sum')); byts += len(t.encode())
            del lg
        out[os.path.basename(f)[:-6]] = round(nats / (byts * math.log(2)), 4)
    if out:
        out['mean'] = round(sum(out.values()) / len(out), 4)
    return out


def mmlu_pro_block(model, tok, per_cat, batch):
    """MMLU-Pro, multiple-choice letters (the MC form used in OlmoBaseEval's held-out set), 5-shot with the five
    validation exemplars of the same category, first `per_cat` test questions of each of the 14 categories. The letter
    is scored from one forward (eval_frontier18's scorer, whose gold-answer control reads 100%)."""
    import collections, torch
    import fmt18 as F
    from eval_frontier18 import LM as FLM, mc_task
    from hf17load import ld
    lm = object.__new__(FLM)                                  # the frontier scorer around the model already loaded
    lm.torch, lm.tok, lm.bos, lm.batch, lm.model = torch, tok, tok.convert_tokens_to_ids('<|eot|>'), batch, model
    test = list(ld('TIGER-Lab/MMLU-Pro', None, 'test')); val = list(ld('TIGER-Lab/MMLU-Pro', None, 'validation'))
    by_t, by_v = collections.defaultdict(list), collections.defaultdict(list)
    for r in sorted(test, key=lambda r: r['question_id']):
        by_t[r['category']].append(r)
    for r in val:
        by_v[r['category']].append(r)
    recs, per, too_long = [], {}, 0
    for cat in sorted(by_t):
        shots = (f'The following are multiple choice questions (with answers) about {cat}.\n\n' +
                 ''.join(F.mcq(r['question'], r['options'], F.L[r['answer_index']]) + '\n\n' for r in by_v[cat][:5]))
        items = [(r['question_id'], r['question'], r['options'], r['answer_index']) for r in by_t[cat][:per_cat]]
        rc, skipped = mc_task(lm, 'mmlu_pro', items, shots, False)
        too_long += skipped; recs += rc
        per[cat] = round(100 * sum(x['ok'] for x in rc) / max(1, len(rc)), 1)
    n = len(recs)
    return dict(n=n, acc=round(100 * sum(x['ok'] for x in recs) / max(1, n), 2), p_gold=round(sum(x['p_gold'] for x in recs) / max(1, n), 4),
                too_long=too_long, chance=10.0, by_category=per)


def lm_tasks(lm, tm, tasks, limit, fewshot, samples=True, max_toks=None):
    import lm_eval
    return lm_eval.simple_evaluate(model=lm, tasks=tasks, num_fewshot=fewshot, limit=limit, task_manager=tm, batch_size=lm.batch_size,
                                   bootstrap_iters=0, log_samples=samples, gen_kwargs=f'max_gen_toks={max_toks}' if max_toks else None)


def guarded(lm, batch, name, out, fn):
    """One lm-eval block: on CUDA out-of-memory halve the batch and try again; any other failure is recorded, not raised."""
    while True:
        lm.batch_size_per_gpu = batch; gc.collect(); torch.cuda.empty_cache()
        try:
            return fn()
        except torch.OutOfMemoryError:
            if batch <= 1:
                out['errors'][name] = 'CUDA out of memory at batch 1'; print('EVAL18_BLOCK_FAILED', name, out['errors'][name], flush=True)
                return None
            batch = max(1, batch // 2); print('EVAL18_OOM', name, 'retry with batch', batch, flush=True)
        except Exception as e:
            out['errors'][name] = f'{type(e).__name__}: {e}'[:300]; print('EVAL18_BLOCK_FAILED', name, out['errors'][name], flush=True)
            return None


def generate(model, tok, prompts, max_new, stops, batch=16):
    out = []; i = 0
    while i < len(prompts):
        try:
            enc = tok(prompts[i:i + batch], return_tensors='pt', padding=True).to('cuda'); enc.pop('token_type_ids', None)
            with torch.no_grad():
                y = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, stop_strings=stops, tokenizer=tok)
        except torch.OutOfMemoryError:
            if batch <= 1:
                raise
            batch = max(1, batch // 2); enc = y = None; gc.collect(); torch.cuda.empty_cache()
            print('EVAL18_OOM generate retry with batch', batch, flush=True); continue
        for j in range(y.shape[0]):
            t = tok.decode(y[j, enc['input_ids'].shape[1]:], skip_special_tokens=True)
            cut = min([t.find(s) for s in stops if s in t] or [len(t)])
            out.append(t[:cut])
        i += y.shape[0]
    return out


def run_tests(rows):
    import pt_exec
    with mp.get_context('spawn').Pool(8) as pool:
        return [s.split(':')[0] for _, s in pool.map(pt_exec.run, [json.dumps(r) for r in rows])]


PLUS = dict(site=True, cpu=60, mem_gb=4, wall=120, preload=['numpy'])   # EvalPlus suites import numpy and run thousands of inputs


def he_rows(ids, base, plus, codes):
    """Rows for pt_exec: HumanEval base tests and HumanEval+ tests for the same completed programs."""
    st = [dict(uid=t, code=c, tests=[base[t]['test'] + f"\ncheck({base[t]['entry_point']})", 'assert True', 'assert True']) for t, c in zip(ids, codes)]
    # HumanEval/32: the EvalPlus test fails even for EvalPlus's own canonical solution in this harness (plus_ctl18.py), so it is left out of HE+
    sp = [dict(uid=t, code=c, tests=[plus[t]['test'] + f"\ncheck({plus[t]['entry_point']})", 'assert True', 'assert True'], **PLUS) for t, c in zip(ids, codes) if t in plus and t != 'HumanEval/32']
    return st, sp


def mbpp_rows(docs, codes):
    """MBPP+ problems: the 3 base asserts (with the problem's own imports, e.g. math) and the full plus suite."""
    st, sp = [], []
    for d, c in zip(docs, codes):
        imp = '\n'.join(d.get('test_imports') or [])
        base = list(d['test_list'][:3]) + ['assert True'] * (3 - min(3, len(d['test_list'])))
        st.append(dict(uid=str(d['task_id']), code=c, tests=[imp + '\n' + base[0]] + base[1:]))
        sp.append(dict(uid=str(d['task_id']), code=c, tests=[imp + '\n' + d['test'], 'assert True', 'assert True'], **PLUS))
    return st, sp


def code_block(model, tok, n_he, n_mbpp, he_toks=384, mbpp_toks=320, batch=16):
    from hf17load import ld
    res = {}
    if n_he:
        base = {r['task_id']: r for r in ld('openai/openai_humaneval', None, 'test')}
        plus = {r['task_id']: r for r in ld('evalplus/humanevalplus', None, 'test')}
        ids = sorted(base, key=lambda t: int(t.split('/')[1])); ids = ids[::max(1, len(ids) // n_he)][:n_he]
        t0 = time.time(); gens = generate(model, tok, [base[t]['prompt'] for t in ids], he_toks, HE_STOP, batch)
        code = [base[t]['prompt'] + g for t, g in zip(ids, gens)]
        rb, rp = he_rows(ids, base, plus, code); st, sp = run_tests(rb), run_tests(rp)
        res['humaneval'] = dict(n=len(ids), pass_at_1=round(100 * sum(s == 'pass' for s in st) / len(ids), 2), s=round(time.time() - t0))
        res['humaneval_plus'] = dict(n=len(sp), pass_at_1=round(100 * sum(s == 'pass' for s in sp) / max(1, len(sp)), 2), timeouts=sum(s == 'timeout' for s in sp))
        res['humaneval']['sample'] = gens[0][:300]
    if n_mbpp:
        import lm_eval
        src = open(os.path.join(os.path.dirname(lm_eval.__file__), 'tasks', 'mbpp', 'utils.py')).read()
        fn = next(f for f in ast.parse(src).body if isinstance(f, ast.FunctionDef) and f.name == 'list_fewshot_samples')
        shots = ast.literal_eval(fn.body[0].value)                  # lm-eval's three few-shot problems, read without importing the module
        text = lambda d: MBPP_TMPL.format(text=d.get('prompt') or d['text'], t0=d['test_list'][0], t1=d['test_list'][1], t2=d['test_list'][2])
        head = '\n\n'.join(text(s) + s['code'] + '\n[DONE]' for s in shots) + '\n\n'
        docs = list(ld('evalplus/mbppplus', None, 'test')); docs = docs[::max(1, len(docs) // n_mbpp)][:n_mbpp]
        t0 = time.time(); gens = generate(model, tok, [head + text(d) for d in docs], mbpp_toks, ['[DONE]'], max(1, batch // 2))
        rb, rp = mbpp_rows(docs, gens); st, sp = run_tests(rb), run_tests(rp)
        res['mbpp'] = dict(n=len(docs), pass_at_1=round(100 * sum(s == 'pass' for s in st) / len(docs), 2), s=round(time.time() - t0), sample=gens[0][:300])
        res['mbpp_plus'] = dict(n=len(docs), pass_at_1=round(100 * sum(s == 'pass' for s in sp) / len(docs), 2), timeouts=sum(s == 'timeout' for s in sp))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--cfg', default=R + '/kf7b65_cfg.json'); ap.add_argument('--tok', default=R + '/tok17/bpe65536_r1.json')
    ap.add_argument('--mem-frac', type=float, default=0.12); ap.add_argument('--batch', type=int, default=32)
    # defaults = the per-1000-step subset. Measured beside the trainer on 2026-11-10 with --mc 200 --mc5 5 --gen 100 --qa 100 --he 82
    # --mbpp 100 and lm-eval's 256-token limit: 2146 s (mc 445, gen 972, code 717) at -22% trainer speed, far too much.
    ap.add_argument('--mc', type=int, default=150); ap.add_argument('--mc5', type=int, default=3)
    ap.add_argument('--gen', type=int, default=40, help='gsm8k_cot problems'); ap.add_argument('--gsm-toks', type=int, default=200)
    ap.add_argument('--qa', type=int, default=50, help='triviaqa and nq_open questions each'); ap.add_argument('--qa-toks', type=int, default=24)
    ap.add_argument('--he', type=int, default=41); ap.add_argument('--he-toks', type=int, default=224)
    ap.add_argument('--mbpp', type=int, default=48); ap.add_argument('--mbpp-toks', type=int, default=192)
    # generation is cached decoding: little memory (no full-sequence logits), but beside the trainer every step costs ~0.15 s whatever
    # the batch, so its batch is set apart from --batch (which the watcher shrinks when GPU memory is short) and kept large
    ap.add_argument('--gen-batch', type=int, default=8)
    ap.add_argument('--bpb-dir', default='/opt/data17/val_clean18', help='held-out docs absent from the training reels; empty skips')
    ap.add_argument('--bpb-docs', type=int, default=150)
    ap.add_argument('--bpb-dir2', default='/opt/data17/val_clean18b',
                    help='held-out docs absent from BOTH workers\' shards (val_clean18 was checked against worker 1 only; 18 of its 863 docs are in worker 0\'s shard); empty skips')
    ap.add_argument('--bpb-only', action='store_true', help='only the clean BPB blocks (backfill of older checkpoints)')
    ap.add_argument('--mmlu-pro', type=int, default=20, help='MMLU-Pro questions per category (14 categories), 5-shot letters; 0 skips')
    ap.add_argument('--full-logits', action='store_true', help="lm-eval's own loglikelihood (full-vocabulary logits at every position)")
    ap.add_argument('--check-lean', type=int, default=0, help='compare lean and full loglikelihoods on N hellaswag items, then exit')
    a = ap.parse_args()
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    torch.backends.cuda.enable_cudnn_sdp(False)
    from transformers import PreTrainedTokenizerFast
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    from lm_eval17 import build_direct
    t0 = time.time()
    tok = PreTrainedTokenizerFast(tokenizer_file=a.tok, bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
    model = build_direct(a.ckpt, a.cfg)
    LM = HFLM if a.full_logits else lean_hflm_class()
    lm = LM(pretrained=model, tokenizer=tok, batch_size=a.batch, max_length=4096, add_bos_token=True)
    tm = TaskManager(include_path=R + '/evals17/tasks')
    if a.check_lean:                                           # positive control: both loglikelihood paths on the same requests
        full = HFLM(pretrained=model, tokenizer=tok, batch_size=4, max_length=4096, add_bos_token=True)
        ra = lm_tasks(lm, tm, ['hellaswag', 'arc_challenge'], a.check_lean, None)['samples']
        rb = lm_tasks(full, tm, ['hellaswag', 'arc_challenge'], a.check_lean, None)['samples']
        diffs, same_pred = [], 0
        for t in ra:
            for x, y in zip(ra[t], rb[t]):
                la = [float(v[0][0]) for v in x['resps']]; lb = [float(v[0][0]) for v in y['resps']]
                diffs += [abs(p - q) for p, q in zip(la, lb)]; same_pred += int(max(range(len(la)), key=la.__getitem__) == max(range(len(lb)), key=lb.__getitem__))
        n = sum(len(v) for v in ra.values())
        print('CHECK_LEAN requests', len(diffs), 'max |dlogprob|', round(max(diffs), 4), 'mean', round(sum(diffs) / len(diffs), 5), 'same argmax', same_pred, 'of', n, flush=True)
        return
    out = dict(ckpt=a.ckpt, step=int(re.search(r'step_(\d+)', a.ckpt).group(1)) if re.search(r'step_(\d+)', a.ckpt) else None, mc={}, gen={}, code={}, seconds={}, errors={})
    t1 = time.time(); out['seconds']['load'] = round(t1 - t0)
    if a.bpb_dir and os.path.isdir(a.bpb_dir):
        try:
            out['bpb_clean'] = clean_bpb(model, tok, a.bpb_dir, a.bpb_docs)
        except Exception as e:
            out['errors']['bpb_clean'] = f'{type(e).__name__}: {e}'[:300]
        out['seconds']['bpb'] = round(time.time() - t1); t1 = time.time()
    if a.bpb_dir2 and os.path.isdir(a.bpb_dir2):
        try:
            out['bpb_clean2'] = clean_bpb(model, tok, a.bpb_dir2, a.bpb_docs)
        except Exception as e:
            out['errors']['bpb_clean2'] = f'{type(e).__name__}: {e}'[:300]
        out['seconds']['bpb2'] = round(time.time() - t1); t1 = time.time()
    if a.bpb_only:
        json.dump(out, open(a.out, 'w'), indent=1)
        print('EVAL18_BPB', json.dumps(dict(step=out['step'], bpb_clean=(out.get('bpb_clean') or {}).get('mean'), bpb_clean2=(out.get('bpb_clean2') or {}).get('mean'))), flush=True)
        return
    if a.mc:
        r = guarded(lm, a.batch, 'mc', out, lambda: lm_tasks(lm, tm, list(NORM + PLAIN), a.mc, None))
        for t in (NORM + PLAIN if r else ()):
            out['mc'][t] = mc_stats(r['samples'][t], t in NORM)
    for blk, tasks5 in ((('mmlu', ['mmlu_continuation', 'mmlu']), ('ceval', ['ceval-valid'])) if a.mc5 else ()):
        # 5-shot prompts run to 2.6K tokens and lm-eval sends the longest first: start small
        r = guarded(lm, max(1, a.batch // 16), blk, out, lambda: lm_tasks(lm, tm, tasks5, a.mc5, 5))
        shots = 5
        if not r and 'out of memory' in out['errors'].get(blk, ''):
            # beside the trainer the eval may get as little as ~16 GiB, 14 of them weights: 2.6K-token 5-shot prompts do not
            # fit even one at a time. Then the same questions 0-shot, reported under their own names (never mixed with 5-shot).
            r = guarded(lm, max(1, a.batch // 4), blk + '_0shot', out, lambda: lm_tasks(lm, tm, tasks5, a.mc5, 0)); shots = 0
            if r:
                out['errors'].pop(blk, None); out['errors'][blk + '_5shot'] = 'skipped: out of memory, scored 0-shot instead'
        if not r:
            continue
        # lm-eval names the cloze tasks mmlu_<subject>_continuation and the letter tasks mmlu_<subject>
        for grp, sel, norm in (('mmlu_cloze', lambda t: t.startswith('mmlu_') and t.endswith('_continuation'), False),
                               ('mmlu_letters', lambda t: t.startswith('mmlu_') and not t.endswith('_continuation'), False),
                               ('ceval_letters', lambda t: t.startswith('ceval-valid_'), False)):
            ss = [s for t, v in r['samples'].items() if sel(t) for s in v]
            if ss:
                out['mc'][grp if shots == 5 else grp + '_0shot'] = mc_stats(ss, norm)
    if a.mmlu_pro:
        try:
            out['mc']['mmlu_pro'] = mmlu_pro_block(model, tok, a.mmlu_pro, max(1, a.batch // 4))
        except Exception as e:
            out['errors']['mmlu_pro'] = f'{type(e).__name__}: {e}'[:300]; print('EVAL18_BLOCK_FAILED mmlu_pro', out['errors']['mmlu_pro'], flush=True)
    t2 = time.time(); out['seconds']['mc'] = round(t2 - t1)
    if a.gen:
        r = guarded(lm, a.gen_batch, 'gsm8k_cot', out, lambda: lm_tasks(lm, tm, ['gsm8k_cot'], a.gen, None, samples=False, max_toks=a.gsm_toks)['results']['gsm8k_cot'])
        if r:
            out['gen']['gsm8k_cot_8shot'] = {k.split(',')[1] if ',' in k else k: round(100 * v, 2) for k, v in r.items() if k.startswith('exact_match') and 'stderr' not in k}
    if a.qa:                                                   # short answers: the scorer cuts at the first newline, 24 tokens are plenty
        r = guarded(lm, 2 * a.gen_batch, 'triviaqa_nq', out, lambda: lm_tasks(lm, tm, ['triviaqa', 'nq_open'], a.qa, 5, samples=False, max_toks=a.qa_toks)['results'])
        for t in (('triviaqa', 'nq_open') if r else ()):
            out['gen'][t + '_5shot'] = {'exact_match': round(100 * next(v for k, v in r[t].items() if k.startswith('exact_match') and 'stderr' not in k), 2)}
    t3 = time.time(); out['seconds']['gen'] = round(t3 - t2)
    if a.he or a.mbpp:
        tok.padding_side = 'left'
        for name, he, mb in (('humaneval', a.he, 0), ('mbpp', 0, a.mbpp)):
            if he or mb:
                gc.collect(); torch.cuda.empty_cache()
                try:
                    out['code'].update(code_block(model, tok, he, mb, a.he_toks, a.mbpp_toks, 2 * a.gen_batch))
                except Exception as e:
                    out['errors'][name] = f'{type(e).__name__}: {e}'[:300]; print('EVAL18_BLOCK_FAILED', name, out['errors'][name], flush=True)
    out['seconds']['code'] = round(time.time() - t3); out['seconds']['total'] = round(time.time() - t0)
    json.dump(out, open(a.out, 'w'), indent=1)
    core = [out['mc'][t]['acc_norm'] for t in NORM if out['mc'].get(t, {}).get('n')] + [out['mc'][t]['acc'] for t in PLAIN if out['mc'].get(t, {}).get('n')]
    line = dict(step=out['step'], core9=round(sum(core) / len(core), 2) if core else None,
                **{t: (out['mc'][t]['acc_norm'] if t in NORM else out['mc'][t]['acc']) for t in out['mc'] if out['mc'][t].get('n')},
                **{'p_' + t: out['mc'][t]['p_gold'] for t in ('mmlu_cloze', 'mmlu_letters', 'mmlu_cloze_0shot', 'mmlu_letters_0shot', 'mmlu_pro', 'hellaswag', 'arc_challenge') if out['mc'].get(t, {}).get('n')},
                **{k: (v.get('strict-match', v.get('exact_match'))) for k, v in out['gen'].items()},
                **{k: v['pass_at_1'] for k, v in out['code'].items() if isinstance(v, dict) and 'pass_at_1' in v},
                **({'bpb_clean': out['bpb_clean'].get('mean')} if out.get('bpb_clean') else {}),
                **({'bpb_clean2': out['bpb_clean2'].get('mean')} if out.get('bpb_clean2') else {}), s=out['seconds']['total'],
                **({'failed_blocks': sorted(out['errors'])} if out['errors'] else {}))
    if not (out['mc'] or out['gen'] or out['code'] or out.get('bpb_clean')):
        print('EVAL18_ALL_BLOCKS_FAILED', json.dumps(out['errors']), flush=True); sys.exit(1)
    print('EVAL18', json.dumps(line), flush=True)


if __name__ == '__main__':
    main()
