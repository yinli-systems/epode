"""Fast letter-choice scoring with vLLM (2026-11-15) for lm-eval multiple-choice tasks whose choices are single letters
(mmlu: A-D, leaderboard_mmlu_pro: A-J). lm-eval's own vLLM path scores each choice as a separate prompt with
prompt_logprobs, which turns prefix caching off and repeats the 5-shot context once per choice, so it is no faster than HF.
Here each question is ONE prompt (the lm-eval context, built by lm-eval itself: same template, 5 exemplars, fewshot seed
1234), prefix caching stays on (the exemplars of a subject are shared), and one decode step returns the log-probabilities
of the choice tokens (allowed_token_ids = the letters, processed log-probs). For single-token continuations this is the
same quantity lm-eval's HFLM compares (log P(letter | context)), so acc must match HF; checked against HF on each run's
control model before use. Tokenisation as HFLM._encode_pair (trailing spaces of the context move to the continuation,
BOS only if the tokenizer adds one, left truncation to the model length).
usage: vllm_mc.py --model HF_ID --tasks mmlu[,leaderboard_mmlu_pro] --out DIR [--shots 5] [--util 0.85] [--limit N]"""
def main():
    import argparse, json, os, sys, time
    from collections import defaultdict
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--tasks', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--shots', type=int, default=5); ap.add_argument('--util', type=float, default=0.85)
    ap.add_argument('--limit', type=int, default=None); ap.add_argument('--include', default='/opt/keyframe-v12-20261106/evals17/tasks')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    from transformers import AutoTokenizer
    from lm_eval.tasks import TaskManager, get_task_dict
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    bos = bool(getattr(tok, 'add_bos_token', False)) and tok.bos_token_id is not None
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    def leaves(d):
        for k, v in d.items():
            if isinstance(v, dict): yield from leaves(v)
            else: yield v
    summary = {}
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=a.model, dtype='bfloat16', gpu_memory_utilization=a.util, seed=1234, trust_remote_code=True, attention_backend="TRITON_ATTN",
              enable_prefix_caching=True, max_logprobs=20, logprobs_mode='processed_logprobs')
    L = llm.llm_engine.model_config.max_model_len - 1
    print('VMC_LOADED', round(time.time() - t0), 's bos', bos, 'max_len', L + 1, flush=True)
    for group in a.tasks.split(','):
        t1 = time.time(); tm = TaskManager(include_path=a.include)
        tasks = list(leaves(get_task_dict([group], tm)))
        prompts, meta = [], []
        for task in tasks:
            task.set_config(key='num_fewshot', value=a.shots); task.set_fewshot_seed(seed=1234)
            task.build_all_requests(limit=a.limit, rank=0, world_size=1)
            by = defaultdict(list)
            for ins in task.instances: by[ins.doc_id].append(ins)
            for did, ins in by.items():
                ins.sort(key=lambda x: x.idx); ctx = ins[0].arguments[0]
                assert all(x.arguments[0] == ctx for x in ins), 'contexts differ within a question'
                n = len(ctx) - len(ctx.rstrip()); c0 = ctx[:-n] if n else ctx
                cids = enc(c0); ids = []
                for x in ins:
                    cont = (ctx[-n:] if n else '') + x.arguments[1]; w = enc(c0 + cont)[len(cids):]
                    if len(w) != 1: raise SystemExit(f'{task.config.task}: choice {cont!r} is {len(w)} tokens, not 1')
                    ids.append(w[0])
                if len(set(ids)) != len(ids): raise SystemExit(f'{task.config.task}: two choices share a token')
                p = ([tok.bos_token_id] if bos else []) + cids
                prompts.append((TokensPrompt(prompt_token_ids=p[-L:]), SamplingParams(max_tokens=1, temperature=0.0, logprobs=len(ids), allowed_token_ids=ids)))
                doc = ins[0].doc; g = task.doc_to_target(doc)
                choices = task.doc_to_choice(doc)
                gold = g if isinstance(g, int) else choices.index(g)
                meta.append((task.config.task, did, ids, gold))
        outs = llm.generate([p for p, _ in prompts], [s for _, s in prompts], use_tqdm=False)
        per = defaultdict(lambda: [0, 0]); miss = 0
        with open(f'{a.out}/{group}.samples.jsonl', 'w') as fo:
            for (tname, did, ids, gold), o in zip(meta, outs):
                lp = o.outputs[0].logprobs[0]; s = [lp[i].logprob if i in lp else float('-inf') for i in ids]
                miss += sum(i not in lp for i in ids); pred = max(range(len(s)), key=lambda k: s[k])
                per[tname][0] += pred == gold; per[tname][1] += 1
                fo.write(json.dumps(dict(task=tname, doc_id=did, gold=gold, pred=pred, lp=[round(x, 4) for x in s])) + '\n')
        tot = [sum(v[0] for v in per.values()), sum(v[1] for v in per.values())]
        res = {group: {'acc,none': tot[0] / tot[1], 'n': tot[1], 'missing_logprobs': miss}}
        for k, v in per.items(): res[k] = {'acc,none': v[0] / v[1], 'n': v[1]}
        summary[group] = res
        json.dump(res, open(f'{a.out}/{group}.json', 'w'), indent=1)
        print('VMC_DONE', group, round(time.time() - t1), 's', tot[1], 'questions acc', round(100 * tot[0] / tot[1], 2), 'missing', miss, flush=True)
    json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1); print('VMC_ALL_DONE', round(time.time() - t0), 's', flush=True)

if __name__ == '__main__':      # vLLM starts its engine with spawn: the module must be importable without side effects
    main()
