import os
"""Full lm-eval benchmarks of one 7B training checkpoint, read directly from the .pt (bf16 weights via lm_eval17.build_direct,
the same EpodeForCausalLM as the HF export) with lm-eval's own HFLM (full logits), BOS prepended. Task settings match the
step-8000..10000 full suites (runs17/suite_full.sh): 0-shot core9, 5-shot MMLU and MMLU-Pro, 8-shot GSM8K CoT, ...
Every item is written to <out>/<name>.samples.jsonl (question, target, model output or option log-likelihoods, per-item score).
--shard i/n scores every n-th item starting at i (single tasks only), so one long task can run in n processes.
Full runs (no --limit / --shard) reuse built requests and tokenised (context, continuation) pairs from /opt/t18/evalcache
(hf17/evalcache17.py, 2026-11-15); scores are unchanged, only the rebuild / re-tokenisation is skipped. KF_EVALCACHE=0 turns it off.
usage: fulleval7b.py --ckpt X.pt --out DIR --specs "task[,task]:shots:batch[:gen_kwargs]" ... [--limit N] [--shard i/n]"""
import argparse, json, os, sys, time
sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17'); sys.path.insert(0, '/opt/剪辑小模型')
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--specs', nargs='+', required=True); ap.add_argument('--limit', type=float, default=None)
ap.add_argument('--mem-frac', type=float, default=0.0); ap.add_argument('--shard', default='')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
import evalcache17                   # before lm_eval: its cache module reads LM_HARNESS_CACHE_PATH at import
use_cache = os.environ.get('KF_EVALCACHE', '1') != '0' and a.limit is None and not a.shard
if use_cache: os.environ['LM_HARNESS_CACHE_PATH'] = evalcache17.request_cache_dir('/opt/keyframe-v12-20261106/evals17/tasks', 1234)
import torch
if a.mem_frac: torch.cuda.set_per_process_memory_fraction(a.mem_frac)
torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import PreTrainedTokenizerFast
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager, get_task_dict
from lm_eval17 import build_direct
class CachedHFLM(HFLM):
    tokcache = None
    def _encode_pair(self, context, continuation):
        if self.tokcache is None: return super()._encode_pair(context, continuation)
        return self.tokcache.get(context, continuation, super()._encode_pair)
R = '/opt/keyframe-v12-20261106'
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
t0 = time.time(); model = build_direct(a.ckpt, R + '/' + os.environ.get('EPODE_SAGA_CFG', 'kf7b65_cfg.json')).eval()
print('FULLEVAL_LOADED', round(time.time() - t0), 's', flush=True)
if os.environ.get('EPODE_EOS'):   # 2026-11-27: chat checkpoints also end with END (id 9); stop generation there as well
    _eos = [int(x) for x in os.environ['EPODE_EOS'].split(',')]; model.config.eos_token_id = _eos
    if getattr(model, 'generation_config', None) is not None: model.generation_config.eos_token_id = _eos
    print('FULLEVAL_EOS', _eos, flush=True)
tm = TaskManager(include_path=R + '/evals17/tasks')
summary = {}
for spec in a.specs:
    parts = spec.split(':'); tasks = parts[0].split(','); shots, batch = int(parts[1]), int(parts[2]); gk = parts[3] if len(parts) > 3 else None
    name = parts[0].split(',')[0] + (('__' + gk.replace('=', '-').replace(',', '_')) if gk else '')
    samples = None
    if a.shard:
        i, n = map(int, a.shard.split('/')); name += f'__s{i}of{n}'; samples = {}
        for t, task in get_task_dict(tasks, tm).items():
            assert not isinstance(task, dict), 'shards are for single tasks'
            samples[t] = list(range(i, len(task.eval_docs), n))
    t1 = time.time()
    # one TokCache per spec, kept across OOM retries (each retry used to re-tokenise everything: MMLU-Pro 32 -> 16 -> 8 -> 4
    # cost ~10 min on 2026-11-15), and the batch that last worked for this spec + memory fraction is the starting batch
    tc = evalcache17.TokCache(R + '/tok17/bpe65536_r1.json', True, f'{name}-{shots}shot') if use_cache else None
    bkey = f'{spec}|{a.mem_frac}'; bok = evalcache17.batch_ok() if use_cache else {}
    if bkey in bok and bok[bkey] < batch: print('FULLEVAL_BATCH start at', bok[bkey], 'instead of', batch, '(last good)', flush=True); batch = bok[bkey]
    while True:
        try:
            lm = CachedHFLM(pretrained=model, tokenizer=tok, batch_size=batch, max_length=4096, add_bos_token=True)
            lm.tokcache = tc
            res = simple_evaluate(model=lm, tasks=tasks, num_fewshot=shots, gen_kwargs=gk, limit=a.limit, samples=samples, task_manager=tm,
                                  cache_requests=use_cache,
                                  confirm_run_unsafe_code=True, random_seed=1234, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234)
            if tc is not None:
                tc.save(); evalcache17.batch_ok(bkey, batch); print('FULLEVAL_TOKCACHE', name, 'hits', tc.hits, 'new', tc.miss, 'batch', batch, flush=True)
            break
        except torch.OutOfMemoryError:
            if batch <= 1: raise
            batch //= 2; torch.cuda.empty_cache(); print('FULLEVAL_OOM retry batch', batch, flush=True)
    r = {t: {k: v for k, v in m.items() if isinstance(v, (int, float))} for t, m in res['results'].items()}
    json.dump(dict(spec=spec, batch=batch, seconds=round(time.time() - t1), results=r, n_samples=res.get('n-samples')), open(f'{a.out}/{name}.json', 'w'), indent=1)
    cut = lambda o, n: json.dumps(o, default=str, ensure_ascii=False)[:n]
    with open(f'{a.out}/{name}.samples.jsonl', 'w') as fo:
        for t, rows in (res.get('samples') or {}).items():
            for x in rows:
                keep = {k: v for k, v in x.items() if isinstance(v, (int, float, str)) and k not in ('doc_hash', 'prompt_hash', 'target_hash')}
                gen = x.get('resps') and isinstance(x['resps'][0][0], str)
                fo.write(json.dumps(dict(task=t, **keep, doc=json.dumps({k: (v[:1500] if isinstance(v, str) else v) for k, v in x['doc'].items()} if isinstance(x.get('doc'), dict) else x.get('doc'), default=str, ensure_ascii=False)[:20000], resps=cut(x.get('resps') if gen else x.get('filtered_resps'), 8000),
                                         filtered=cut(x.get('filtered_resps'), 1500), prompt_tail=cut(x.get('arguments'), 10 ** 7)[-700:] if gen else ''), default=str, ensure_ascii=False) + '\n')
    summary[name] = r
    print('FULLEVAL_DONE', name, round(time.time() - t1), 's', json.dumps({t: {k: round(v, 4) for k, v in m.items() if not k.endswith('stderr,none')} for t, m in r.items()})[:1500], flush=True)
json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1); print('FULLEVAL_ALL_DONE', round(time.time() - t0), 's', flush=True)
