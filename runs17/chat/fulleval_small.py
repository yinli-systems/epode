"""lm-eval 0.4.13 benchmarks of Epode Verse 1B / Canto 3.3B checkpoints (base or chat), with the settings of the 7B suite
(runs17/fulleval7b.py, /opt/t18ev/eval_mid39.sh): lm-eval's own HFLM over the HF port (hf_port.build), BOS prepended,
max length 4096, seeds 1234. Spec = "task[,task]:shots:batch[:gen_kwargs]". Every item goes to <out>/<name>.samples.jsonl.
usage: fulleval_small.py --kind verse1b|canto3b --ckpt X.pt --out DIR --specs SPEC ... [--limit N] [--mem-frac F]"""
import argparse, json, os, sys, time
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
ap = argparse.ArgumentParser(); ap.add_argument('--kind', required=True); ap.add_argument('--ckpt', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--specs', nargs='+', required=True)
ap.add_argument('--limit', type=float, default=None); ap.add_argument('--mem-frac', type=float, default=0.0)
ap.add_argument('--shard', default='', help='i/n: score every n-th item from i (single tasks or groups with first_n few-shot)')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
import torch
if a.mem_frac: torch.cuda.set_per_process_memory_fraction(a.mem_frac)
torch.backends.cuda.enable_cudnn_sdp(False)
import hf_port
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager, get_task_dict
R = '/opt/keyframe-v12-20261106'
t0 = time.time(); model = hf_port.build(a.kind, a.ckpt); tok = hf_port.tokenizer(a.kind)
print('FULLEVAL_LOADED', a.kind, round(time.time() - t0), 's', flush=True)
tm = TaskManager(include_path=R + '/evals17/tasks')
summary = {}
for spec in a.specs:
    parts = spec.split(':'); tasks = parts[0].split(','); shots, batch = (None if parts[1] == '-' else int(parts[1])), int(parts[2])   # '-' = the task's default
    gk = parts[3] if len(parts) > 3 else None
    name = tasks[0] + (('__' + gk.replace('=', '-').replace(',', '_')) if gk else '')
    samples = None
    if a.shard:
        i, n = map(int, a.shard.split('/')); name += f'__s{i}of{n}'; samples = {}
        def leaves(d):
            for k, v in d.items():
                if isinstance(v, dict): yield from leaves(v)
                else: yield (k if isinstance(k, str) else k.group_name if hasattr(k, 'group_name') else str(k)), v
        for t, task in leaves(get_task_dict(tasks, tm)):
            samples[t] = list(range(i, len(task.eval_docs), n))
    t1 = time.time()
    while True:
        try:
            lm = HFLM(pretrained=model, tokenizer=tok, batch_size=batch, max_length=4096, add_bos_token=True)
            res = simple_evaluate(model=lm, tasks=tasks, num_fewshot=shots, gen_kwargs=gk, limit=a.limit, samples=samples, task_manager=tm,
                                  confirm_run_unsafe_code=True, random_seed=1234, numpy_random_seed=1234, torch_random_seed=1234,
                                  fewshot_random_seed=1234)
            break
        except torch.OutOfMemoryError:
            if batch <= 1: raise
            batch //= 2; torch.cuda.empty_cache(); print('FULLEVAL_OOM retry batch', batch, flush=True)
    r = {t: {k: v for k, v in m.items() if isinstance(v, (int, float))} for t, m in res['results'].items()}
    json.dump(dict(spec=spec, kind=a.kind, ckpt=a.ckpt, batch=batch, seconds=round(time.time() - t1), results=r,
                   n_samples=res.get('n-samples')), open(f'{a.out}/{name}.json', 'w'), indent=1)
    cut = lambda o, n: json.dumps(o, default=str, ensure_ascii=False)[:n]
    with open(f'{a.out}/{name}.samples.jsonl', 'w') as fo:
        for t, rows in (res.get('samples') or {}).items():
            for x in rows:
                keep = {k: v for k, v in x.items() if isinstance(v, (int, float, str)) and k not in ('doc_hash', 'prompt_hash', 'target_hash')}
                gen = x.get('resps') and isinstance(x['resps'][0][0], str)
                fo.write(json.dumps(dict(task=t, **keep, resps=cut(x.get('resps') if gen else x.get('filtered_resps'), 8000),
                                         filtered=cut(x.get('filtered_resps'), 1500),
                                         prompt_tail=cut(x.get('arguments'), 10 ** 7)[-700:] if gen else ''), default=str, ensure_ascii=False) + '\n')
    summary[name] = r
    print('FULLEVAL_DONE', name, round(time.time() - t1), 's',
          json.dumps({t: {k: round(v, 4) for k, v in m.items() if not k.endswith('stderr,none')} for t, m in r.items()})[:1500], flush=True)
json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1); print('FULLEVAL_ALL_DONE', round(time.time() - t0), 's', flush=True)
