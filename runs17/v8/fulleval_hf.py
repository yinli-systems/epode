"""fulleval7b.py for a public Hugging Face base model (7B baselines, 2026-11-14): the same task files (evals17/tasks), specs,
seeds and lm-eval HFLM path as our checkpoints, so the numbers compare directly. A BOS token is prepended only when the
model's own tokenizer adds one by default (Llama 1/2); ours is always scored with BOS, as it was trained.
usage: fulleval_hf.py --model HF_ID --out DIR --specs "task[,task]:shots:batch[:gen_kwargs]" ... [--mem-frac F] [--limit N]"""
import argparse, json, os, sys, time
sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17'); sys.path.insert(0, '/opt/keyframe-v12-20261106')
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--specs', nargs='+', required=True); ap.add_argument('--limit', type=float, default=None)
ap.add_argument('--mem-frac', type=float, default=0.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
import torch
if a.mem_frac: torch.cuda.set_per_process_memory_fraction(a.mem_frac)
torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import AutoModelForCausalLM, AutoTokenizer
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
R = '/opt/keyframe-v12-20261106'
t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
bos = bool(getattr(tok, 'add_bos_token', False)) and tok.bos_token_id is not None
print('FULLEVAL_LOADED', round(time.time() - t0), 's', 'params', sum(p.numel() for p in model.parameters()), 'bos', bos, flush=True)
tm = TaskManager(include_path=R + '/evals17/tasks')
summary = {}
for spec in a.specs:
    parts = spec.split(':'); tasks = parts[0].split(','); shots, batch = int(parts[1]), int(parts[2]); gk = parts[3] if len(parts) > 3 else None
    name = parts[0].split(',')[0] + (('__' + gk.replace('=', '-').replace(',', '_')) if gk else '')
    t1 = time.time()
    while True:
        try:
            lm = HFLM(pretrained=model, tokenizer=tok, batch_size=batch, add_bos_token=bos)
            res = simple_evaluate(model=lm, tasks=tasks, num_fewshot=shots, gen_kwargs=gk, limit=a.limit, task_manager=tm,
                                  confirm_run_unsafe_code=True, random_seed=1234, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234)
            break
        except torch.OutOfMemoryError:
            if batch <= 1: raise
            batch //= 2; torch.cuda.empty_cache(); print('FULLEVAL_OOM retry batch', batch, flush=True)
    r = {t: {k: v for k, v in m.items() if isinstance(v, (int, float))} for t, m in res['results'].items()}
    json.dump(dict(spec=spec, batch=batch, seconds=round(time.time() - t1), max_length=lm.max_length, results=r, n_samples=res.get('n-samples')),
              open(f'{a.out}/{name}.json', 'w'), indent=1)
    cut = lambda o, n: json.dumps(o, default=str, ensure_ascii=False)[:n]              # per-item rows, as fulleval7b.py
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
