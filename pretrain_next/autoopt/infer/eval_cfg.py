"""lm-eval for one Epode model config (same cfg format as the engine: env set before import, force = module globals after
init), with per-sample logs, so two configs can be compared item by item (compare_evals.py)."""
import argparse, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--cfg', default='{}')
ap.add_argument('--tasks', required=True)
ap.add_argument('--limit', type=int, default=None)
ap.add_argument('--fewshot', type=int, default=None)
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--out', required=True)
A = ap.parse_args()
cfg = json.loads(A.cfg)
for k, v in cfg.get('env', {}).items():
    os.environ[k] = str(v)

import torch                                                    # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: E402
import lm_eval                                                  # noqa: E402
from lm_eval.models.huggingface import HFLM                     # noqa: E402

torch.set_num_threads(2)
model = AutoModelForCausalLM.from_pretrained(A.model, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
mod = sys.modules[type(model).__module__]
for k, v in cfg.get('force', {}).items():
    setattr(mod, k, v)
paths = {k: getattr(mod, k, None) for k in ('MOE_FUSED', 'FUSED_STEP', 'FUSED_PREFILL', 'FAST_GEN', 'MOE_GROUPED', 'GQA_FOLD',
                                           'MOE_DENSE_MAX', 'MOE_BMM_MAX', 'FP8')}
tok = AutoTokenizer.from_pretrained(A.model, trust_remote_code=True)
lm = HFLM(pretrained=model, tokenizer=tok, batch_size=A.batch, max_length=model.config.max_position_embeddings)
t = time.time()
r = lm_eval.simple_evaluate(model=lm, tasks=A.tasks.split(','), limit=A.limit, num_fewshot=A.fewshot, log_samples=True,
                            random_seed=0, numpy_random_seed=0, torch_random_seed=0, fewshot_random_seed=0)
os.makedirs(A.out, exist_ok=True)
json.dump(dict(cfg=cfg, paths=paths, model=A.model, secs=time.time() - t, results=r['results']),
          open(os.path.join(A.out, 'summary.json'), 'w'), indent=1, default=str)
for task, samples in r['samples'].items():
    with open(os.path.join(A.out, f'samples_{task}.jsonl'), 'w') as f:
        for s in samples:
            keep = {k: s.get(k) for k in ('doc_id', 'acc', 'acc_norm', 'exact_match', 'filtered_resps', 'target')}
            f.write(json.dumps(keep, default=str) + '\n')
print('EVAL_DONE', json.dumps({k: {m: v for m, v in d.items() if isinstance(v, float)} for k, d in r['results'].items()}))
