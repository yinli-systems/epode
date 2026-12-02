#!/usr/bin/env python3
"""full_eval.py: lm-eval 0.4.13 tasks on a native 1B dense checkpoint, loaded like
zh_eval_kb.py (lm_eval17.build_direct, bf16; training tokenizer with <|eot|> as BOS). Generation tasks run greedy; code tasks execute the
model's programs (confirm_run_unsafe_code). usage: full_eval.py CKPT CFG OUT_JSON TASKS NUM_FEWSHOT"""
import sys, json, time, torch, os
ck, cfg, out, tasks, nfs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(','), int(sys.argv[5])
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FE_MEMFRAC', '0.3')))   # MMLU 5-shot needs more (OOM at 0.3 / batch 32)
BS = int(os.environ.get('FE_BATCH', '32'))
from lm_eval17 import build_direct
from transformers import PreTrainedTokenizerFast
import lm_eval
from lm_eval.tasks import TaskManager
from lm_eval.models.huggingface import HFLM
tok = PreTrainedTokenizerFast(tokenizer_file='/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
lm = HFLM(pretrained=build_direct(ck, cfg), tokenizer=tok, batch_size=BS, max_length=4096, add_bos_token=True)
t0 = time.time()
LIM = float(os.environ['FE_LIMIT']) if os.environ.get('FE_LIMIT') else None; SMP = os.environ.get('FE_SAMPLES')   # diagnostics: limit + dump samples
res = lm_eval.simple_evaluate(model=lm, tasks=tasks, num_fewshot=nfs, batch_size=BS, bootstrap_iters=0, log_samples=bool(SMP), limit=LIM, confirm_run_unsafe_code=True,
                              task_manager=TaskManager(include_path=os.environ['FE_INCLUDE']) if os.environ.get('FE_INCLUDE') else None)
if SMP: json.dump({t: [dict(doc=x.get('doc'), arguments=str(x.get('arguments'))[-1500:], resps=x.get('resps'), filtered=x.get('filtered_resps'), metrics={k: x.get(k) for k in ('pass_at_1', 'pass@1')}) for x in v] for t, v in res['samples'].items()}, open(SMP, 'w'), indent=1, default=str)
json.dump(dict(ckpt=ck, num_fewshot=nfs, results=res['results'], seconds=round(time.time() - t0)), open(out, 'w'), indent=1, default=str)
for t, r in res['results'].items():
    print('FULLEVAL', t, json.dumps({k: round(v * 100, 2) for k, v in r.items() if isinstance(v, float) and 'stderr' not in k}), flush=True)
print('FULLEVAL_DONE', round(time.time() - t0), 's', flush=True)
