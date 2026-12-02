#!/usr/bin/env python3
"""CLUE (7 subtasks, our clue_tasks yamls) on a native 1B dense checkpoint, same settings as run_nlu.sh used for the other
models (0-shot, --limit 2000). Model loading = lm_eval17.build_direct (bf16, HF port) + training tokenizer with <|eot|> as BOS.
usage: zh_eval.py CKPT CFG OUT_JSON"""
import sys, json, time, torch
ck, cfg, out = sys.argv[1:4]
torch.cuda.set_per_process_memory_fraction(0.2)
from lm_eval17 import build_direct
from transformers import PreTrainedTokenizerFast
import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
tok = PreTrainedTokenizerFast(tokenizer_file='/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
lm = HFLM(pretrained=build_direct(ck, cfg), tokenizer=tok, batch_size=32, max_length=4096, add_bos_token=True)
t0 = time.time()
res = lm_eval.simple_evaluate(model=lm, tasks=['clue'], limit=2000, batch_size=32, bootstrap_iters=0, log_samples=False,
                              task_manager=TaskManager(include_path='/opt/pretrain_next/evalsci/nlu_bench/clue_tasks'))
json.dump(dict(ckpt=ck, results=res['results'], seconds=round(time.time() - t0)), open(out, 'w'), indent=1, default=str)
for t, r in res['results'].items():
    print('ZHEVAL', t, json.dumps({k: round(v * 100, 2) for k, v in r.items() if isinstance(v, float) and 'stderr' not in k}), flush=True)
print('ZHEVAL_DONE', round(time.time() - t0), 's', flush=True)
