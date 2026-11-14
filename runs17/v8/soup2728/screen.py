# Screens one model on held-out signals only, never on a reported test split:
#   clean BPB  eval18.clean_bpb on val_clean18 and val_clean18b (documents verified absent from the training reels)
#   dev MC     mkdev.py tasks: ARC-C / ARC-E / OBQA / SciQ validation 0-shot (acc_norm), MMLU validation 5-shot (acc,
#              weighted by questions over the 57 subjects); dev4 = mean of the four 0-shot tasks
# One JSON line per model appended to --out. Same model loader, tokenizer, BOS and lm-eval settings as fulleval7b.py.
# usage: screen.py --ckpt X.f16.pt --name NAME --out screen.jsonl --dev TASKS_DIR --vc VALCLEAN_DIR [--mem-frac F]
import argparse, json, os, sys, time
R = '/opt/keyframe-v12-20261106'
sys.path.insert(0, R + '/hf17'); sys.path.insert(0, R)
ap = argparse.ArgumentParser()
for k in ('--ckpt', '--name', '--out', '--dev', '--vc'): ap.add_argument(k, required=True)
ap.add_argument('--mem-frac', type=float, default=0.0); ap.add_argument('--bpb-docs', type=int, default=150)
a = ap.parse_args()
import torch
if a.mem_frac: torch.cuda.set_per_process_memory_fraction(a.mem_frac)
torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import PreTrainedTokenizerFast
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from lm_eval17 import build_direct
from eval18 import clean_bpb
t0 = time.time()
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
model = build_direct(a.ckpt, R + '/kf7b65_cfg.json').eval()
row = dict(name=a.name, ckpt=a.ckpt)
b1 = clean_bpb(model, tok, a.vc + '/val_clean18', a.bpb_docs); b2 = clean_bpb(model, tok, a.vc + '/val_clean18b', a.bpb_docs)
row.update(bpb_clean=b1.get('mean'), bpb_clean2=b2.get('mean'), bpb_by_domain=b1)
print('SCREEN_BPB', a.name, row['bpb_clean'], row['bpb_clean2'], flush=True)
tm = TaskManager(include_path=a.dev)
kw = dict(task_manager=tm, random_seed=1234, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234)
lm = HFLM(pretrained=model, tokenizer=tok, batch_size=16, max_length=4096, add_bos_token=True)
four = ['arc_challenge_dev', 'arc_easy_dev', 'openbookqa_dev', 'sciq_dev']
r0 = simple_evaluate(model=lm, tasks=four, num_fewshot=0, **kw)['results']
for t in four: row[t] = round(100 * r0[t]['acc_norm,none'], 2)
row['dev4'] = round(sum(row[t] for t in four) / 4, 2)
print('SCREEN_DEV4', a.name, row['dev4'], flush=True)
subj = sorted(os.path.basename(p)[:-5] for p in os.listdir(a.dev) if p.startswith('mmlu_dev_'))
lm = HFLM(pretrained=model, tokenizer=tok, batch_size=8, max_length=4096, add_bos_token=True)
res = simple_evaluate(model=lm, tasks=subj, num_fewshot=5, **kw)
n = {t: res['n-samples'][t]['effective'] for t in subj}
row['mmlu_dev'] = round(100 * sum(res['results'][t]['acc,none'] * n[t] for t in subj) / sum(n.values()), 2)
row['mmlu_dev_n'] = sum(n.values()); row['seconds'] = round(time.time() - t0)
with open(a.out, 'a') as f: f.write(json.dumps(row) + '\n')
print('SCREEN_DONE', json.dumps({k: v for k, v in row.items() if k not in ('bpb_by_domain', 'ckpt')}), flush=True)
