#!/usr/bin/env python3
"""Diagnostic only (not a benchmark score): why OpenBookQA stays low for mean3_21500_22000_22500.
For every test question and option: log p(option | question) as lm-eval scores it, log p(option | "Answer:") (the
option's own prior), and log p(option | open-book fact + question) when the fact is available (openbookqa 'additional').
Accuracies: raw, length-normalised, PMI (conditional minus prior; Holtzman et al. 2021), and the same with the fact.
Writes /workspace/kf_diag/obqa_pmi_result.json. Read-only for everything else."""
import os, sys, json, glob, time, datetime
from pathlib import Path
os.environ['EPODE_PREALLOC_KV'] = '1'; os.environ['EPODE_DENSE_MOE_MAX'] = '1024'; os.environ['TOKENIZERS_PARALLELISM'] = 'false'
OLD = Path('/workspace/epode_eval_soup_20261113/evalstack'); sys.path.insert(0, str(OLD / 'hf17'))
import torch
from transformers import PreTrainedTokenizerFast
from modeling_epode import EpodeConfig, EpodeForCausalLM
torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(.40); torch.backends.cuda.enable_cudnn_sdp(False)
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
src = Path('/root/epode_new22500/runtime/runner_parallel.py').read_text()
loader = src[src.index('    def load_saga('):src.index('    def flatten(')]
exec('\n'.join(line[4:] if line.startswith('    ') else line for line in loader.splitlines()))
net = load_saga('/root/epode_new22500/mean3_21500_22000_22500.f16.pt')
tok = PreTrainedTokenizerFast(tokenizer_file=str(OLD / 'tok17/bpe65536_r1.json'), bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
R = '/workspace/epode_bench_20261113/results/saga_mean3_21500_22000_22500/avg8/openbookqa'
recs = [json.loads(l)['record'] for f in sorted(glob.glob(R + '/*.jsonl')) for l in open(f)]
facts = {}
try:
    from datasets import load_dataset
    for split in ('test',):
        for x in load_dataset('allenai/openbookqa', 'additional', split=split): facts[x['id']] = x['fact1']
except Exception as e:
    print('NO_FACTS', type(e).__name__, str(e)[:200], flush=True)
BOS = tok.bos_token_id
def ll(ctx, cont):
    c = [BOS] + tok.encode(ctx, add_special_tokens=False); w = tok.encode(cont, add_special_tokens=False)
    ids = torch.tensor([c + w], device='cuda')
    with torch.inference_mode():
        lg = net(input_ids=ids).logits[0].float()
    lp = torch.log_softmax(lg[len(c) - 1:-1], -1)
    return float(lp.gather(1, torch.tensor(w, device='cuda')[:, None]).sum())
t0 = time.time(); rows = []
for i, r in enumerate(recs):
    d = r['doc']; q = d['question_stem']; ch = d['choices']['text']; g = r['target']
    row = dict(id=d['id'], q=q, choices=ch, gold=g,
               cond=[ll(q, ' ' + c) for c in ch], prior=[ll('Answer:', ' ' + c) for c in ch])
    if d['id'] in facts:
        f = facts[d['id']].strip(); f = f[0].upper() + f[1:] + ('' if f.endswith('.') else '.')
        row['fact'] = f; row['with_fact'] = [ll(f + '\n' + q, ' ' + c) for c in ch]
    rows.append(row)
    if i % 100 == 0: print('PROGRESS', i, round(time.time() - t0), 's', flush=True)
def acc(key, fn):
    ok = [max(range(len(x['choices'])), key=lambda j: fn(x, j)) == x['gold'] for x in rows if key in x]
    return round(100 * sum(ok) / max(len(ok), 1), 1), len(ok)
L = lambda x, j: len(' ' + x['choices'][j])
res = dict(
    raw=acc('cond', lambda x, j: x['cond'][j]),
    norm=acc('cond', lambda x, j: x['cond'][j] / L(x, j)),
    pmi=acc('cond', lambda x, j: x['cond'][j] - x['prior'][j]),
    prior_only=acc('prior', lambda x, j: x['prior'][j]),
    fact_raw=acc('with_fact', lambda x, j: x['with_fact'][j]),
    fact_norm=acc('with_fact', lambda x, j: x['with_fact'][j] / L(x, j)),
    fact_pmi=acc('with_fact', lambda x, j: x['with_fact'][j] - x['prior'][j]),
    seconds=round(time.time() - t0), checkpoint='mean3_21500_22000_22500', n=len(rows), facts=len(facts))
os.makedirs('/workspace/kf_diag', exist_ok=True)
json.dump(dict(summary=res, rows=rows), open('/workspace/kf_diag/obqa_pmi_result.json', 'w'))
print('OBQA_PMI_DONE', json.dumps(res), flush=True)
