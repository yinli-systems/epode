"""Full MMLU-Pro (12,032 test questions) for the teacher, FP8 vs NVFP4 (2026-11-26.
usage: q38_mmlupro_full.py MODEL_DIR TAG [--extract]
--extract (CPU, train venv): writes /opt/saga_loop/distill/mmlupro_full.jsonl from the cached TIGER-Lab/MMLU-Pro test split.
Otherwise: greedy, non-thinking, same prompt as the 600-question check; prints MMLUPRO_FULL with overall and per-category accuracy.
Evaluation only: these questions and outputs never go into training data."""
import json, re, sys, time
F = '/opt/saga_loop/distill/mmlupro_full.jsonl'
if '--extract' in sys.argv:
    from datasets import load_dataset
    ds = load_dataset('TIGER-Lab/MMLU-Pro', split='test', cache_dir='/opt/hf17/datasets'); L = 'ABCDEFGHIJ'
    with open(F, 'w') as f:
        for r in ds:
            opts = '\n'.join(f'{L[j]}. {o}' for j, o in enumerate(r['options']))
            q = f"{r['question']}\n\n{opts}\n\nStart your reply with \"Answer: X\" (the letter of the correct option), then give a one-sentence reason."
            f.write(json.dumps(dict(q=q, gold=r['answer'], cat=r['category']), ensure_ascii=False) + '\n')
    print('EXTRACTED', len(ds)); sys.exit()
from vllm import LLM, SamplingParams
M, TAG = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(F)]
llm = LLM(model=M, max_model_len=8192, gpu_memory_utilization=0.92, max_num_seqs=1024, max_num_batched_tokens=32768,
          enable_prefix_caching=True, limit_mm_per_prompt={'image': 0, 'video': 0}, seed=0)
t0 = time.time()
outs = llm.chat([[{'role': 'user', 'content': r['q']}] for r in rows], SamplingParams(temperature=0.0, max_tokens=64),
                chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)
ok, cat = [], {}
for r, o in zip(rows, outs):
    m = re.search(r'Answer:\s*\**\(?([A-J])\b', o.outputs[0].text); c = bool(m and m.group(1) == r['gold']); ok.append(c)
    cat.setdefault(r['cat'], []).append(c)
res = dict(tag=TAG, n=len(ok), acc=round(100 * sum(ok) / len(ok), 2), seconds=round(time.time() - t0),
           per_category={k: round(100 * sum(v) / len(v), 1) for k, v in sorted(cat.items())})
print('MMLUPRO_FULL', json.dumps(res), flush=True)
