"""Teacher quality check, FP8 vs NVFP4 (2026-11-26. usage: q38_quality.py MODEL_DIR TAG
Greedy decoding, non-thinking mode, the fixed quality_set.jsonl: MMLU-Pro accuracy (600), math accuracy vs gold (500), and for 300
Wikipedia rewrites the share of the source's numbers and capitalised names that survive (fact retention) plus the share finished.
Writes quality_<TAG>.jsonl (outputs) and prints one QUALITY line."""
import json, re, sys, time
from vllm import LLM, SamplingParams
M, TAG = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open('/opt/saga_loop/distill/quality_set.jsonl')]
llm = LLM(model=M, max_model_len=8192, gpu_memory_utilization=0.92, max_num_seqs=512, enable_prefix_caching=True,
          limit_mm_per_prompt={'image': 0, 'video': 0}, seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=2048)
t0 = time.time()
outs = llm.chat([[{'role': 'user', 'content': r['q']}] for r in rows], sp, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)
dt = time.time() - t0


def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d: d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1]


norm = lambda s: re.sub(r'[\s\$\\{}()\.,]|\\text|dfrac|frac', '', str(s)).lower()
acc = {'mmlu_pro': [], 'math': []}; num_rec, ent_rec, fin = [], [], []
with open(f'/opt/saga_loop/distill/quality_{TAG}.jsonl', 'w') as f:
    for r, o in zip(rows, outs):
        t = o.outputs[0].text; f.write(json.dumps(dict(kind=r['kind'], out=t), ensure_ascii=False) + '\n')
        if r['kind'] == 'mmlu_pro':
            m = re.search(r'Answer:\s*\**\(?([A-J])\b', t); acc['mmlu_pro'].append(bool(m and m.group(1) == r['gold']))
        elif r['kind'] == 'math':
            g = boxed(t); acc['math'].append(g is not None and norm(g) == norm(r['gold']))
        else:
            src = r['gold']; fin.append(o.outputs[0].finish_reason == 'stop')
            nums = set(re.findall(r'\b\d[\d,.]*\d\b|\b\d{2,}\b', src)); ents = set(re.findall(r'\b[A-Z][a-z]{3,}\b', src))
            if nums: num_rec.append(sum(n in t for n in nums) / len(nums))
            if ents: ent_rec.append(sum(e in t for e in ents) / len(ents))
res = dict(tag=TAG, seconds=round(dt), mmlu_pro=round(100 * sum(acc['mmlu_pro']) / len(acc['mmlu_pro']), 2),
           math=round(100 * sum(acc['math']) / len(acc['math']), 2), rewrite_number_recall=round(100 * sum(num_rec) / len(num_rec), 2),
           rewrite_name_recall=round(100 * sum(ent_rec) / len(ent_rec), 2), rewrite_finished=round(100 * sum(fin) / len(fin), 2))
print('QUALITY', json.dumps(res), flush=True)
