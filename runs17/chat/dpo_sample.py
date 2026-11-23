#!/usr/bin/env python3
"""On-policy samples for Saga DPO (vLLM venv, 2026-11-22). Per prompt: 1 greedy reply (IFEval decodes greedily, so greedy
failures / loops are the behaviour to push down) + N sampled replies (T 0.9, top-p 0.95), up to 1,536 tokens; a reply that hits
the cap is 'truncated'. Shards: --shard i/k processes every k-th prompt (resumable: an existing complete shard is skipped).
usage: dpo_sample.py EXPORT_DIR POOL.jsonl OUT_PREFIX [--n 6] [--util 0.40] [--shard 0/1]"""
import argparse, json, os
from vllm import LLM, SamplingParams
ap = argparse.ArgumentParser(); ap.add_argument('export'); ap.add_argument('pool'); ap.add_argument('out')
ap.add_argument('--n', type=int, default=6); ap.add_argument('--util', type=float, default=0.40); ap.add_argument('--shard', default='0/1')
ap.add_argument('--chunk', type=int, default=4000); ap.add_argument('--eager', action='store_true')
ap.add_argument('--reverse', action='store_true')  # take chunks from the end (a second machine helping with the same shard)
ap.add_argument('--done-dir', default='')  # also skip chunks marked done here (the other machine's copies, via /workspace)
a = ap.parse_args(); si, sk = map(int, a.shard.split('/'))
rows = [json.loads(l) for i, l in enumerate(open(a.pool)) if i % sk == si]
llm = LLM(model=a.export, dtype='bfloat16', gpu_memory_utilization=a.util, max_model_len=4096, seed=1234,
          attention_backend='TRITON_ATTN', enforce_eager=a.eager, max_num_seqs=512)
tok = llm.get_tokenizer()
g = SamplingParams(n=1, temperature=0.0, max_tokens=1536)
s = SamplingParams(n=a.n, temperature=0.9, top_p=0.95, max_tokens=1536, seed=1234)
starts = list(range(0, len(rows), a.chunk))
for c0 in (starts[::-1] if a.reverse else starts):
    out = f'{a.out}.s{si}of{sk}.c{c0 // a.chunk:03d}.jsonl'
    if os.path.exists(out + '.done'): continue
    if a.done_dir and os.path.exists(os.path.join(a.done_dir, os.path.basename(out) + '.done')): continue
    part = rows[c0:c0 + a.chunk]
    prompts = [tok.apply_chat_template([{'role': 'user', 'content': r['user']}], tokenize=False, add_generation_prompt=True) for r in part]
    keep = [i for i, p in enumerate(prompts) if len(tok.encode(p, add_special_tokens=False)) < 2400]
    part = [part[i] for i in keep]; prompts = [prompts[i] for i in keep]
    og = llm.generate(prompts, g); os_ = llm.generate(prompts, s)
    with open(out, 'w') as f:
        for r, x, y in zip(part, og, os_):
            r['greedy'] = {'text': x.outputs[0].text, 'truncated': x.outputs[0].finish_reason == 'length'}
            r['samples'] = [{'text': c.text, 'truncated': c.finish_reason == 'length'} for c in y.outputs]
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    open(out + '.done', 'w').write(str(len(part)))
    print('DPO_SAMPLE chunk', c0 // a.chunk, len(part), flush=True)
print('DPO_SAMPLE_DONE', flush=True)
