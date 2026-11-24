"""On-policy rejection-sampling math data: the current best model solves held-out NuminaMath/GSM8K-train problems (not in
math_sft) 4x at T=0.8; keep up to 2 distinct correct solutions per problem (boxed / 'The answer is' match, normalized).
usage: r5_rft.py sample HFX WORKDIR N | filter WORKDIR"""
import json, os, re, sys, random
st = sys.argv[1]
def norm(a):
    a = a.strip().strip('$. ').replace(' ', '').replace('\\!', '').replace('dfrac', 'frac').replace('tfrac', 'frac').replace('\\left', '').replace('\\right', '').replace(',', '')
    a = re.sub(r'\\text\{([^}]*)\}', r'\1', a); return a.rstrip('.')
def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0:
        m = re.findall(r'The answer is\s*([^\n]+?)\.?\s*$', s.strip()); return m[-1] if m else None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1]
if st == 'sample':
    H, W, N = sys.argv[2], sys.argv[3], int(sys.argv[4]); os.makedirs(W, exist_ok=True)
    import glob, pandas as pd
    from vllm import LLM, SamplingParams
    import chat_format as CF
    used = {json.loads(l)['messages'][0]['content'].strip() for l in open('/opt/saga_loop/data/r3/math_sft.jsonl')}
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('/opt/hf17/hub/datasets--AI-MO--NuminaMath-CoT/snapshots/*/data/train-*.parquet'))])
    df = df[df.source.isin(['math', 'synthetic_math', 'gsm8k', 'orca_math', 'cn_k12', 'amc_aime'])]
    df = df[~df.problem.str.strip().isin(used)].sample(frac=1, random_state=9)
    rows = []
    for p, s in zip(df.problem, df.solution):
        g = boxed(s)
        if g and len(g) < 40: rows.append(dict(problem=p.strip(), gold=g))
        if len(rows) >= N: break
    enc = CF.encoder('saga7b'); stop = [CF.END_ID['saga7b'], CF.EOT_ID['saga7b']]
    llm = LLM(H, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=float(os.environ.get('UTIL', '0.2')), attention_backend='TRITON_ATTN', seed=11)
    tok = llm.get_tokenizer()
    outs = llm.generate([{'prompt_token_ids': CF.prompt_ids('saga7b', [{'role': 'user', 'content': r['problem']}], enc)} for r in rows],
                        SamplingParams(n=4, temperature=0.8, top_p=0.95, max_tokens=1500, seed=11, stop_token_ids=stop))
    with open(f'{W}/rft_samples.jsonl', 'w') as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps(dict(r, cands=[dict(text=tok.decode(list(x.token_ids), skip_special_tokens=True).strip(), finish=x.finish_reason) for x in o.outputs]), ensure_ascii=False) + '\n')
    print('RFT_SAMPLED', len(rows))
else:
    W = sys.argv[2]; out, st_ = [], dict(problems=0, solved=0, kept=0, pass_at_any=0)
    for l in open(f'{W}/rft_samples.jsonl'):
        r = json.loads(l); st_['problems'] += 1; seen = set(); ok = []
        for c in r['cands']:
            b = boxed(c['text'])
            if c['finish'] == 'stop' and b is not None and norm(b) == norm(r['gold']) and c['text'][:80] not in seen:
                seen.add(c['text'][:80]); ok.append(c['text'])
        if ok: st_['pass_at_any'] += 1
        if 0 < len(ok) < 4:   # skip problems the model always solves (little signal)
            for t in ok[:2]: out.append(dict(id=f'rft-{st_["kept"]}', src='rft_math', messages=[{'role': 'user', 'content': r['problem']}, {'role': 'assistant', 'content': t}])); st_['kept'] += 1
    with open(f'{W}/rft_sft.jsonl', 'w') as f:
        for x in out: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    print('RFT_FILTER', json.dumps(st_))
