"""Large-scale data prep for the next phase (CPU only, streaming, memory-bounded). usage: prep_big.py STAGE OUTDIR
  math      : NuminaMath-CoT full, decontaminated (GSM8K test, MATH-500, AIME/HMMT), not already used, boxed answers + natural answer line
  puzzles   : 120k programmatic logic puzzles with deterministic step-by-step solutions (en/zh)
  ifprompts : 60k prompts = real user requests + 1-3 verifiable IFEval-style constraints (ids + kwargs kept for checking)
  knowledge : ~3B-token knowledge-dense CPT text (fineweb-edu local + Nemotron-CC-HQ medium docs), per-file streaming
  l3        : 128k-256k-token sequences (uncapped books + concatenated long web docs) for the 128k stage"""
import glob, json, os, random, re, sys
STAGE, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); R = random.Random(2026)
def grams(s, n=13):
    w = re.findall(r'\w+', s.lower()); return {' '.join(w[i:i+n]) for i in range(len(w) - n + 1)}
if STAGE == 'math':
    import pandas as pd
    from datasets import load_dataset
    bad = set()
    for t in load_dataset('openai/gsm8k', 'main', split='test')['question']: bad |= grams(t)
    for nm in ['HuggingFaceH4/MATH-500', 'MathArena/aime_2025', 'MathArena/aime_2026', 'MathArena/hmmt_feb_2025', 'MathArena/hmmt_feb_2026', 'MathArena/hmmt_nov_2025']:
        try:
            d = load_dataset(nm, split='test' if 'MATH' in nm else 'train'); [bad.update(grams(t)) for t in d['problem']]
        except Exception as e: print('decon skip', nm, e)
    used = {json.loads(l)['messages'][0]['content'].strip() for l in open('/opt/saga_loop/data/r3/math_sft.jsonl')}
    def boxed(s):
        i = s.rfind('\\boxed{')
        if i < 0: return None
        j, dd = i + 7, 1
        while j < len(s) and dd: dd += {'{': 1, '}': -1}.get(s[j], 0); j += 1
        return s[i + 7:j - 1]
    n = 0
    with open(f'{OUT}/math_big.jsonl', 'w') as f:
        for fp in sorted(glob.glob('/opt/hf17/hub/datasets--AI-MO--NuminaMath-CoT/snapshots/*/data/train-*.parquet')):
            df = pd.read_parquet(fp)
            for src, p, s in zip(df.source, df.problem, df.solution):
                p = p.strip()
                if p in used or not (100 <= len(s) <= 4000) or grams(p) & bad: continue
                b = boxed(s)
                if b is None or len(b) > 60: continue
                s = s.rstrip() + ('' if 'The answer is' in s[-200:] else f"\nThe answer is {b}.")
                f.write(json.dumps(dict(id=f'nmb-{n}', src='nm_' + src, messages=[{'role': 'user', 'content': p}, {'role': 'assistant', 'content': s}]), ensure_ascii=False) + '\n'); n += 1
            del df
    print('MATH_BIG', n)
elif STAGE == 'multistep':
    sys.path.insert(0, '/opt/saga_loop/code'); import puzzles
    P = puzzles.make_multistep(60000, seed=4242); n = 0
    with open(f'{OUT}/multistep_60k.jsonl', 'w') as f:
        for p in P:
            f.write(json.dumps(dict(id=f'ms-{n}', src='multistep', messages=[{'role': 'user', 'content': p['q']}, {'role': 'assistant', 'content': p['sol']}]), ensure_ascii=False) + '\n'); n += 1
    print('MULTISTEP', n)
elif STAGE == 'puzzles':
    sys.path.insert(0, '/opt/saga_loop/code'); import puzzles
    P = puzzles.make(120000, seed=777); n = 0
    with open(f'{OUT}/puzzles_120k.jsonl', 'w') as f:
        for p in P:
            f.write(json.dumps(dict(id=f'pz-{n}', src='puzzle_' + p['kind'], messages=[{'role': 'user', 'content': p['q']}, {'role': 'assistant', 'content': puzzles.solve(p)}]), ensure_ascii=False) + '\n'); n += 1
    print('PUZZLES', n)
elif STAGE == 'ifprompts':
    import ast
    from lm_eval.tasks.ifeval import instructions_registry as IR
    from datasets import load_dataset
    evalg = set()
    for t in load_dataset('google/IFEval', split='train')['prompt']: evalg |= grams(t, 8)
    base = []
    for l in open('/workspace/saga_deep_runs/mt_v4.clean.jsonl'):
        m = json.loads(l)['messages']; m = ast.literal_eval(m) if isinstance(m, str) else m
        if m and m[0]['role'] == 'user' and 30 < len(m[0]['content']) < 600: base.append(m[0]['content'].strip())
    for l in open('/opt/saga_loop/data/r2/prompts.jsonl'):
        r = json.loads(l)
        if r['kind'] == 'multi' and 30 < len(r['messages'][-1]['content']) < 600: base.append(r['messages'][-1]['content'].strip())
    base = [b for b in dict.fromkeys(base) if not (grams(b, 8) & evalg)]
    ids = [k for k in IR.INSTRUCTION_DICT if not k.startswith(('combination:repeat_prompt',))]
    conf = getattr(IR, 'INSTRUCTION_CONFLICTS', {})
    n = 0
    with open(f'{OUT}/if_prompts_60k.jsonl', 'w') as f:
        while n < 60000:
            b = R.choice(base); k = R.choice([1, 1, 2, 2, 3]); chosen = []
            for _ in range(20):
                c = R.choice(ids)
                if c in chosen or any(c in conf.get(x, set()) or x in conf.get(c, set()) for x in chosen): continue
                chosen.append(c)
                if len(chosen) == k: break
            descs, kws = [], []
            try:
                for c in chosen:
                    inst = IR.INSTRUCTION_DICT[c](c); d = inst.build_description()
                    descs.append(d); kws.append({kk: vv for kk, vv in (inst.get_instruction_args() or {}).items()})
            except Exception: continue
            f.write(json.dumps(dict(id=f'ifp-{n}', prompt=b + '\n\n' + ' '.join(descs), base=b, instruction_id_list=chosen, kwargs=kws), ensure_ascii=False) + '\n'); n += 1
    print('IF_PROMPTS', n, 'bases', len(base))
elif STAGE == 'knowledge':
    import pyarrow.parquet as pq
    from multiprocessing import Pool
    P = f'{OUT}/know_parts'; os.makedirs(P, exist_ok=True)
    def one(fp):
        tag = re.sub(r'\W+', '_', fp[-60:]); o = f'{P}/{tag}.jsonl'
        if os.path.exists(o + '.done'): return int(open(o + '.done').read())
        n = 0; RR = random.Random(tag)
        with open(o, 'w') as f:
            for b in pq.ParquetFile(fp).iter_batches(batch_size=20000, columns=['text']):
                for t in b.column(0).to_pylist():
                    if 'nemo_hq' in fp:
                        if not (2000 <= len(t) <= 30000) or RR.random() > 0.12: continue
                    elif len(t) < 600: continue
                    f.write(json.dumps({'text': t}, ensure_ascii=False) + '\n'); n += len(t)
        open(o + '.done', 'w').write(str(n)); return n
    files = sorted(glob.glob('/opt/data27/raw/HuggingFaceTB__smollm-corpus/**/*.parquet', recursive=True)) + sorted(glob.glob('/opt/data40/nemo_hq/raw/High-Quality/part_*.parquet'))
    with Pool(4) as pool: tot = sum(pool.imap_unordered(one, files))
    print('KNOWLEDGE_CHARS', tot, 'approx_tokens_B', round(tot / 4.2e9, 2))
elif STAGE == 'l3':
    import pyarrow.parquet as pq
    n = ns = 0
    with open(f'{OUT}/l3_long.jsonl', 'w') as f:
        for fp in sorted(glob.glob('/opt/data27/raw/deepmind__narrativeqa/data/*.parquet')):
            seen = set()
            for b in pq.ParquetFile(fp).iter_batches(batch_size=100, columns=['document']):
                for d in b.column(0).to_pylist():
                    t = d.get('text') or ''
                    if d['id'] in seen or len(t) < 400000: continue
                    seen.add(d['id']); f.write(json.dumps({'text': t[:2500000]}, ensure_ascii=False) + '\n'); n += min(len(t), 2500000); ns += 1
        for fp in sorted(glob.glob('/opt/saga_loop/data/cpt2/parts/*_long.jsonl')):
            cur, m, tgt = [], 0, R.randint(550000, 1050000)
            for l in open(fp):
                t = json.loads(l)['text']; cur.append(t); m += len(t)
                if m >= tgt: s = '\n\n'.join(cur); f.write(json.dumps({'text': s}, ensure_ascii=False) + '\n'); n += len(s); ns += 1; cur, m, tgt = [], 0, R.randint(550000, 1050000)
    print('L3_CORPUS seqs', ns, 'chars', n, 'approx_tokens_M', round(n / 4.2e6))
