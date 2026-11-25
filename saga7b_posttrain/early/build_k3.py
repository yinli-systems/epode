"""Build the knowledge ANNEAL mix (~0.9B tok) as lm text + src_k3.json. Char budgets per source (en ~4.4 chars/tok, zh ~1.1)."""
import json, glob, os, random, re, collections
import pandas as pd, pyarrow.parquet as pq
R = random.Random(7); D = '/opt/saga_loop/dl/k3'; O = '/opt/saga_loop/data/k3'; os.makedirs(O, exist_ok=True)
def rows(pat):
    for f in sorted(glob.glob(pat, recursive=True)):
        try:
            if f.endswith('.parquet'):
                for b in pq.ParquetFile(f).iter_batches(batch_size=2000): yield from b.to_pylist()
            elif f.endswith(('.jsonl', '.json.gz', '.jsonl.gz', '.json.zst', '.jsonl.zst')):
                if f.endswith('.zst'):
                    import zstandard, io
                    with open(f, 'rb') as fh:
                        for l in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding='utf-8'): yield json.loads(l)
                else:
                    import gzip
                    op = gzip.open if f.endswith('.gz') else open
                    with op(f, 'rt') as fh:
                        for l in fh: yield json.loads(l)
        except Exception as e: print('ERRFILE', f, str(e)[:80], flush=True)
st = {}
def write(name, it, budget_chars):
    n = c = 0
    with open(f'{O}/{name}.jsonl', 'w') as g:
        for t in it:
            if not t or len(t) < 200: continue
            g.write(json.dumps(dict(text=t), ensure_ascii=False) + '\n'); n += 1; c += len(t)
            if c >= budget_chars: break
    st[name] = (n, round(c / 1e6)); print('BUILT', name, n, round(c / 1e6), 'Mchars', flush=True)
txt = lambda pat, key='text': (r.get(key) for r in rows(pat))
M = 1_000_000
write('flan', txt(f'{D}/allenai__dolmino-mix-1124/data/flan/**/*'), 1100 * M)
write('stackexchange', txt(f'{D}/allenai__dolmino-mix-1124/data/stackexchange/**/*'), 650 * M)
write('dolmino_math', txt(f'{D}/allenai__dolmino-mix-1124/data/math/**/*'), 350 * M)
cos = lambda sub: ((r.get('text') or '') for r in rows(f'{D}/HuggingFaceTB__cosmopedia/data/{sub}/**/*.parquet'))
write('cos_textbooks', (t for s in ['stanford', 'openstax', 'khanacademy'] for t in cos(s)), 700 * M)
write('cos_wikihow', cos('wikihow'), 250 * M)
write('cos_stories', cos('stories'), 250 * M)
write('cos_web', cos('web_samples_v2'), 350 * M)
write('cos_math', cos('auto_math_text'), 200 * M)
def zhihu():
    for r in rows(f'{D}/wangrui6__Zhihu-KOL/**/*.parquet'):
        q, a = r.get('INSTRUCTION') or '', r.get('RESPONSE') or ''
        if len(a) > 150: yield f"问：{q}\n答：{a}"
write('zhihu', zhihu(), 160 * M)
def coig():
    for r in rows(f'{D}/m-a-p__COIG-CQIA/**/*.jsonl'):
        q = (r.get('instruction') or '') + ('\n' + r['input'] if r.get('input') else ''); a = r.get('output') or ''
        if len(a) > 50: yield f"问：{q}\n答：{a}"
write('coig', coig(), 60 * M)
L = 'ABCDEFGH'
def qa():
    for r in rows(f'{D}/cais__mmlu/auxiliary_train/*.parquet'):
        x = r.get('train', r)
        try: yield f"Question: {x['question']}\n" + '\n'.join(f'{L[i]}. {c}' for i, c in enumerate(x['choices'])) + f"\nAnswer: {L[int(x['answer'])]}. {x['choices'][int(x['answer'])]}"
        except Exception: pass
    for f in glob.glob(f'{D}/allenai__ai2_arc/**/*train*.parquet', recursive=True):
        for r in pq.read_table(f).to_pylist():
            ch = r['choices']; lab = list(ch['label']); i = lab.index(r['answerKey']) if r['answerKey'] in lab else None
            if i is not None: yield f"Question: {r['question']}\n" + '\n'.join(f'{a}. {b}' for a, b in zip(lab, ch['text'])) + f"\nAnswer: {r['answerKey']}. {ch['text'][i]}"
    for f in glob.glob(f'{D}/allenai__openbookqa/main/*train*.parquet'):
        for r in pq.read_table(f).to_pylist():
            ch = r['choices']; lab = list(ch['label']); i = lab.index(r['answerKey'])
            yield f"Question: {r['question_stem']}\n" + '\n'.join(f'{a}. {b}' for a, b in zip(lab, ch['text'])) + f"\nAnswer: {r['answerKey']}. {ch['text'][i]}"
    for f in glob.glob(f'{D}/tau__commonsense_qa/data/train*.parquet'):
        for r in pq.read_table(f).to_pylist():
            ch = r['choices']; lab = list(ch['label']); i = lab.index(r['answerKey'])
            yield f"Question: {r['question']}\n" + '\n'.join(f'{a}. {b}' for a, b in zip(lab, ch['text'])) + f"\nAnswer: {r['answerKey']}. {ch['text'][i]}"
    for f in glob.glob(f'{D}/allenai__sciq/data/train*.parquet'):
        for r in pq.read_table(f).to_pylist(): yield f"{r.get('support', '')}\nQuestion: {r['question']}\nAnswer: {r['correct_answer']}"
    for f in glob.glob(f'{D}/allenai__qasc/data/train*.parquet'):
        for r in pq.read_table(f).to_pylist():
            ch = r['choices']; lab = list(ch['label'])
            if r['answerKey'] in lab: yield f"{r.get('fact1', '')} {r.get('fact2', '')}\nQuestion: {r['question']}\nAnswer: {ch['text'][lab.index(r['answerKey'])]}"
    S = '/opt/saga_loop/dl/sem'
    for r in pd.read_parquet(glob.glob(f'{S}/Rowan__hellaswag/data/train*.parquet')[0]).to_dict('records'):
        e = list(r['endings']); yield f"{r['ctx']} {e[int(r['label'])]}" if str(r['label']).isdigit() else ''
    for r in pd.read_parquet(glob.glob(f'{S}/allenai__winogrande/winogrande_xl/train*.parquet')[0]).to_dict('records'):
        yield r['sentence'].replace('_', r['option1'] if str(r['answer']) == '1' else r['option2'])
def qa_blocks():
    buf = []
    for t in qa():
        if not t: continue
        buf.append(t)
        if len(buf) == 8: yield '\n\n'.join(buf); buf = []
write('qa_train', qa_blocks(), 400 * M)
src = [[n, f'{O}/{n}.jsonl', 'lm', 99999999, 1.0, False] for n in st]
src += [['replay_wiki_zh', '/opt/saga_loop/data/kmix/wiki_zh.jsonl', 'lm', 120000, 1.0, False], ['replay_wiki_en', '/opt/saga_loop/data/kmix/wiki_en.jsonl', 'lm', 60000, 1.0, False],
        ['replay_zh_edu', '/opt/saga_loop/data/kmix/zh_edu.jsonl', 'lm', 150000, 1.0, False], ['replay_fineweb', '/opt/saga_loop/data/kmix/fineweb_edu.jsonl', 'lm', 80000, 1.0, False],
        ['numina_text', '/opt/saga_loop/data/kmix/numina_text.jsonl', 'lm', 150000, 1.0, False], ['kodcode_text', '/opt/saga_loop/data/kmix/kodcode_text.jsonl', 'lm', 60000, 1.0, False],
        ['r12_sft', '/opt/saga_loop/data/r12_sft.jsonl', 'chat', 99999, 0.5, False], ['math_sft2', '/opt/saga_loop/data/r3/math_sft2.jsonl', 'chat', 10000, 0.5, False]]
json.dump(src, open('/opt/saga_loop/code/src_k3.json', 'w'), indent=0); print('BUILDK3_DONE', json.dumps(st), flush=True)
