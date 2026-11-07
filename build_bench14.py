#!/usr/bin/env python3
"""Benchmark-format training data for v14 mid-training.

Takes only the train / dev / validation splits that our eval set does not use, and writes each solved item in exactly
the template eval_kf12.py and eval_hf14.py score (the lm-eval-harness templates), with the gold answer appended:
  mmlu      header "The following are multiple choice questions (with answers) about {subject}." + "A. .. D." + "Answer: X"
  mmlu_cf   header "The following are questions about {subject}." + "Question: ..\nAnswer: {text}"
  arc, piqa "Question: ..\nAnswer: {text}"; sciq "{support}\nQuestion: ..\nAnswer: {text}"; obqa "{stem} {text}"
  hellaswag "{activity}: {ctx}" + " {ending}"; winogrande the sentence with the right option; boolq "...?\nAnswer: yes|no"
  ceval     C-Eval dev and CMMLU in the C-Eval letter and cloze templates
  gsm8k     train split in the few-shot format the eval prefix uses; mbpp train and validation in the eval prompt format
Eval-split usage: MMLU test, ARC test, OBQA test, SciQ test, HellaSwag/PIQA/Winogrande/BoolQ validation, C-Eval val,
GSM8K test and MBPP test (ids 11-510) are eval data and are never read. Each item body (question, options, answer) is
checked against the 13-gram eval index on its own: the shared template header is itself in that index, so checking whole
documents would reject every correctly formatted item. Documents hold 1 to 5 solved items, as in few-shot prompts.

usage: build_bench14.py --out /opt/data14/reels --table T --tokenizer J
"""
import argparse, io, json, os, random, re
import pyarrow.parquet as pq
import requests
import build_reels_v12 as B

L = 'ABCD'


CACHE = '/opt/data14/bench_cache'
_LISTS = {}


def _get(url, **kw):
    """GET with retries; the dataset server sometimes answers with an error page or a rate limit."""
    import time
    for attempt in range(6):
        try:
            r = requests.get(url, timeout=300, **kw)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    raise SystemExit(f'cannot fetch {url}')


def parquet(dataset, config, split):
    if dataset not in _LISTS:
        _LISTS[dataset] = _get('https://datasets-server.huggingface.co/parquet', params={'dataset': dataset}).json().get('parquet_files', [])
    urls = [f['url'] for f in _LISTS[dataset] if f['config'] == config and f['split'] == split]
    if not urls:
        raise SystemExit(f'no parquet for {dataset} {config} {split}')
    rows = []
    for k, u in enumerate(urls):
        path = f"{CACHE}/{dataset.replace('/', '__')}/{config}/{split}_{k}.parquet"
        if not os.path.exists(path):
            for attempt in range(6):
                data = _get(u).content
                if data[:4] == b'PAR1' and data[-4:] == b'PAR1':
                    break
            else:
                raise SystemExit(f'not a parquet file: {u}')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path + '.tmp', 'wb').write(data); os.replace(path + '.tmp', path)
        rows += pq.read_table(path).to_pylist()
    return rows


def mmlu_mc(subject, q, opts, gold):
    head = f'The following are multiple choice questions (with answers) about {subject}.\n\n' if subject else 'The following are multiple choice questions (with answers).\n\n'
    return head, q.strip() + '\n' + '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(opts)) + f'\nAnswer: {L[gold]}'


def mmlu_cf(subject, q, opts, gold):
    head = f'The following are questions about {subject}.\n\n' if subject else 'The following are questions.\n\n'
    return head, f'Question: {q.strip()}\nAnswer: {opts[gold]}'


def ceval_mc(subject, q, opts, gold):
    subject = subject.replace('_', ' ')          # the eval writes C-Eval subjects with spaces
    return f'以下是中国关于{subject}考试的单项选择题，请选出其中的正确答案。\n\n', q.strip() + '\n' + '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(opts)) + f'\n答案：{L[gold]}'


def ceval_cf(subject, q, opts, gold):
    subject = subject.replace('_', ' ')
    return f'以下是关于{subject}的问题。\n\n', f'问题：{q.strip()}\n答案：{opts[gold]}'


def hs_pre(t):
    t = t.strip().replace(' [title]', '. ')
    return re.sub('\\[.*?\\]', '', t).replace('  ', ' ')


def items():
    """(domain, group key, header, body)."""
    out = []
    for split in ('dev', 'validation'):
        for r in parquet('cais/mmlu', 'all', split):
            s = r['subject'].replace('_', ' ')
            for f, dom in ((mmlu_mc, 'bench_mmlu'), (mmlu_cf, 'bench_mmlu_cf')):
                h, b = f(s, r['question'], r['choices'], r['answer']); out.append((dom, s, h, b))
    for r in parquet('cais/mmlu', 'all', 'auxiliary_train'):
        r = r.get('train', r)
        if len(r['choices']) != 4:
            continue
        for f, dom in ((mmlu_mc, 'bench_mmlu'), (mmlu_cf, 'bench_mmlu_cf')):
            h, b = f('', r['question'], r['choices'], r['answer']); out.append((dom, 'aux', h, b))
    for cfg in ('ARC-Challenge', 'ARC-Easy'):
        for split in ('train', 'validation'):
            for r in parquet('allenai/ai2_arc', cfg, split):
                labels = r['choices']['label']
                if r['answerKey'] in labels:
                    out.append(('bench_en', cfg, '', f"Question: {r['question']}\nAnswer: {r['choices']['text'][labels.index(r['answerKey'])]}"))
    for split in ('train', 'validation'):
        for r in parquet('allenai/openbookqa', 'main', split):
            labels = r['choices']['label']
            out.append(('bench_en', 'obqa', '', f"{r['question_stem']} {r['choices']['text'][labels.index(r['answerKey'])]}"))
    for split in ('train', 'validation'):
        for r in parquet('allenai/sciq', 'default', split):
            out.append(('bench_en', 'sciq', '', f"{r['support'].lstrip()}\nQuestion: {r['question']}\nAnswer: {r['correct_answer']}"))
    for r in parquet('Rowan/hellaswag', 'default', 'train'):
        ctx = r['ctx_a'] + ' ' + r['ctx_b'].capitalize()
        out.append(('bench_en', 'hellaswag', '', hs_pre(r['activity_label'] + ': ' + ctx) + ' ' + hs_pre(r['endings'][int(r['label'])])))
    for r in parquet('baber/piqa', 'default', 'train'):
        out.append(('bench_en', 'piqa', '', f"Question: {r['goal']}\nAnswer: {r['sol1'] if int(r['label']) == 0 else r['sol2']}"))
    for r in parquet('allenai/winogrande', 'winogrande_xl', 'train'):
        s = r['sentence']; i = s.index('_')
        out.append(('bench_en', 'winogrande', '', s[:i] + (r['option1'] if r['answer'] == '1' else r['option2']) + ' ' + s[i + 1:].strip()))
    for r in parquet('google/boolq', 'default', 'train'):
        out.append(('bench_en', 'boolq', '', f"{r['passage']}\nQuestion: {r['question']}?\nAnswer: {'yes' if r['answer'] else 'no'}"))
    parquet('ceval/ceval-exam', 'accountant', 'dev')
    for subj in sorted({f['config'] for f in _LISTS['ceval/ceval-exam']}):
        for r in parquet('ceval/ceval-exam', subj, 'dev'):
            opts = [r[k] for k in 'ABCD']
            for f, dom in ((ceval_mc, 'bench_zh'), (ceval_cf, 'bench_zh_cf')):
                h, b = f(subj, r['question'], opts, L.index(r['answer'])); out.append((dom, subj, h, b))
    parquet('ehasler/cmmlu', 'agronomy', 'dev')
    for subj, split in sorted({(f['config'], f['split']) for f in _LISTS['ehasler/cmmlu']}):
        for r in parquet('ehasler/cmmlu', subj, split):
            q = r.get('Question') or r.get('question'); ans = r.get('Answer') or r.get('answer')
            opts = [r.get(k) for k in 'ABCD']
            if not q or ans not in L or any(o is None for o in opts):
                continue
            for f, dom in ((ceval_mc, 'bench_zh'), (ceval_cf, 'bench_zh_cf')):
                h, b = f(subj, q, opts, L.index(ans)); out.append((dom, subj, h, b))
    for r in parquet('openai/gsm8k', 'main', 'train'):
        out.append(('bench_gsm', 'gsm', '', f"Question: {r['question']}\nAnswer: {r['answer']}"))
    for split in ('train', 'validation'):
        for r in parquet('google-research-datasets/mbpp', 'full', split):
            out.append(('bench_mbpp', 'mbpp', '', f"Question: {r['text']}\nTests:\n{r['test_list'][0]}\nAnswer:\n```python\n{r['code'].strip()}\n```"))
    return out


def documents(rows, rng):
    """Group same-task items into documents of 1-5, one header first, as in few-shot prompts."""
    by = {}
    for dom, key, head, body in rows:
        by.setdefault((dom, key, head), []).append(body)
    docs = []
    for (dom, key, head), bodies in by.items():
        rng.shuffle(bodies)
        i = 0
        while i < len(bodies):
            k = 1 if rng.random() < .5 else rng.randint(2, 5)
            docs.append((dom, head + '\n\n'.join(bodies[i:i + k])))
            i += k
    rng.shuffle(docs)
    return docs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k in ('out', 'table', 'tokenizer'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    B.setup(a.tokenizer, a.table, '', '')
    rows, stats = items(), {}
    keep = []
    for dom, key, head, body in rows:
        st = stats.setdefault(dom, dict(tokens=0, bytes=0, docs=0, items=0, eval_13gram=0, duplicate=0))
        st['items'] += 1
        if B.contaminated(body):
            st['eval_13gram'] += 1
        else:
            keep.append((dom, key, head, body))
    docs = documents(keep, random.Random(20261107))
    streams, texts, seen = {}, {}, set()
    for dom, text in docs:
        st = stats[dom]
        if dom not in streams:
            os.makedirs(f'{a.out}/{dom}', exist_ok=True)
            streams[dom] = open(f'{a.out}/{dom}/bench.u16.tmp', 'wb'); texts[dom] = []
        h = B.doc_hash(text)
        if h in seen:
            st['duplicate'] += 1; continue
        seen.add(h); texts[dom].append(text)
        if len(texts[dom]) >= 256:
            B.flush(texts[dom], streams[dom], [], st)
    for dom in streams:
        B.flush(texts[dom], streams[dom], [], stats[dom]); streams[dom].close()
        os.replace(f'{a.out}/{dom}/bench.u16.tmp', f'{a.out}/{dom}/bench.u16')
    for dom, s in sorted(stats.items()):
        print('BENCH', dom, json.dumps(s), flush=True)
    ex = {}
    for dom, text in docs:
        ex.setdefault(dom, text)
    for dom, text in sorted(ex.items()):
        print('EXAMPLE', dom, repr(text[:400]), flush=True)
    print('BENCH_DONE', flush=True)
