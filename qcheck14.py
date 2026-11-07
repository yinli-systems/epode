#!/usr/bin/env python3
"""Answer-quality check of the multiple-choice training sources, with a local teacher model as a second opinion.

Samples items from the reels (decoded from tokens), parses question, four options and the labelled letter, and asks the
teacher (served locally by vLLM, OpenAI-compatible) for its answer without showing the label. Agreement on human-written
items (MMLU dev/validation, which carry a subject header) calibrates the teacher; a source whose agreement is far below
that has wrong or ambiguous labels.
usage: qcheck14.py --reels /opt/data14/reels --out qcheck.json [--n 500] [--url http://127.0.0.1:8000/v1/chat/completions]
"""
import argparse, collections, concurrent.futures as cf, glob, json, random, re
import numpy as np
import requests
from tokenizers import Tokenizer

TOK = '/opt/keyframe-v12-20261106/tok/bpe49152.json'
ITEM = re.compile(r'(?:^|\n\n)(?:Question:\s*)?(?P<q>(?:(?!\n\n).)+?)\nA\. (?P<a>[^\n]+)\nB\. (?P<b>[^\n]+)\nC\. (?P<c>[^\n]+)\nD\. (?P<d>[^\n]+)\n(?:\n)?Answer: (?P<g>[ABCD])', re.S)
SOURCES = {'human_mmlu_dev_val': ('bench_mmlu', lambda t: ') about ' in t[:120]),
           'mmlu_aux_train': ('bench_mmlu', lambda t: ') about ' not in t[:120]),
           'reddit_flashcards': ('fc_mmlu', None), 'openscience': ('sci_mmlu', None)}


def sample_items(reels, dom, keep, n, rng, tok):
    files = sorted(glob.glob(f'{reels}/{dom}/*.u16'))
    rng.shuffle(files)
    out = []
    for f in files:
        a = np.memmap(f, dtype=np.uint16, mode='r')
        cuts = list(np.flatnonzero(a == 0)) + [len(a)]
        idx = rng.sample(range(len(cuts) - 1), min(len(cuts) - 1, 4 * n))
        texts = tok.decode_batch([a[cuts[i] + 1:cuts[i + 1]].tolist() for i in idx])
        for t in texts:
            if keep and not keep(t):
                continue
            for m in ITEM.finditer(t):
                out.append(dict(q=m['q'].strip(), opts=[m['a'], m['b'], m['c'], m['d']], gold=m['g']))
                break
            if len(out) >= n:
                return out
    return out


def ask(url, it):
    prompt = it['q'] + '\n' + '\n'.join(f'{L}. {o}' for L, o in zip('ABCD', it['opts'])) + '\n\nReply with only the letter of the correct answer.'
    body = dict(model='judge', messages=[{'role': 'user', 'content': prompt}], temperature=0, max_tokens=8,
                chat_template_kwargs={'enable_thinking': False})
    for _ in range(3):
        try:
            r = requests.post(url, json=body, timeout=120).json()
            m = re.search(r'[ABCD]', r['choices'][0]['message']['content'] or '')
            return m.group(0) if m else None
        except Exception:
            pass
    return None


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--reels', required=True); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--url', default='http://127.0.0.1:8000/v1/chat/completions')
    a = ap.parse_args()
    tok, rng, report = Tokenizer.from_file(TOK), random.Random(7), {}
    for name, (dom, keep) in SOURCES.items():
        items = sample_items(a.reels, dom, keep, a.n, rng, tok)
        with cf.ThreadPoolExecutor(64) as pool:
            answers = list(pool.map(lambda it: ask(a.url, it), items))
        ok = [x == it['gold'] for x, it in zip(answers, items) if x]
        report[name] = dict(sampled=len(items), answered=len(ok), agree=round(100 * sum(ok) / max(1, len(ok)), 1),
                            disagree_examples=[dict(q=it['q'][:240], opts=it['opts'], label=it['gold'], teacher=x)
                                               for x, it in zip(answers, items) if x and x != it['gold']][:6])
        print('QCHECK', name, json.dumps({k: v for k, v in report[name].items() if k != 'disagree_examples'}), flush=True)
    json.dump(report, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('QCHECK_DONE', flush=True)
