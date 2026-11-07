#!/usr/bin/env python3
"""Teacher-model review of sampled training documents (local vLLM, OpenAI-compatible API).

text mode (QA, reasoning, FLAN, Chinese): counts factual errors and gives a 0-5 educational score, FineWeb-Edu rubric.
math mode (rewritten math): the teacher re-solves the problems with reasoning on and says whether the text is right.
usage: judge14.py --dir SAMPLES --out OUT.json text:dom[,dom] math:dom[,dom] [--n 300]
"""
import argparse, concurrent.futures as cf, json, re
import numpy as np
import requests

URL = 'http://127.0.0.1:8000/v1/chat/completions'
TEXT = ('Review this training document for a language model.\n'
        '1. Count clear factual errors (wrong facts, wrong reasoning, wrong answers). Do not count style or opinions.\n'
        '2. Rate educational value 0-5: 0 no value or spam; 1 some useful information; 2 basic but disorganised; '
        '3 appropriate for teaching, coherent; 4 highly educational, clear; 5 outstanding, textbook quality.\n'
        'Reply with JSON only: {"errors": <int>, "error_examples": [<short strings>], "edu": <0-5>}\n\nDOCUMENT:\n')
MATH = ('Check the mathematics in this document. Re-solve every problem it poses yourself and compare with its answers '
        'and steps. Reply with JSON only: {"problems": <int>, "wrong": <int>, "error_examples": [<short strings>]}\n\nDOCUMENT:\n')


def ask(doc, mode):
    body = dict(model='judge', messages=[{'role': 'user', 'content': (TEXT if mode == 'text' else MATH) + doc[:5000]}],
                temperature=0, max_tokens=300 if mode == 'text' else 3000,
                chat_template_kwargs={'enable_thinking': mode == 'math'})
    for _ in range(3):
        try:
            c = requests.post(URL, json=body, timeout=600).json()['choices'][0]['message']['content'] or ''
            c = c.split('</think>')[-1]
            m = re.search(r'\{.*\}', c, re.S)
            return json.loads(m.group(0)) if m else None
        except Exception:
            pass
    return None


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=300)
    ap.add_argument('jobs', nargs='+')
    a = ap.parse_args()
    report = {}
    for job in a.jobs:
        mode, doms = job.split(':')
        for dom in doms.split(','):
            docs = [json.loads(l)['text'] for l in open(f'{a.dir}/{dom}.jsonl')][:a.n]
            with cf.ThreadPoolExecutor(96) as pool:
                rs = list(pool.map(lambda d: ask(d, mode), docs))
            ok = [r for r in rs if isinstance(r, dict)]
            if mode == 'text':
                err = [int(r.get('errors', 0) or 0) for r in ok]; edu = [float(r.get('edu', 0) or 0) for r in ok]
                row = dict(n=len(docs), parsed=len(ok), with_errors=round(100 * np.mean([e > 0 for e in err]), 1),
                           edu_mean=round(float(np.mean(edu)), 2), edu_below_2=round(100 * np.mean([e < 2 for e in edu]), 1),
                           edu_at_least_3=round(100 * np.mean([e >= 3 for e in edu]), 1))
            else:
                probs = [int(r.get('problems', 0) or 0) for r in ok]; wrong = [int(r.get('wrong', 0) or 0) for r in ok]
                withp = [(p, w) for p, w in zip(probs, wrong) if p > 0]
                row = dict(n=len(docs), parsed=len(ok), docs_with_problems=len(withp),
                           docs_with_wrong=round(100 * np.mean([w > 0 for _, w in withp]), 1) if withp else None,
                           problem_error_rate=round(100 * sum(w for _, w in withp) / max(1, sum(p for p, _ in withp)), 1))
            row['examples'] = [e for r in ok for e in (r.get('error_examples') or [])][:8]
            report[dom] = row
            print('JUDGE', dom, json.dumps({k: v for k, v in row.items() if k != 'examples'}), flush=True)
            json.dump(report, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('JUDGE_DONE', flush=True)
