#!/usr/bin/env python3
"""Teacher audit of the v19 domains (same judge and rubrics as judge16.py, plus one for question-answer data).

Input: DIR/<domain>.jsonl with {"text": ...} (the Writer samples of build19.py, 120 documents per domain are judged,
each cut to 6,000 characters). The API key is read by judge16 from DEEPSEEK_KEY_FILE and never printed.
usage: judge19.py --dir D --out OUT.json [--n 120] [--workers 24]
"""
import argparse, json, glob, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge16 as J

KIND = dict(wikilead19='text', wikisimple19='text', zhwiki19='text', textbook19='text', medtext19='text',
            paq19='qa', tbr19='qa', mcq10_19='qa', mcq10cot_19='qa',
            gsmx19_native='math', gsmx19_cot='math', gsmmeta19='math', mathshort19_minerva='math', mathshort19_plain='math')
J.P['qa'] = ('You audit question-answer pretraining data. The document holds one or more questions, each with the answer it teaches (for multiple choice: '
             'the keyed letter). Check every answer. Reply with JSON only:\n'
             '{"problems": <number of question-answer items>, "wrong": <how many teach a factually wrong answer, or ask a question so ambiguous or '
             'context-dependent that the given answer is not the one correct answer>, '
             '"edu": <0-5 educational value>, "junk": <true if broken, garbled or mostly boilerplate>, "note": "<one short reason>"}\n\nDOCUMENT:\n')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=120); ap.add_argument('--workers', type=int, default=24); ap.add_argument('--model', default='deepseek-chat')
    a = ap.parse_args(); tmp = a.dir.rstrip('/') + '_judge'; os.makedirs(tmp, exist_ok=True); rng = random.Random(19)
    for f in sorted(glob.glob(f'{a.dir}/*.jsonl')):
        d = os.path.basename(f)[:-6]
        if d not in KIND: continue
        rows = [json.loads(l) for l in open(f)]; rng.shuffle(rows)
        with open(f'{tmp}/{d}.jsonl', 'w') as h:
            for r in rows[:a.n]: h.write(json.dumps(dict(dom=d, text=r['text'][:6000]), ensure_ascii=False) + '\n')
    a.dir = tmp; J.REF, J.EXTRA = {}, {}
    qa = sorted(d for d, k in KIND.items() if k == 'qa'); P_math = J.P['math']
    # judge16.judge reports "problems / wrong" for its math rubric; question-answer domains reuse those columns with the qa prompt
    for group, rubric in ((sorted(set(KIND) - set(qa)), P_math), (qa, J.P['qa'])):
        J.P['math'] = rubric; J.NEW = {d: ('math' if KIND[d] == 'qa' else KIND[d]) for d in group}
        J.judge(a)
    J.P['math'] = P_math
    print('JUDGE19_DONE', flush=True)
