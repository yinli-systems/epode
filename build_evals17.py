#!/usr/bin/env python3
"""Build the v17 benchmark files for base-model evaluation (MMLU-Pro, GPQA Diamond, BBH 3-shot CoT) in the formats
eval_kf12.py / eval17.py already score, plus a plain-text dump of every new eval item for the decontamination index.

  /opt/evals17/evalset17.json   multiple-choice items {task, choices: [(ctx, cont)], gold, norm}
      mmlu_pro      letter format: question + options A-J, continuation " X"           (acc)
      mmlu_pro_cf   cloze: "Question: ...\nAnswer:" + " <option text>"                 (acc_norm)
      gpqa          letter format, options shuffled with a fixed seed per question     (acc)
      gpqa_cf       cloze                                                              (acc_norm)
  /opt/evals17/bbh17.json       per task: 3-shot chain-of-thought prefix (official BBH prompts), items {q, gold}
  /opt/evals17/decontam17.txt   one line per eval text (questions, options, answers, IFEval prompts, MATH-500)
GPQA stays on the pod: its terms ask that examples are not published.
usage: build_evals17.py
"""
import glob, json, os, random, re, urllib.request
import pandas as pd

E = '/opt/evals17'
L = 'ABCDEFGHIJ'
out, dec = [], []

# ---- MMLU-Pro (test 12k, 10 options)
mp = pd.read_parquet(f'{E}/MMLU-Pro/data/test-00000-of-00001.parquet')
for _, r in mp.iterrows():
    opts = [o for o in r['options']]
    q = r['question'].strip(); gold = int(r['answer_index'])
    letter = q + '\n' + '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(opts)) + '\nAnswer:'
    out.append(dict(task='mmlu_pro', cat=r['category'], choices=[(letter, f' {L[i]}') for i in range(len(opts))], gold=gold, norm=False))
    out.append(dict(task='mmlu_pro_cf', cat=r['category'], choices=[(f'Question: {q}\nAnswer:', f' {o}') for o in opts], gold=gold, norm=True))
    dec += [q] + opts

# ---- GPQA Diamond (198 questions, 4 options); options shuffled deterministically
g = pd.read_csv(f'{E}/gpqa/gpqa_diamond.csv')
for i, r in g.iterrows():
    q = str(r['Question']).strip()
    opts = [str(r['Correct Answer']).strip(), str(r['Incorrect Answer 1']).strip(), str(r['Incorrect Answer 2']).strip(), str(r['Incorrect Answer 3']).strip()]
    perm = list(range(4)); random.Random(1000 + i).shuffle(perm)
    sh = [opts[p] for p in perm]; gold = perm.index(0)
    letter = q + '\n' + '\n'.join(f'{L[j]}. {o}' for j, o in enumerate(sh)) + '\nAnswer:'
    out.append(dict(task='gpqa', choices=[(letter, f' {L[j]}') for j in range(4)], gold=gold, norm=False))
    out.append(dict(task='gpqa_cf', choices=[(f'Question: {q}\nAnswer:', f' {o}') for o in sh], gold=gold, norm=True))
for f in glob.glob(f'{E}/gpqa/gpqa_*.csv'):                  # every GPQA split goes into the decontamination text
    for _, r in pd.read_csv(f).iterrows():
        dec += [str(r.get(k, '')) for k in ('Question', 'Correct Answer', 'Incorrect Answer 1', 'Incorrect Answer 2', 'Incorrect Answer 3')]

json.dump(out, open(f'{E}/evalset17.json', 'w'))
print('MC items', {t: sum(1 for x in out if x['task'] == t) for t in ('mmlu_pro', 'mmlu_pro_cf', 'gpqa', 'gpqa_cf')})

# ---- BBH: official 3-shot chain-of-thought prompts (suzgunmirac/BIG-Bench-Hard, MIT)
bbh = {}
for d in sorted(glob.glob(f'{E}/bbh/*/')):
    task = os.path.basename(d.rstrip('/'))
    url = f'https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/cot-prompts/{task}.txt'
    txt = urllib.request.urlopen(url, timeout=30).read().decode()
    prefix = txt.split('-----', 1)[-1].strip() + '\n\n'           # drop the header line before the dashes
    df = pd.read_parquet(glob.glob(f'{d}/*.parquet')[0])
    bbh[task] = dict(prefix=prefix, items=[dict(q=f"Q: {r['input']}\nA: Let's think step by step.", gold=str(r['target']).strip()) for _, r in df.iterrows()])
    dec += [r['input'] for _, r in df.iterrows()]
json.dump(bbh, open(f'{E}/bbh17.json', 'w'))
print('BBH tasks', len(bbh), 'items', sum(len(v['items']) for v in bbh.values()))

# ---- decontamination text: also MATH-500 problems/solutions and IFEval prompts
for l in open(f'{E}/MATH-500/test.jsonl'):
    r = json.loads(l); dec += [r['problem'], r.get('solution', '')]
for f in glob.glob(f'{E}/IFEval/**/*.jsonl', recursive=True) + glob.glob(f'{E}/IFEval/*.jsonl'):
    for l in open(f):
        dec.append(json.loads(l).get('prompt', ''))
dec = [re.sub(r'\s+', ' ', x).strip() for x in dec if isinstance(x, str) and len(x.strip()) >= 20]
open(f'{E}/decontam17.txt', 'w').write('\n'.join(dict.fromkeys(dec)))
print('decontam texts', len(set(dec)))
