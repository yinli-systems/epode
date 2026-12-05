"""Build local GPQA (Diamond 198, Main 448) and SuperGPQA (3,000 stratified) evaluation tasks for lm-eval, base-model formats.
Usage: python3 build_gpqa_tasks.py GPQA_CSV_DIR SUPERGPQA_JSONL OUT_DIR   (SUPERGPQA_JSONL may be '-' to skip)
Per benchmark three views (all loglikelihood, no generation):
  letter0  lm-eval's GPQA zero-shot layout ("What is the correct answer to this question: ...\nChoices:\n(A) ...\nAnswer:"), choices " (A)".." (D)"
  letter5  the same layout with 5 solved examples in front (Diamond: examples from Main items not in Diamond; Main: from Diamond items
           not in Main; SuperGPQA: from SuperGPQA items outside the 3,000), so a base model sees how letters are used
  cloze0   "Question: ...\nAnswer:" scored against each option TEXT (acc_norm = length-normalised), no letters
Choice order is a fixed per-question permutation (sha256 of the question), so every model sees the same order.
"""
import csv, hashlib, json, os, random, sys
gdir, sjson, out = sys.argv[1:4]
os.makedirs(f'{out}/data', exist_ok=True); os.makedirs(f'{out}/lm_tasks/gpqa_local', exist_ok=True)
L4 = 'ABCD'; L10 = 'ABCDEFGHIJ'


def perm(key, n):
    r = random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)); p = list(range(n)); r.shuffle(p); return p


def clean(s):
    return ' '.join((s or '').split()) if '\n' not in (s or '') else (s or '').strip()


def gpqa_rows(path):
    rows = []
    for r in csv.DictReader(open(path, encoding='utf-8')):
        q = r['Question'].strip(); opts = [r['Correct Answer'], r['Incorrect Answer 1'], r['Incorrect Answer 2'], r['Incorrect Answer 3']]
        opts = [o.strip() for o in opts]; p = perm(q, 4); ch = [opts[i] for i in p]
        rows.append(dict(id=hashlib.sha256(q.encode()).hexdigest()[:12], q=q, choices=ch, gold=p.index(0)))
    return rows


def letter_block(r, letters):
    return 'What is the correct answer to this question: ' + r['q'] + '\nChoices:\n' + '\n'.join(f'({letters[i]}) {c}' for i, c in enumerate(r['choices'])) + '\nAnswer:'


def write(name, rows, shots, letters):
    pre5 = ''.join(letter_block(s, letters) + f' ({letters[s["gold"]]})\n\n' for s in shots)
    with open(f'{out}/data/{name}.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(dict(id=r['id'], gold=r['gold'], letter0=letter_block(r, letters), letter5=pre5 + letter_block(r, letters),
                                    cloze0='Question: ' + r['q'] + '\nAnswer:', letters=[f' ({letters[i]})' for i in range(len(r['choices']))],
                                    texts=[' ' + c for c in r['choices']], **({'discipline': r['discipline']} if 'discipline' in r else {})), ensure_ascii=False) + '\n')
    for view, field, choice in (('letter0', 'letter0', 'letters'), ('letter5', 'letter5', 'letters'), ('cloze0', 'cloze0', 'texts')):
        open(f'{out}/lm_tasks/gpqa_local/{name}_{view}.yaml', 'w').write(f"""task: {name}_{view}
dataset_path: json
dataset_kwargs:
  data_files: /opt/flag_eval/gpqa_local/data/{name}.jsonl
test_split: train
output_type: multiple_choice
doc_to_text: "{{{{{field}}}}}"
doc_to_choice: "{{{{{choice}}}}}"
doc_to_target: gold
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
  - metric: acc_norm
    aggregation: mean
    higher_is_better: true
num_fewshot: 0
metadata:
  version: 1.0
""")


dia = gpqa_rows(f'{gdir}/gpqa_diamond.csv'); main = gpqa_rows(f'{gdir}/gpqa_main.csv')
dq = {r['q'] for r in dia}; mq = {r['q'] for r in main}
# Diamond lies inside Main, so the 5 examples come from Main items outside Diamond; for Main they are removed from the scored set.
shot_pool = [r for r in main if r['q'] not in dq]
shots = random.Random(5).sample(shot_pool, 5); sq = {r['q'] for r in shots}
write('gpqa_diamond', dia, shots, L4)
main_eval = [r for r in main if r['q'] not in sq]
write('gpqa_main', main_eval, shots, L4)
print('gpqa diamond', len(dia), 'main scored', len(main_eval), 'diamond-in-main', len(dq & mq), 'shot pool', len(shot_pool))
if sjson != '-':
    allr = []
    for l in open(sjson, encoding='utf-8'):
        r = json.loads(l); opts = r['options']
        try:
            g = opts.index(r['answer'])
        except ValueError:
            continue  # answer text not among the options (known SuperGPQA defect): excluded and counted
        if not (2 <= len(opts) <= 10) or len(r['question']) > 6000:
            continue
        allr.append(dict(id=r.get('uuid') or hashlib.sha256(r['question'].encode()).hexdigest()[:12], q=r['question'].strip(),
                         choices=[o.strip() for o in opts], gold=g, discipline=r.get('discipline', '?')))
    by = {}
    for r in allr:
        by.setdefault(r['discipline'], []).append(r)
    rng = random.Random(0); pick = []
    for d in sorted(by):
        k = round(3000 * len(by[d]) / len(allr)); pick += rng.sample(by[d], min(k, len(by[d])))
    pick = pick[:3000]; ids = {r['id'] for r in pick}
    shots = random.Random(1).sample([r for r in allr if r['id'] not in ids and len(r['q']) < 600], 5)
    write('supergpqa3k', pick, shots, L10)
    print('supergpqa usable', len(allr), 'picked', len(pick), 'disciplines', len(by))
