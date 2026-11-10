#!/usr/bin/env python3
"""Benchmark-format training data for the Epode 7B (v17): every target benchmark gets solved examples in the exact
templates it is scored with, built only from train / dev splits, so the model learns each format (as the 500M, 1B and
E06 mid-trainings did) without seeing a single test item.

Templates (both families are written, because we report scores in both harnesses):
  lm      the lm-eval-harness templates our harness scores (eval_kf12.py / eval17.py)
  olmes   the OLMES templates (OLMo 3 base suite): "Question: ..\n A. ..\n B. ..\nAnswer: X" and the cloze "Answer: <text>"
  cot     "Question: ..\nAnswer: Let's think step by step. <rationale> So the answer is (X)." (MMLU-Pro / BBH style)
Sources (train / dev / validation only; the splits our harness scores are never read):
  piqa, siqa, csqa, hellaswag, winogrande, arc (easy + challenge), boolq, sciq, qasc (8 options), medmcqa, medqa,
  race, aqua_rat (5 options + rationale), mmlu auxiliary_train, gsm8k, math, drop, squad, nq_open, coqa, triviaqa, mbpp,
  CRUXEval-O-style output prediction from MBPP train asserts
Option counts vary from 2 to 10 (letters A-J) so the MMLU-Pro 10-option format is not new at test time.
Decontamination: every item body is checked on its own against a 13-gram index of all test sets
(/opt/evals17/decon/*.txt, /opt/evals17/decontam17.txt and the harness eval files); any hit drops the item.
Output: <out>/<domain>.jsonl, one document per line ({"text", "n_items"}), 1 to 5 solved items per document.
usage: build_bench17.py --out /opt/data17/bench17 [--cap 40000]
"""
import time
import argparse, glob, hashlib, json, os, random, re, sys
import numpy as np
from datasets import load_dataset
from hf17load import ld

L = 'ABCDEFGHIJ'
WORD = re.compile(r"\w+", re.U)


# ----------------------------------------------------------------- 13-gram decontamination (normalized words)
def grams(text, n=13):
    w = WORD.findall(text.lower())
    if len(w) < n:
        return np.zeros(0, dtype=np.uint64)
    h = np.array([int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), 'little') for x in w], dtype=np.uint64)
    out = np.zeros(len(w) - n + 1, dtype=np.uint64)
    for i in range(n):                                   # order-sensitive combination of the n word hashes
        out = out * np.uint64(1000003) + h[i:len(w) - n + 1 + i]
    return out


def build_index():
    files = glob.glob('/opt/evals17/decon/*.txt') + ['/opt/evals17/decontam17.txt']
    parts = []
    for f in files:
        for line in open(f, errors='ignore'):
            parts.append(grams(line))
    for f in ('/opt/omni-tide-20261102/data/keyframe_evalset_v4.json', '/opt/omni-tide-20261102/data/keyframe_genevalset_v2.json',
              '/opt/omni-tide-20261102/data/codeset.json'):
        if os.path.exists(f):
            parts.append(grams(open(f).read()))
    idx = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.uint64)
    print('INDEX 13-grams', len(idx), 'from', len(files), 'test files', flush=True)
    return idx


def clean(body, idx):
    """No 13-gram of the item occurs in any test text. idx is sorted and unique: one binary search per gram
    (np.isin would re-sort the whole 17.7M-entry index on every call)."""
    g = grams(body)
    if len(g) == 0 or len(idx) == 0:
        return True
    pos = np.minimum(np.searchsorted(idx, g), len(idx) - 1)
    return not (idx[pos] == g).any()


# ----------------------------------------------------------------- templates
def lm_mc(q, opts, gold, header=''):
    return (header + q.strip() + '\n' + '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(opts)) + f'\nAnswer: {L[gold]}')


def olmes_mc(q, opts, gold):
    return 'Question: ' + q.strip() + '\n' + '\n'.join(f' {L[i]}. {o}' for i, o in enumerate(opts)) + f'\nAnswer: {L[gold]}'


def cloze(q, ans):
    return f'Question: {q.strip()}\nAnswer: {ans.strip()}'


def cot(q, opts, gold, rationale):
    r = rationale.strip().replace('\n', ' ')
    return ('Question: ' + q.strip() + '\n' + '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(opts)) +
            f"\nAnswer: Let's think step by step. {r} So the answer is ({L[gold]}).")


# ----------------------------------------------------------------- sources -> (domain, body) items
def ds(repo, config=None, split='train'):
    try:
        return ld(repo, config, split)               # datasets, then HF's parquet conversion (hf17load.py)
    except Exception as e:
        print('SKIP', repo, config, split, type(e).__name__, str(e)[:120], flush=True)
        return []


def items(cap):
    rng = random.Random(17)
    def take(d):
        d = list(d); rng.shuffle(d); return d[:cap]
    for r in take(ds('baber/piqa')):
        o = [r['sol1'], r['sol2']]; g = int(r['label'])
        yield 'b17_piqa', cloze(r['goal'], o[g]); yield 'b17_piqa', olmes_mc(r['goal'], o, g)
    for r in take(ds('allenai/social_i_qa')):
        o = [r['answerA'], r['answerB'], r['answerC']]; g = int(r['label']) - 1; q = r['context'] + ' ' + r['question']
        yield 'b17_siqa', cloze(q, o[g]); yield 'b17_siqa', olmes_mc(q, o, g)
    for r in take(ds('tau/commonsense_qa')):
        o = r['choices']['text']; g = r['choices']['label'].index(r['answerKey'])
        yield 'b17_csqa', cloze(r['question'], o[g]); yield 'b17_csqa', olmes_mc(r['question'], o, g)
    for r in take(ds('Rowan/hellaswag')):
        ctx = (r['activity_label'] + ': ' + r['ctx_a'] + ' ' + r['ctx_b'].capitalize()).strip(); g = int(r['label'])
        yield 'b17_hellaswag', ctx + ' ' + r['endings'][g]; yield 'b17_hellaswag', olmes_mc(ctx, r['endings'], g)
    for r in take(ds('allenai/winogrande', 'winogrande_xl')):
        g = int(r['answer']) - 1; o = [r['option1'], r['option2']]
        yield 'b17_winogrande', r['sentence'].replace('_', o[g]); yield 'b17_winogrande', olmes_mc(r['sentence'], o, g)
    for cfg in ('ARC-Easy', 'ARC-Challenge'):
        for split in ('train', 'validation'):
            for r in take(ds('allenai/ai2_arc', cfg, split)):
                o = r['choices']['text']
                if r['answerKey'] not in r['choices']['label']: continue
                g = r['choices']['label'].index(r['answerKey'])
                yield 'b17_arc', cloze(r['question'], o[g]); yield 'b17_arc', olmes_mc(r['question'], o, g); yield 'b17_arc', lm_mc(r['question'], o, g)
    for r in take(ds('google/boolq')):
        a = 'yes' if r['answer'] else 'no'
        yield 'b17_boolq', f"{r['passage']}\nQuestion: {r['question']}?\nAnswer: {a}"
    for r in take(ds('allenai/sciq')):
        o = [r['distractor1'], r['distractor2'], r['distractor3'], r['correct_answer']]; rng.shuffle(o); g = o.index(r['correct_answer'])
        yield 'b17_sciq', f"{r['support']}\n" + cloze(r['question'], r['correct_answer']); yield 'b17_sciq', olmes_mc(r['question'], o, g)
    for r in take(ds('allenai/qasc')):
        o = r['choices']['text']; g = r['choices']['label'].index(r['answerKey']) if r['answerKey'] in r['choices']['label'] else None
        if g is None: continue
        yield 'b17_qasc', lm_mc(r['question'], o, g); yield 'b17_qasc', olmes_mc(r['question'], o, g)          # 8 options
    for r in take(ds('openlifescienceai/medmcqa')):
        o = [r['opa'], r['opb'], r['opc'], r['opd']]; g = int(r['cop'])
        yield 'b17_medmcqa', lm_mc(r['question'], o, g)
        if r.get('exp'): yield 'b17_medmcqa', cot(r['question'], o, g, r['exp'][:1500])
    for r in take(ds('GBaker/MedQA-USMLE-4-options')):
        keys = sorted(r['options']); o = [r['options'][k] for k in keys]; g = keys.index(r['answer_idx'])
        yield 'b17_medqa', lm_mc(r['question'], o, g)
    for r in take(ds('ehovy/race', 'all')):
        g = L.index(r['answer']); q = r['article'] + '\n\n' + r['question']
        yield 'b17_race', lm_mc(q, r['options'], g)
    for r in take(ds('deepmind/aqua_rat', 'raw')):
        o = [re.sub(r'^[A-E]\)', '', x).strip() for x in r['options']]; g = L.index(r['correct'])
        yield 'b17_aqua', lm_mc(r['question'], o, g); yield 'b17_aqua', cot(r['question'], o, g, r['rationale'])
    aux = take(ds('cais/mmlu', 'auxiliary_train'))
    for r in aux:
        r = r.get('train', r)
        o, g = list(r['choices']), int(r['answer'])
        yield 'b17_mmlu_aux', lm_mc(r['question'], o, g)
        # MMLU-Pro-style long option lists: pad with distractors drawn from other questions' wrong options
        k = rng.randint(6, 10)
        extra = [x for x in (rng.choice(aux).get('train', {}) or {}).get('choices', []) if x not in o]
        oo = o + extra[:max(0, k - len(o))]
        perm = list(range(len(oo))); rng.shuffle(perm); oo2 = [oo[p] for p in perm]
        yield 'b17_mmlupro_style', lm_mc(r['question'], oo2, perm.index(g))
    for r in take(ds('openai/gsm8k', 'main')):
        ans = r['answer'].split('####')[-1].strip(); sol = re.sub(r'<<.*?>>', '', r['answer'].split('####')[0]).strip()
        yield 'b17_gsm8k', f"Question: {r['question']}\nAnswer: {sol}\nThe answer is {ans}."
    for r in take(ds('EleutherAI/hendrycks_math', 'algebra')) + take(ds('EleutherAI/hendrycks_math', 'number_theory')) + \
             take(ds('EleutherAI/hendrycks_math', 'counting_and_probability')) + take(ds('EleutherAI/hendrycks_math', 'geometry')) + \
             take(ds('EleutherAI/hendrycks_math', 'intermediate_algebra')) + take(ds('EleutherAI/hendrycks_math', 'prealgebra')) + \
             take(ds('EleutherAI/hendrycks_math', 'precalculus')):
        yield 'b17_math', f"Problem:\n{r['problem']}\n\nSolution:\n{r['solution']}"
    for r in take(ds('ucinlp/drop')):
        a = r['answers_spans']['spans'][0] if r['answers_spans']['spans'] else ''
        if a: yield 'b17_drop', f"Passage: {r['passage']}\nQuestion: {r['question']}\nAnswer: {a}"
    for r in take(ds('rajpurkar/squad')):
        yield 'b17_squad', f"Title: {r['title']}\nBackground: {r['context']}\nQuestion: {r['question']}\nAnswer: {r['answers']['text'][0]}"
    for r in take(ds('google-research-datasets/nq_open')):
        yield 'b17_nq', f"Question: {r['question']}\nAnswer: {r['answer'][0]}"
    for r in take(ds('mandarjoshi/trivia_qa', 'rc.nocontext')):
        yield 'b17_triviaqa', f"Question: {r['question']}\nAnswer: {r['answer']['value']}"
    for r in take(ds('stanfordnlp/coqa')):
        turns = ''.join(f"\nQ: {q}\nA: {a}" for q, a in zip(r['questions'][:6], r['answers']['input_text'][:6]))
        yield 'b17_coqa', f"{r['story']}\n{turns.strip()}"
    for split in ('train', 'validation', 'prompt'):
        for r in ds('google-research-datasets/mbpp', 'full', split):
            yield 'b17_mbpp', f"You are an expert Python programmer, and here is your task: {r['text']} Your code should pass these tests:\n\n" + \
                '\n'.join(r['test_list']) + f"\n[BEGIN]\n{r['code']}\n[DONE]"
            for t in r['test_list']:                       # CRUXEval-O format: predict the output; the answer is the dataset's own assert
                m = re.match(r'^\s*assert\s+(.+?)\s*==\s*(.+?)\s*$', t)
                if m and '==' not in m.group(1) and len(m.group(2)) < 200:
                    yield 'b17_crux', (f"You are given a Python function and an assertion containing an input to the function. Complete the "
                                       f"assertion with a literal containing the output when executing the provided code on the given input.\n"
                                       f"[PYTHON]\n{r['code'].strip()}\nassert {m.group(1)} == ??\n[/PYTHON]\n[ANSWER]\nassert {m.group(1)} == {m.group(2)}\n[/ANSWER]")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cap', type=int, default=40000)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    idx = build_index(); rng = random.Random(1717)
    by = {}; kept = drop = 0
    drops = {}; t0 = time.time()
    for dom, body in items(a.cap):
        if clean(body, idx):
            by.setdefault(dom, []).append(body); kept += 1
        else:
            drop += 1; drops[dom] = drops.get(dom, 0) + 1
        if (kept + drop) % 20000 == 0:
            print('PROGRESS', kept + drop, 'items', round(time.time() - t0), 's  current', dom, flush=True)
    stats = {}
    for dom, bodies in by.items():
        rng.shuffle(bodies); n = 0
        with open(f'{a.out}/{dom}.jsonl', 'w') as f:
            i = 0
            while i < len(bodies):
                k = rng.randint(1, 5); doc = '\n\n'.join(bodies[i:i + k]); i += k
                f.write(json.dumps({'text': doc, 'n_items': min(k, len(bodies) - i + k)}, ensure_ascii=False) + '\n'); n += 1
        stats[dom] = dict(items=len(bodies), dropped=drops.get(dom, 0), docs=n, MB=round(os.path.getsize(f'{a.out}/{dom}.jsonl') / 1e6, 1))
        print('BENCH17', dom, json.dumps(stats[dom]), flush=True)
    json.dump(dict(stats=stats, kept=kept, dropped_contaminated=drop), open(f'{a.out}/stats.json', 'w'), indent=1)
    print('BENCH17_DONE kept', kept, 'dropped (13-gram hit)', drop, flush=True)


if __name__ == '__main__':
    main()
