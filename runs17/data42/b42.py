#!/usr/bin/env python3
"""data42: training splits of benchmarks that had no format data in the mid41 mix (2026-11-20).
Built on the eval pod with the mid39 tooling (m39lib.finalize: exact dedup, decon39 question level + 13-gram against the
283,909 test items, bpe65536 tokenisation, two worker halves); out /workspace/kf_data42/out/w{0,1}/<set>.
  med42   MedMCQA train (single-answer items) + MedQA-USMLE 4-option train: MMLU medicine / biology, MMLU-Pro health
  mc42    MathQA train (AQuA-derived maths MC with rationales) + SuperGLUE COPA train (400 items, too small alone)
Layouts per item (4 items per document, blank line between, few-shot shape):
  lm-eval MMLU letter layout (header once per document, options in shuffled order, gold letter uniform)
  cloze "Question: {q}\nAnswer: {gold text}" (the log-likelihood shape)
  MMLU-Pro style "Answer: Let's think step by step. {explanation} The answer is (X)." when an explanation exists
Positive controls before anything is written: MedMCQA `cop` must point at the option that its explanation names more
often than any shifted index (the earlier med30 letter bug); MedQA answer text must equal options[answer_idx];
MathQA rationales must end on the stated correct letter for most items. A failed control stops the build.
Deliberately not added (kept as independent G5 evaluations): AGIEval / LogiQA, TruthfulQA, LAMBADA, MuSR, PubMedQA.
usage: b42.py med42|mc42
"""
import os, sys, re, random, collections, json
os.environ.update(HF_HOME=os.environ.get('HF_HOME', '/opt/hf42'), HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1',
                  TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/t18/weak')
from decon39 import ld
import m39lib
from m39lib import finalize, letters_shuffle
m39lib.OUT = '/workspace/kf_data42/out'
name = sys.argv[1]
R = random.Random(420 + len(name)); C = collections.Counter()
HEAD = 'The following are multiple choice questions (with answers) about {}.\n\n'


def letter_item(q, gold, wrong, letters='ABCDEFGHIJ'):
    opts, L = letters_shuffle(R, gold, wrong)
    return f"{q}\n" + '\n'.join(f"{letters[i]}. {o}" for i, o in enumerate(opts)) + f"\nAnswer: {L}", L


def cot_item(q, gold, wrong, why):
    opts, L = letters_shuffle(R, gold, wrong)
    body = '\n'.join(f"{'ABCDEFGHIJ'[i]}. {o}" for i, o in enumerate(opts))
    return f"Question: {q}\nOptions:\n{body}\nAnswer: Let's think step by step. {why.strip()} The answer is ({L}).", L


def docs_from(items, subject):
    """items: (question, gold, wrong list, explanation or None); 4 per document, one layout per document."""
    R.shuffle(items); out = []
    for i in range(0, len(items), 4):
        grp = items[i:i + 4]; r = R.random(); lab = None
        if r < 0.45:
            parts = []
            for q, g, w, _ in grp:
                t, L = letter_item(q, g, w); parts.append(t); lab = lab or L
            text = HEAD.format(subject) + '\n\n'.join(parts); C['layout_letter'] += 1
        elif r < 0.80 or not any(e for *_, e in grp):
            text = '\n\n'.join(f"Question: {q}\nAnswer: {g}" for q, g, _, _ in grp); C['layout_cloze'] += 1
        else:
            parts = []
            for q, g, w, e in grp:
                if e:
                    t, L = cot_item(q, g, w, e); parts.append(t); lab = lab or L
                else:
                    parts.append(f"Question: {q}\nAnswer: {g}")
            text = '\n\n'.join(parts); C['layout_cot'] += 1
        d = {'text': text, 'qs': [q for q, *_ in grp]}
        if lab: d['label'] = lab
        out.append(d)
    return out


def clean(s):
    return re.sub(r'\s+', ' ', (s or '').strip())


def med():
    items = []; ctl = collections.Counter()
    for r in ld('openlifescienceai/medmcqa', split='train'):
        if r.get('choice_type') != 'single': C['medmcqa_multi_skipped'] += 1; continue
        o = [clean(r[k]) for k in ('opa', 'opb', 'opc', 'opd')]; k = r['cop']
        q = clean(r['question']); e = clean(r.get('exp'))
        if not q or len(set(o)) < 4 or any(len(x) == 0 for x in o) or not 0 <= k <= 3: C['medmcqa_bad'] += 1; continue
        if e and len(e) > 40:                                      # control: which index does the explanation name?
            el = e.lower()
            for s in range(4):
                if len(o[(k + s) % 4]) >= 4 and o[(k + s) % 4].lower() in el: ctl[s] += 1
        if e and not (40 <= len(e) <= 1500): e = None
        items.append((q, o[k], [x for j, x in enumerate(o) if j != k], e)); C['medmcqa'] += 1
    print('CONTROL medmcqa explanation names option at shift', dict(ctl), flush=True)
    if not ctl or ctl[0] < 2 * max(ctl[1], ctl[2], ctl[3]):
        raise SystemExit('CONTROL_FAIL medmcqa: cop does not match the explanations')
    bad = 0
    for r in ld('GBaker/MedQA-USMLE-4-options', split='train'):
        o = {k: clean(v) for k, v in r['options'].items()}; L = r['answer_idx']; q = clean(r['question'])
        if o.get(L) != clean(r['answer']): bad += 1; continue
        items.append((q, o[L], [v for k, v in sorted(o.items()) if k != L], None)); C['medqa'] += 1
    print('CONTROL medqa answer != options[answer_idx]:', bad, 'of', C['medqa'] + bad, flush=True)
    if bad > 0.01 * (C['medqa'] + bad): raise SystemExit('CONTROL_FAIL medqa')
    return docs_from(items, 'medicine')


OPT = re.compile(r"([a-e])\s*\)\s*(.*?)(?=\s*,\s*[a-e]\s*\)|$)")


def mc():
    items = []; ends = collections.Counter()
    for r in ld('allenai/math_qa', split='train', trust_remote_code=True):
        opts = dict((a, clean(b)) for a, b in OPT.findall(r['options'])); L = r['correct'].strip().lower()
        if sorted(opts) != list('abcde') or L not in opts or len(set(opts.values())) < 5: C['mathqa_bad'] += 1; continue
        why = clean(r['Rationale']).strip('"').strip()
        m = re.search(r'(?:answer|ans)\s*(?:is|:|=)?\s*\(?([a-e])\)?\s*\.?\s*$', why, re.I)
        ends['same' if m and m.group(1).lower() == L else 'other' if m else 'none'] += 1
        if m: why = why[:m.start()].rstrip(' .,;:')
        if m and m.group(1).lower() != L: why = None            # rationale ends on another letter: keep the item, drop it
        if why and not 40 <= len(why) <= 1500: why = None
        g = opts[L]; w = [v for k, v in opts.items() if k != L]
        items.append((clean(r['Problem']), g, w, why)); C['mathqa'] += 1
    print('CONTROL mathqa rationale ending letter vs correct:', dict(ends), flush=True)
    if ends['same'] < 3 * ends['other']: raise SystemExit('CONTROL_FAIL mathqa')
    docs = docs_from(items, 'high school mathematics')
    cp = []
    for r in ld('aps/super_glue', 'copa', split='train', trust_remote_code=True):
        ch = [r['choice1'], r['choice2']]; g = ch[r['label']]; conn = 'because' if r['question'] == 'cause' else 'therefore'
        if R.random() < 0.5:
            t = f"{r['premise'].rstrip('.')} {conn} {g[0].lower() + g[1:]}"
        else:
            opts, L = letters_shuffle(R, g, [ch[1 - r['label']]])
            t = (f"Premise: {r['premise']}\nWhat was the {r['question']}?\n" + '\n'.join(f"{'AB'[i]}. {o}" for i, o in enumerate(opts))
                 + f"\nAnswer: {L}")
        cp.append(t); C['copa'] += 1
    for i in range(0, len(cp), 4):
        docs.append({'text': '\n\n'.join(cp[i:i + 4]), 'qs': []})
    return docs


docs = med() if name == 'med42' else mc() if name == 'mc42' else sys.exit('unknown set')
print('COUNTS', json.dumps(C), 'docs', len(docs), flush=True)
finalize(name, docs, procs=int(os.environ.get('M39_PROCS', '32')))
print(f'BUILD42_DONE {name}', flush=True)
