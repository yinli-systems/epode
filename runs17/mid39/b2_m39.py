"""mid39 block 2: science / commonsense multiple choice from TRAIN splits (2026-11-15), one set: csmc_m39.
Per item either the lm-eval scoring layout (the gold continuation written out, 0-shot style) or a lettered layout with
the options SHUFFLED (gold letter uniform); 4 items per document separated by a blank line (few-shot shape).
ARC-E/C   "Question: {q}\nAnswer: {gold}"                        SciQ   "{support}\nQuestion: {q}\nAnswer: {gold}"
QASC      "{fact1} {fact2}\nQuestion: {q}\nAnswer: {gold}"       CSQA   "Question: {q}\nAnswer: {gold}"
SIQA      "Q: {context} {question}\nA: {gold}"                   PIQA   "Question: {goal}\nAnswer: {gold}"
COPA      "{premise} because / therefore {choice}"               WinoGrande  the sentence with the right option filled in
HellaSwag "{activity}: {ctx} {gold ending}" with [header] / [title] / [step] markers removed (lm-eval preprocess)
OBQA      "{question_stem} {gold}" (train; decon39 question level removes the near-duplicates of the test set)
Every item is checked by decon39 (question level + 13-gram) in finalize; letter histogram printed."""
import os, sys, re, random, collections
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/t18/weak')
from decon39 import ld
from m39lib import finalize, letters_shuffle
R = random.Random(392); LH = collections.Counter(); C = collections.Counter()
def pre(t): t = t.strip().replace(' [title]', '. '); t = re.sub(r'\[.*?\]', '', t); return t.replace('  ', ' ')
def mc(q, gold, wrong, head='Question: ', ans='Answer: '):
    opts, L = letters_shuffle(R, gold, wrong); LH[L] += 1
    return f"{head}{q}\n" + '\n'.join(f"{'ABCDE'[i]}. {o}" for i, o in enumerate(opts)) + f"\n{ans}{L}"
def items():
    out = []                                                     # (text, question, (question, options, gold) or None)
    for cfg in ('ARC-Easy', 'ARC-Challenge'):
        for r in ld('allenai/ai2_arc', cfg, split='train'):
            k = r['choices']['label'].index(r['answerKey']) if r['answerKey'] in r['choices']['label'] else None
            if k is None: continue
            g = r['choices']['text'][k]; w = [t for j, t in enumerate(r['choices']['text']) if j != k]
            out.append((f"Question: {r['question']}\nAnswer: {g}" if R.random() < 0.5 else mc(r['question'], g, w), r['question'], (r['question'], [g] + w))); C['arc'] += 1
    for r in ld('allenai/sciq', split='train'):
        w = [r['distractor1'], r['distractor2'], r['distractor3']]
        sup = (r['support'].strip() + '\n') if r['support'] else ''
        out.append((f"{sup}Question: {r['question']}\nAnswer: {r['correct_answer']}" if R.random() < 0.5 else sup + mc(r['question'], r['correct_answer'], w), r['question'], (r['question'], [r['correct_answer']] + w))); C['sciq'] += 1
    for r in ld('allenai/qasc', split='train'):
        k = r['choices']['label'].index(r['answerKey']); g = r['choices']['text'][k]; w = [t for j, t in enumerate(r['choices']['text']) if j != k]
        out.append((f"{r['fact1']} {r['fact2']}\nQuestion: {r['question']}\nAnswer: {g}" if R.random() < 0.5 else mc(r['question'], g, w[:4]), r['question'], (r['question'], [g] + w))); C['qasc'] += 1
    for r in ld('tau/commonsense_qa', split='train'):
        if not r['answerKey']: continue
        k = r['choices']['label'].index(r['answerKey']); g = r['choices']['text'][k]; w = [t for j, t in enumerate(r['choices']['text']) if j != k]
        out.append((f"Question: {r['question']}\nAnswer: {g}" if R.random() < 0.5 else mc(r['question'], g, w), r['question'], (r['question'], [g] + w))); C['csqa'] += 1
    for r in ld('allenai/social_i_qa', split='train', trust_remote_code=True):
        a = [r['answerA'], r['answerB'], r['answerC']]; k = int(r['label']) - 1; q = f"{r['context']} {r['question']}"
        out.append((f"Q: {q}\nA: {a[k]}" if R.random() < 0.5 else mc(q, a[k], [x for j, x in enumerate(a) if j != k], 'Q: ', 'A: '), q, (q, [a[k]] + [x for j, x in enumerate(a) if j != k]))); C['siqa'] += 1
    for r in ld('baber/piqa', split='train'):
        s = [r['sol1'], r['sol2']]; k = int(r['label'])
        out.append((f"Question: {r['goal']}\nAnswer: {s[k]}" if R.random() < 0.6 else mc(r['goal'], s[k], [s[1 - k]]), r['goal'], None)); C['piqa'] += 1
    for r in ld('aps/super_glue', 'copa', split='train', trust_remote_code=True):
        ch = [r['choice1'], r['choice2']][r['label']]; conn = 'because' if r['question'] == 'cause' else 'therefore'
        out.append((f"{r['premise'].rstrip('.')} {conn} {ch[0].lower() + ch[1:]}", r['premise'], None)); C['copa'] += 1
    for r in ld('allenai/winogrande', 'winogrande_xl', split='train', trust_remote_code=True):
        o = r['option1'] if r['answer'] == '1' else r['option2']
        out.append((r['sentence'].replace('_', o), r['sentence'], None)); C['winogrande'] += 1
    for r in ld('Rowan/hellaswag', split='train'):
        ctx = pre(r['ctx_a'] + ' ' + r['ctx_b'].capitalize()); g = pre(r['endings'][int(r['label'])])
        out.append((f"{pre(r['activity_label'])}: {ctx} {g}", r['ctx'], None)); C['hellaswag'] += 1
    for r in ld('allenai/openbookqa', 'main', split='train'):
        k = r['choices']['label'].index(r['answerKey']); g = r['choices']['text'][k]; w = [t for j, t in enumerate(r['choices']['text']) if j != k]
        out.append((f"{r['question_stem']} {g}" if R.random() < 0.5 else mc(r['question_stem'], g, w), r['question_stem'], (r['question_stem'], [g] + w))); C['obqa'] += 1
    return out
if __name__ == '__main__':
    import m39lib as L
    from multiprocessing import Pool
    it = items(); L._init()
    with Pool(int(os.environ.get("M39_PROCS", "16"))) as P: hit = P.map(L._chk, [(t, [q]) for t, q, _ in it], chunksize=128)
    bys = collections.Counter(L._D.sets[i] for i, _ in hit if i >= 0)
    it = [x for x, (i, _) in zip(it, hit) if i < 0]
    print('CSMC item-level decon removed', sum(bys.values()), dict(bys.most_common()), flush=True)
    # reader (2026-11-15): 8 of 51 items wrong or doubtful, mostly source label noise (SIQA / QASC / CSQA); items with an
    # option set are kept only if DeepSeek, answering blind with shuffled letters, picks the gold option
    from ds39 import chat, spent
    from concurrent.futures import ThreadPoolExecutor
    def agree(x):
        _, _, v = x
        if v is None: return True
        try:
            q, opts = v; rr = random.Random(q); o = list(opts); rr.shuffle(o); LL = 'ABCDEFGHIJ'; L2 = LL[o.index(opts[0])]
            out = chat([{'role': 'user', 'content': q + '\n' + '\n'.join(f"{LL[i]}. {t}" for i, t in enumerate(o)) + '\nAnswer with the letter of the best option only.'}], 'b2_csmc_blind', max_tokens=3)
            m = re.search(r'[A-J]', out or ''); return bool(m) and m.group(0) == L2
        except Exception: return False
    with ThreadPoolExecutor(24) as ex: ok = list(ex.map(agree, it))
    bysrc = collections.Counter(); n_v = sum(1 for x in it if x[2] is not None)
    print('CSMC blind verified', n_v, 'disagree', sum(1 for x, k in zip(it, ok) if not k), 'spent $%.3f' % spent(), flush=True)
    it = [x for x, k in zip(it, ok) if k]
    R.shuffle(it); docs = []
    for i in range(0, len(it), 4):
        g = it[i:i + 4]; docs.append({'text': '\n\n'.join(t for t, _, _ in g), 'qs': [q for _, q, _ in g]})
    print('CSMC sources', dict(C), 'letters', dict(sorted(LH.items())), flush=True)
    finalize('csmc_m39b', docs)
    print('B2_DONE', flush=True)
