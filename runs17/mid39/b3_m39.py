"""mid39 block 3: yes/no and reading from TRAIN splits, lm-eval layouts (2026-11-15).
boolq_m39  BoolQ train, yes/no exactly balanced (yes downsampled), "{passage}\nQuestion: {q}?\nAnswer: yes" (60%) and
           "Passage: ...\nQ: ...?\nA: Yes." (40%)
race_m39   RACE train (middle+high): per article either the lm-eval layout (Article + Question/Answer text pairs) or a
           lettered layout with the options SHUFFLED so the gold letter is uniform; cloze "_" questions kept as in RACE
drop_m39   DROP train grouped by passage (<= 6 questions): "Passage: ...\nQuestion: ...\nAnswer: ..."; answer = number,
           date or the spans; span answers must occur in the passage, else the question is dropped
coqa_m39   CoQA train: story + all Q/A turns (lm-eval coqa layout)
squad_m39  SQuAD v1.1 train grouped by paragraph (<= 5 questions), answer must be a substring of the context
cbqa_m39   closed-book TriviaQA (rc.nocontext, canonical answer value, not the alias list) and NQ-open, 8 Q/A per doc,
           lm-eval layouts "Question: {q}?\nAnswer: {a}" and "Q: {q}?\nA: {a}"
usage: b3_m39.py <set> | all"""
import os, sys, re, json, random, collections
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/t18/weak')
from decon39 import ld
from m39lib import finalize, letters_shuffle
R = random.Random(39)
def boolq():
    d = list(ld('google/boolq', split='train')); yes = [r for r in d if r['answer']]; no = [r for r in d if not r['answer']]
    # BoolQ train labels are noisy (reader: 3 of 20 wrong, e.g. "continuous implies differentiable" = yes): keep an item only
    # if DeepSeek, given passage + question blind, gives the same yes/no; "X or Y?" questions dropped
    from ds39 import chat, spent
    from concurrent.futures import ThreadPoolExecutor
    def agree(r):
        if re.search(r'\bor\b', r['question']): return False
        out = chat([{'role': 'user', 'content': f"{r['passage']}\n\nQuestion: {r['question']}?\nAnswer with yes or no only."}], 'b3_boolq_blind', max_tokens=3)
        a = (out or '').strip().lower()
        return a.startswith('yes') == bool(r['answer']) and (a.startswith('yes') or a.startswith('no'))
    with ThreadPoolExecutor(24) as ex: ok = list(ex.map(agree, d))
    print('BOOLQ blind agree', sum(ok), 'of', len(d), 'spent $%.3f' % spent(), flush=True)
    d = [r for r, k in zip(d, ok) if k]; yes = [r for r in d if r['answer']]; no = [r for r in d if not r['answer']]
    R.shuffle(yes); yes = yes[:len(no)]; items = yes + no; R.shuffle(items); docs = []
    for r in items:
        q = r['question'].strip().rstrip('?'); a = 'yes' if r['answer'] else 'no'
        t = (f"{r['passage'].strip()}\nQuestion: {q}?\nAnswer: {a}" if R.random() < 0.6 else f"Passage: {r['passage'].strip()}\nQ: {q[0].upper() + q[1:]}?\nA: {a.capitalize()}.")
        docs.append({'text': t, 'qs': [q], 'label': a})
    return docs
def race():
    by = collections.defaultdict(list)
    for r in ld('ehovy/race', 'all', split='train'): by[r['article']].append(r)
    docs = []; lh = collections.Counter()
    for art, qs in by.items():
        if R.random() < 0.5:
            body = f"Article: {art.strip()}\n\n" + '\n\n'.join(f"Question: {q['question'].strip()}\nAnswer: {q['options']['ABCD'.index(q['answer'])]}" for q in qs)
            docs.append({'text': body, 'qs': []})
        else:
            parts = []
            for q in qs:
                gold = q['options']['ABCD'.index(q['answer'])]; wrong = [o for j, o in enumerate(q['options']) if j != 'ABCD'.index(q['answer'])]
                opts, L = letters_shuffle(R, gold, wrong); lh[L] += 1
                parts.append(f"Question: {q['question'].strip()}\n" + '\n'.join(f"{'ABCD'[j]}. {o}" for j, o in enumerate(opts)) + f"\nAnswer: {L}")
            docs.append({'text': f"Article: {art.strip()}\n\n" + '\n\n'.join(parts), 'qs': [], 'label': None})
    print('RACE letters', dict(sorted(lh.items())), flush=True); return docs
def drop():
    by = collections.defaultdict(list); c = collections.Counter()
    for r in ld('ucinlp/drop', split='train'): by[r['passage']].append(r)
    docs = []
    for p, qs in by.items():
        lines = []
        for r in qs[:6]:
            sp = [s for s in r['answers_spans']['spans'] if s]
            if not sp: c['no_answer'] += 1; continue
            typ = r['answers_spans']['types'][0] if r['answers_spans']['types'] else ''
            if typ in ('span', 'spans') and not all(s.lower() in p.lower() for s in sp): c['span_not_in_passage'] += 1; continue
            lines.append(f"Question: {r['question'].strip()}\nAnswer: {', '.join(dict.fromkeys(sp))}"); c['kept'] += 1
        if lines: docs.append({'text': f"Passage: {p.strip()}\n" + '\n'.join(lines), 'qs': []})
    print('DROP', dict(c), flush=True); return docs
def coqa():
    docs = []
    for r in ld('stanfordnlp/coqa', split='train'):
        turns = '\n\n'.join(f"Q: {q.strip()}\nA: {a.strip()}" for q, a in zip(r['questions'], r['answers']['input_text']))
        docs.append({'text': f"{r['story'].strip()}\n\n{turns}", 'qs': []})
    return docs
def squad():
    by = collections.defaultdict(list); c = collections.Counter()
    for r in ld('rajpurkar/squad', split='train'): by[(r['title'], r['context'])].append(r)
    docs = []
    for (ti, ctx), qs in by.items():
        lines = []
        for r in qs[:5]:
            a = r['answers']['text'][0] if r['answers']['text'] else ''
            if not a or a not in ctx: c['answer_not_in_context'] += 1; continue
            lines.append(f"Question: {r['question'].strip()}\n\nAnswer: {a}"); c['kept'] += 1
        if lines: docs.append({'text': f"Title: {ti.replace('_', ' ')}\n\nBackground: {ctx.strip()}\n\n" + '\n\n'.join(lines), 'qs': []})
    print('SQUAD', dict(c), flush=True); return docs
def cbqa():
    tq = [(r['question'].strip().rstrip('?'), r['answer']['value']) for r in ld('mandarjoshi/trivia_qa', 'rc.nocontext', split='train') if r['answer']['value']]
    nq = [(r['question'].strip().rstrip('?'), r['answer'][0]) for r in ld('google-research-datasets/nq_open', split='train') if r['answer']]
    R.shuffle(tq); R.shuffle(nq); docs = []
    for i in range(0, len(tq), 8):
        g = tq[i:i + 8]; docs.append({'text': '\n\n'.join(f"Question: {q}?\nAnswer: {a}" for q, a in g), 'qs': [q for q, _ in g]})
    for i in range(0, len(nq), 8):
        g = nq[i:i + 8]; docs.append({'text': '\n\n'.join(f"Q: {q}?\nA: {a}" for q, a in g), 'qs': [q for q, _ in g]})
    return docs
# passage-based sets: decon by the passage (13-gram) only; their generic questions ("What is the best title for the passage?",
# "How many field goals were in the game?") recur across unrelated test passages and gave 42% false positives in race_m39 / drop_m39
SETS = {'boolq_m39b': boolq, 'race_m39b': race, 'drop_m39b': drop, 'coqa_m39b': coqa, 'squad_m39b': squad, 'cbqa_m39': cbqa}
if __name__ == '__main__':
    for n, f in SETS.items():
        if sys.argv[1] in (n, 'all'): finalize(n, f())
    print('B3_DONE', flush=True)
