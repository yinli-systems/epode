#!/usr/bin/env python3
"""sci28 (2026-11-14): grade-school science questions written together with the fact or explanation that answers them,
for the knowledge use that OpenBookQA / ARC / SciQ test. Train splits only:
  OpenBookQA "additional"   question + the core science fact the question was written from (fact1)
  SciQ                      question + its support paragraph
  QASC                      two facts + their composition (combinedfact) + question
  ARC Easy / Challenge      question
  ScienceQA (text only)     lecture (each distinct lecture once) + question + context + solution
Layouts (by a seeded draw per item): 70% plain - the fact / passage first, then the question and its answer as text
(an incomplete stem is completed by its answer, no option letters); 30% multiple choice - options shuffled (letters
balanced), answer line, the fact or solution as explanation.
Decontamination: every question that is a near duplicate (data19.QDecon: same content words, or Jaccard >= 0.7) of a
test OR validation question of OBQA, ARC, SciQ, QASC or ScienceQA is dropped; every document also passes data19's
13-token index (Decon65 + decon18) in the Writer. Exact duplicate questions inside the sources are kept once.
Routing: worker 0 / 1 by the parity of the text hash.
usage: KF19_ROOT=/opt/data27 KF19_TOK=<tokenizer> build28_sci.py [control|build]"""
import glob, hashlib, json, os, random, re, sys, collections
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('RAYON_NUM_THREADS', '1')
sys.path[:0] = [p for p in ('/opt/t18', '/opt/keyframe-v12-20261106') if os.path.exists(p + '/data19.py')][:1]
import data19 as D
import pyarrow.parquet as pq
R = '/opt/data28/raw'; rng = random.Random(28); NAME = 'sci28'
rows = lambda pat, cols=None: [x for f in sorted(glob.glob(f'{R}/{pat}')) for x in pq.read_table(f, columns=cols).to_pylist()]

def test_questions():
    q = []
    for split in ('test', 'validation'):
        q += [r['question_stem'] for r in rows(f'allenai__openbookqa/main/{split}-*.parquet', ['question_stem'])]
        q += [r['question'] for c in ('ARC-Easy', 'ARC-Challenge') for r in rows(f'allenai__ai2_arc/{c}/{split}-*.parquet', ['question'])]
        q += [r['question'] for r in rows(f'allenai__sciq/data/{split}-*.parquet', ['question'])]
        q += [r['question'] for r in rows(f'allenai__qasc/data/{split}-*.parquet', ['question'])]
        q += [r['question'] for r in rows(f'derek-thomas__ScienceQA/data/{split}-*.parquet', ['question'])]
    return q

def sent(t):
    t = t.strip(); return (t[:1].upper() + t[1:]).rstrip('.') + '.' if t else t
def plain(stem, ans):
    stem, ans = stem.strip(), ans.strip()
    if '?' in stem or stem.endswith(':'): return f'Question: {stem}\nAnswer: {ans}'
    return f'{stem} {ans}'.rstrip('.') + '.'                        # an incomplete stem completed by its answer
def mcq(stem, ans, others, expl):
    opts = [ans] + [o for o in others if o and o.strip() != ans.strip()]; rng.shuffle(opts); L = 'ABCDEFGH'
    lines = '\n'.join(f'{L[i]}. {o.strip()}' for i, o in enumerate(opts))
    out = f'Question: {stem.strip()}\n{lines}\nAnswer: {L[opts.index(ans)]}. {ans.strip()}'
    return out + (f'\nExplanation: {expl.strip()}' if expl and expl.strip() else ''), L[opts.index(ans)]

def items():
    """(source, question, answer, other options, fact/passage or '', explanation for the MCQ layout)"""
    for r in rows('allenai__openbookqa/additional/train-*.parquet'):
        ch = dict(zip(r['choices']['label'], r['choices']['text'])); a = ch.get(r['answerKey'])
        if a: yield 'obqa', r['question_stem'], a, [v for k, v in ch.items() if k != r['answerKey']], sent(r['fact1']), sent(r['fact1'])
    for r in rows('allenai__sciq/data/train-*.parquet'):
        yield 'sciq', r['question'], r['correct_answer'], [r['distractor1'], r['distractor2'], r['distractor3']], (r['support'] or '').strip(), ''
    for r in rows('allenai__qasc/data/train-*.parquet'):
        ch = dict(zip(r['choices']['label'], r['choices']['text'])); a = ch.get(r['answerKey'])
        if a:
            facts = f"{sent(r['fact1'])} {sent(r['fact2'])} Together: {sent(r['combinedfact'])}"
            yield 'qasc', r['question'], a, [v for k, v in ch.items() if k != r['answerKey']], facts, sent(r['combinedfact'])
    for c in ('ARC-Easy', 'ARC-Challenge'):
        for r in rows(f'allenai__ai2_arc/{c}/train-*.parquet'):
            ch = dict(zip(r['choices']['label'], r['choices']['text'])); a = ch.get(r['answerKey'])
            if a: yield 'arc', r['question'], a, [v for k, v in ch.items() if k != r['answerKey']], '', ''
    seen = set()
    for r in rows('derek-thomas__ScienceQA/data/train-*.parquet', ['image', 'question', 'choices', 'answer', 'hint', 'lecture', 'solution']):
        if r['image'] is not None or not r['choices'] or r['answer'] is None: continue
        lec = (r['lecture'] or '').strip(); ctx = (r['hint'] or '').strip()
        lead = lec if lec and lec not in seen else ''; seen.add(lec)
        q = (f'{ctx}\n' if ctx else '') + r['question']
        a = r['choices'][r['answer']]
        yield 'scienceqa', q, a, [c for i, c in enumerate(r['choices']) if i != r['answer']], lead, (r['solution'] or '').strip()

def render(src, q, a, others, fact, expl):
    if rng.random() < 0.7 or len(others) < 1:
        body = plain(q, a)
        if src == 'scienceqa' and expl: body += f'\n{expl}'
        return (f'{fact}\n\n{body}' if fact else body), 'plain', None
    t, L = mcq(q, a, others, expl or (fact if src != 'sciq' else ''))
    return (f'{fact}\n\n{t}' if fact and src in ('sciq', 'scienceqa') else t), 'mcq', L

def control(qd):
    tq = test_questions()[:400]
    flagged = sum(qd.dup(q) for q in tq) / len(tq)
    para = [re.sub(r'\bthe\b', 'a', q, count=1) + ' ' for q in tq[:200]]
    flagged_p = sum(qd.dup(q) for q in para) / len(para)
    neg = ['Which planet in the solar system has the strongest magnetic field and the most moons discovered by spacecraft?',
           'A student pours vinegar on chalk and sees bubbles; which gas do the bubbles most likely contain?']
    ok = flagged == 1.0 and flagged_p > 0.9 and not any(qd.dup(q) for q in neg)
    print(f'CONTROL qdecon: test questions {flagged:.3f}, light paraphrases {flagged_p:.3f}, new questions {[qd.dup(q) for q in neg]} -> {"ok" if ok else "FAILED"}', flush=True)
    return ok

if __name__ == '__main__':
    tq = test_questions(); qd = D.QDecon(tq); print('test + validation questions', len(tq), flush=True)
    if not control(qd): raise SystemExit('positive control failed: nothing built')
    if sys.argv[1:] == ['control']: sys.exit(0)
    decon = D.Decon(); W = {}
    for k in (0, 1):
        w = D.Writer(NAME, decon); w.dir = f'{D.OUT}/w{k}/{NAME}'; os.makedirs(w.dir, exist_ok=True); W[k] = w
    st = collections.Counter(); letters = collections.Counter(); seenq = set(); samples = []
    for src, q, a, others, fact, expl in items():
        st[f'{src}_in'] += 1
        key = ' '.join(D.qwords(q))
        if key in seenq: st[f'{src}_dup'] += 1; continue
        seenq.add(key)
        if qd.dup(q): st[f'{src}_test_near_dup'] += 1; continue
        text, lay, L = render(src, q, a, others, fact, expl)
        if L: letters[L] += 1
        st[f'{src}_{lay}'] += 1
        if len(samples) < 400: samples.append(dict(src=src, layout=lay, text=text))
        W[hashlib.md5(text.encode()).digest()[0] & 1].add(text)
    out = {}
    for k, w in W.items():
        w._flush(); w._part(); out[f'w{k}'] = dict(w.st)
    rng.shuffle(samples)
    with open(f'{D.OUT}/_samples_{NAME}.jsonl', 'w') as f:
        for x in samples[:60]: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    json.dump(dict(out, items=st, mcq_letters=letters), open(f'{D.OUT}/_stats28_{NAME}.json', 'w'), indent=1)
    print('DOMAIN', NAME, json.dumps(out), json.dumps(st), json.dumps(letters), flush=True)
    print('BUILD28_SCI_DONE', flush=True)
