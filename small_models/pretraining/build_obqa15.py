#!/usr/bin/env python3
"""Science-fact reasoning data aimed at OpenBookQA (and ARC/SciQ), written in the exact patterns the eval scores.

Eval templates (eval_kf12.py): OBQA "{stem} {answer}" (no "Question:"; the stem is often an unfinished sentence),
ARC "Question: ..\\nAnswer: {text}", SciQ "{support}\\nQuestion: ..\\nAnswer: {text}". Every item is written in several
patterns, and one document holds 3-6 items of ONE pattern, so each pattern repeats like a few-shot prompt:
  obqa     "{question} {answer}"                                   QASC, ARC, SciQ
  combine  "{fact1} {fact2} Therefore, {combined fact}."            QASC (two facts -> the conclusion OBQA asks for)
  facts_qa "{fact1} {fact2}\\nQuestion: {q}\\nAnswer: {a}"           QASC
  arc      "Question: {q}\\nAnswer: {a}"                           QASC (ARC and SciQ already have it in bench_en)
  letter   MMLU letter template, options shuffled                  ARC, SciQ (QASC has two orders in cs15_mc)
Domains: obqa15_qasc (QASC, to be repeated 4-5x in the mix) and obqa15_arcsci (ARC and SciQ). Only train and
validation splits; every item body is checked against the 13-gram eval index (ARC, OBQA and SciQ test items included).
usage: build_obqa15.py --qasc DIR --arc DIR --sciq DIR --out /opt/data14/reels15 --table T --tokenizer J --tag X
"""
import argparse, glob, json, os, random, re
import pyarrow.parquet as pq
import build_reels_v12 as B

L = 'ABCDEFGH'
HEAD = 'The following are multiple choice questions (with answers) about science.\n\n'


def table(paths):
    for f in paths:
        yield from pq.read_table(f).to_pylist()


def sent(t):
    t = re.sub(r'\s+', ' ', str(t or '')).strip()
    return (t[:1].upper() + t[1:]).rstrip('.') + '.' if t else ''


def letter(rng, q, opts, gold):
    order = list(range(len(opts))); rng.shuffle(order)
    return q.strip() + '\n' + '\n'.join(f'{L[i]}. {opts[j].strip()}' for i, j in enumerate(order)) + f'\nAnswer: {L[order.index(gold)]}'


def items(a, rng):
    """(domain, pattern, body)."""
    for r in table(sorted(glob.glob(f'{a.qasc}/*train*.parquet') + glob.glob(f'{a.qasc}/*validation*.parquet'))):
        if r['answerKey'] not in r['choices']['label']:
            continue
        q, ans = r['question'].strip(), r['choices']['text'][r['choices']['label'].index(r['answerKey'])].strip()
        f1, f2, cf = sent(r['fact1']), sent(r['fact2']), sent(r['combinedfact'])
        yield ('obqa15_qasc', 'obqa', f'{q} {ans}')
        if f1 and f2 and cf:
            yield ('obqa15_qasc', 'combine', f'{f1} {f2} Therefore, {cf[:1].lower() + cf[1:]}')
            yield ('obqa15_qasc', 'facts_qa', f'{f1} {f2}\nQuestion: {q}\nAnswer: {ans}')
        yield ('obqa15_qasc', 'arc', f'Question: {q}\nAnswer: {ans}')
    arc = sorted(glob.glob(f'{a.arc}/*/train_*.parquet') + glob.glob(f'{a.arc}/*/validation_*.parquet'))
    for r in table(arc):
        lab = r['choices']['label']
        if r['answerKey'] in lab:
            g = lab.index(r['answerKey']); opts = r['choices']['text']
            yield ('obqa15_arcsci', 'obqa', f"{r['question'].strip()} {opts[g].strip()}")
            yield ('obqa15_arcsci', 'letter', letter(rng, r['question'], opts, g))
    for r in table(sorted(glob.glob(f'{a.sciq}/*/train_*.parquet') + glob.glob(f'{a.sciq}/*/validation_*.parquet'))):
        opts = [r['correct_answer'], r['distractor1'], r['distractor2'], r['distractor3']]
        yield ('obqa15_arcsci', 'obqa', f"{r['question'].strip()} {r['correct_answer'].strip()}")
        yield ('obqa15_arcsci', 'letter', letter(rng, r['question'], opts, 0))


def main():
    ap = argparse.ArgumentParser()
    for k in ('qasc', 'arc', 'sciq', 'out', 'table', 'tokenizer', 'tag'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    B.setup(a.tokenizer, a.table, '', '')
    rng = random.Random('obqa15')
    by, st = {}, {}
    for dom, pat, body in items(a, rng):
        s = st.setdefault(f'{dom}/{pat}', dict(items=0, contaminated=0))
        s['items'] += 1
        if B.contaminated(body):
            s['contaminated'] += 1; continue
        by.setdefault((dom, pat), []).append(body)
    docs = []
    for (dom, pat), bodies in by.items():
        rng.shuffle(bodies); i = 0
        while i < len(bodies):
            k = rng.randint(3, 6)
            head = HEAD if pat == 'letter' else ''
            docs.append((dom, head + '\n\n'.join(bodies[i:i + k]))); i += k
    rng.shuffle(docs)
    out = {}
    for dom in {d for d, _ in docs}:
        os.makedirs(f'{a.out}/{dom}', exist_ok=True)
        stats = dict(tokens=0, bytes=0, docs=0)
        with open(f'{a.out}/{dom}/{a.tag}_obqa15.u16.tmp', 'wb') as fh:
            texts = [t for d, t in docs if d == dom]
            for i in range(0, len(texts), 512):
                B.flush(texts[i:i + 512], fh, [], stats)
        os.replace(f'{a.out}/{dom}/{a.tag}_obqa15.u16.tmp', f'{a.out}/{dom}/{a.tag}_obqa15.u16')
        out[dom] = stats
    print('PATTERNS', json.dumps(st), flush=True)
    print('DOMAINS', json.dumps(out), flush=True)
    seen = set()
    for dom, text in docs:
        key = (dom, text[:12])
        if dom not in seen or len(seen) < 6:
            seen.add(dom); print('EXAMPLE', dom, repr(text[:500]), flush=True)
    print('OBQA15_DONE', flush=True)


if __name__ == '__main__':
    main()
