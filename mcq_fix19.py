"""Rebuild a multiple-choice reel without answer-letter bias and with 2-10 options per question.

Why: fc_mmlu / sci_mmlu were written by a language model; their keys are B 48% / C 28% / A 16% / D 8% and nearly every
question has exactly 4 options. At step 14500 the 7B picks B on 50% of CommonsenseQA (never E) and A or B on 85% of MMLU-Pro
(10 options): it learned the letter prior, and has never seen E-J as a key.

What this does to every question (decoded text, one process per source file):
  * the gold option's position is drawn uniformly, the other options are shuffled
  * the number of options is varied: some questions lose one or two wrong options (2-3 options); questions whose options
    are all short answers (not statements) gain wrong options from other questions far away in the same file (5-10 options)
  * a borrowed option is never equal to any option of the question, never a statement, never an option that refers to
    other options, and comes from a question at least 64 questions away whose options have the same shape (see sig)
  * dropped: documents with more than one question (glued with stray separators), questions whose options refer to each other ("all of the above", "A and C"), questions about a passage,
    post or person that is not in the document, duplicate options, anything that does not parse
Nothing else in a document changes. The report gives the key distribution per number of options.

  python mcq_fix19.py --src /opt/data17/reels65/fc_mmlu --out /opt/data17/reels65/fc_mmlu_bal --tok tok17/bpe65536_r1.json --procs 32
"""
import argparse, glob, os, random, re, collections, json
from multiprocessing import Pool
import numpy as np

BLOCK = re.compile(r'(?s)(?:(?<=\n)|^)A\. .*?\nAnswer: ([A-J])(?=\n|$)')
OPT = re.compile(r'(?m)^([A-J])\. ')
REF = re.compile(r'(?i)\b(all|none|both|neither|any|either|two|each) of (the )?(above|these|them|the following|the options|the choices)\b|\b(the )?above\b|'
                 r'\b(options?|choices?|answers?|statements?) [A-J]\b|^(both|neither|either)\b.{0,40}\band\b|\bnone\b$')
LETREF = re.compile(r'\b[A-J] (and|or|&) [A-J]\b|\b[A-J], [A-J](,| and| or)')
CONTEXT = re.compile(r'(?i)\b(the|this|that) (poem|passage|text|article|post|author|speaker|writer|user|poster|narrator|excerpt|comment|thread|discussion|document|'
                     r'review|context|conversation|message|video|story|study|individual|person|op|commenter|original poster)\b|'
                     r'\b(mentioned|referenced|as described|as stated|as discussed|in question|according to the)\b|'
                     r'\b(their|his|her) (post|comment|situation|experience|opinion|view|concern|relationship)\b|\bsubreddits?\b|\breddit\b|\bupvot')
ROMAN = re.compile(r'^(I|II|III|IV|V|VI)\b( only|,| and | or |\.?$)|\b(I|II|III|IV) (and|or|only)\b')
ROMAN_STEM = re.compile(r'(?m)^(I|II|III|IV)\. ')
POLAR = re.compile(r'\b(EXCEPT|NOT|LEAST|FALSE|INCORRECT)\b|(?i:\b(not true|incorrect|false|untrue|least likely|is true|are true|is correct|are correct|is accurate|best describes|statements?)\b)')
NUM = re.compile(r'[-+$€£]?\d[\d,.]*\s?[%°a-zA-Zμ/^²³]{0,12}')
MINGAP, POOL = 64, 4096
KEEP_CONTEXT = os.environ.get('MCQ19_KEEP_CONTEXT', '0') == '1'   # 1: the passage is in the document (reading comprehension), keep such questions
MULTI = os.environ.get('MCQ19_MULTI', '0') == '1'                 # 1: several questions per document are the intended layout (few-shot style sets)
BORROW = os.environ.get('MCQ19_BORROW', '1') == '1'      # 0: never add options (shuffle and 2-4 options only); for sets whose
                                                         # questions are vague enough that a borrowed option could also be right
ADD = [(2, .05), (3, .10), (4, .45), (5, .12), (6, .06), (7, .04), (8, .05), (9, .03), (10, .10)]      # short-answer questions
CUT = [(2, .05), (3, .10), (4, .85)]                                                                   # every other 4-option question
norm = lambda s: re.sub(r'\W+', ' ', s.lower()).strip()


def sig(t):
    """The shape of a short answer: borrowed options must have the same shape as the question's own options (number with
    the same unit pattern; or the same number of ';'-separated parts, capitalisation, final period and length class)."""
    t = t.strip()
    if NUM.fullmatch(t): return ('num', re.sub(r'[\d,.]+', '0', t))
    if len(t) > 60: return None
    w = len(t.split())
    return ('txt', t.count(';'), t[:1].isupper(), t.endswith('.'), 1 if w == 1 else 2 if w == 2 else 4 if w <= 4 else 8)


def draw(table, rng):
    x = rng.random()
    for n, p in table:
        x -= p
        if x < 0: return n
    return table[-1][0]


def fix_block(stem, blk, gold, rng, st, pool, qn):
    body = blk[:blk.rindex('\nAnswer: ')]
    cuts = [(x.start(), x.group(1)) for x in OPT.finditer(body)]
    letters = [c[1] for c in cuts]
    if letters != [chr(65 + i) for i in range(len(letters))] or not (2 <= len(letters) <= 10) or gold not in letters:
        st['unparsed'] += 1; return None
    texts = [body[cuts[i][0] + 3:(cuts[i + 1][0] if i + 1 < len(cuts) else len(body))].rstrip('\n') for i in range(len(cuts))]
    if any(REF.search(t) or LETREF.search(t) for t in texts): st['cross_reference'] += 1; return None
    if len(set(norm(t) for t in texts)) < len(texts) or any(not norm(t) for t in texts): st['duplicate_options'] += 1; return None
    if not KEEP_CONTEXT and CONTEXT.search(stem): st['absent_context'] += 1; return None
    g = letters.index(gold); wrong = [t for i, t in enumerate(texts) if i != g]; rng.shuffle(wrong)
    roman = bool(ROMAN_STEM.search(stem)) or any(ROMAN.search(t.strip()) for t in texts)
    sigs = [sig(t) for t in texts]
    short = not roman and all(sigs) and not POLAR.search(stem) and '\n' not in ''.join(texts)
    if len(texts) == 4 and not roman:
        n = draw(ADD if short and BORROW else CUT, rng)
        if n < 4: wrong = wrong[:n - 1]
        elif n > 4:
            have = {norm(t) for t in texts}; want = sigs[g]; cand = [x for x in pool[want] if qn - x[0] >= MINGAP]
            rng.shuffle(cand)
            for _, t in cand:
                if len(wrong) >= n - 1: break
                if norm(t) not in have and not any(norm(t) in h or h in norm(t) for h in have if len(h) > 3):
                    wrong.append(t); have.add(norm(t)); st['borrowed'] += 1
            rng.shuffle(wrong)
    if short:                                           # this question's own wrong options become donors for later questions
        for i, t in enumerate(texts):
            if i != g: pool[sigs[i]].append((qn, t.strip()))
    pos = rng.randrange(len(wrong) + 1); out = wrong[:pos] + [texts[g]] + wrong[pos:]
    st['questions'] += 1; st[f'key|{len(out)}|{chr(65 + pos)}'] += 1
    return '\n'.join(f'{chr(65 + i)}. {t}' for i, t in enumerate(out)) + f'\nAnswer: {chr(65 + pos)}'


def fix_doc(doc, rng, st, pool, qn):
    """The document with every question rebuilt, or None when any of its questions had to be dropped."""
    out, last = [], 0
    ms = list(BLOCK.finditer(doc))
    if len(ms) > 1 and not MULTI: st['multi_question'] += 1; return None      # several questions glued with "%%%"-style separators: dropped
    for m in ms:
        stem = doc[last:m.start()]; qn[0] += 1
        r = fix_block(stem, m.group(0), m.group(1), rng, st, pool, qn[0])
        if r is None: return None
        out += [stem, r]; last = m.end()
    if not out: st['no_question'] += 1; return None
    return ''.join(out) + doc[last:]


def work(job):
    src, dst, tokp, seed = job
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tokp); rng = random.Random(seed); st = collections.Counter()
    pool = collections.defaultdict(lambda: collections.deque(maxlen=POOL)); qn = [0]
    a = np.fromfile(src, dtype=np.uint16); z = np.flatnonzero(a == 0)
    docs = [a[z[i] + 1:(z[i + 1] if i + 1 < len(z) else len(a))].tolist() for i in range(len(z))]
    docs = [d for d in docs if d]; st['docs_in'] = len(docs); out = []
    for s in range(0, len(docs), 4096):
        texts = [x for x in (fix_doc(d, rng, st, pool, qn) for d in t.decode_batch(docs[s:s + 4096], skip_special_tokens=False)) if x]
        for e in t.encode_batch(texts, add_special_tokens=False): out.append(np.concatenate([[0], np.asarray(e.ids, dtype=np.uint32)]))
    st['docs'] = len(out)
    if out:
        arr = np.concatenate(out + [np.zeros(1, np.uint32)]); assert arr.max() < 65536
        arr.astype(np.uint16).tofile(dst + '.tmp'); os.replace(dst + '.tmp', dst); st['tokens'] = int(len(arr))
    return st


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src'); ap.add_argument('--out'); ap.add_argument('--tok'); ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0, help='number of source files (0 = all)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(f'{a.src}/*.u16'))[:a.limit or None]
    jobs = [(f, f'{a.out}/{os.path.basename(f)}', a.tok, 1912 + i) for i, f in enumerate(files)]
    tot = collections.Counter()
    with Pool(a.procs) as p:
        for i, st in enumerate(p.imap_unordered(work, jobs, chunksize=1)):
            tot.update(st)
            if (i + 1) % 200 == 0: print(f'MCQFIX {i + 1}/{len(jobs)} files, {tot["docs"]} docs', flush=True)
    by = collections.defaultdict(dict)
    for k, v in tot.items():
        if k.startswith('key|'): _, n, L = k.split('|'); by[int(n)][L] = v
    keys = {n: dict(questions=sum(c.values()), pct={L: round(100 * v / sum(c.values()), 2) for L, v in sorted(c.items())}) for n, c in sorted(by.items())}
    q = max(1, tot['questions'])
    rep = dict(src=a.src, files=len(jobs), **{k: v for k, v in sorted(tot.items()) if not k.startswith('key|')},
               options_pct={n: round(100 * d['questions'] / q, 2) for n, d in keys.items()}, keys=keys,
               key_letter_pct_overall={L: round(100 * sum(c.get(L, 0) for c in by.values()) / q, 2) for L in 'ABCDEFGHIJ'})
    json.dump(rep, open(f'{a.out}/_mcq_fix19.json', 'w'), indent=1); print('MCQFIX_DONE', json.dumps(rep), flush=True)
