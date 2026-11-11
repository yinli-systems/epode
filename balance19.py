"""Rebuild a multiple-choice reel so that the gold answer letter is uniform.

With BAL19_DROP_CONTEXT=1, questions that refer to a passage that is not there ("the poem mentioned") are dropped too.

The MMLU-style training domains were written by a language model, and their keys are far from uniform (fc_mmlu: A 15.5%,
B 49.4%, C 27.5%, D 7.7% over 60,000 items). The 7B's own letter choices at step 8000 follow the same distribution. This
tool decodes each document, shuffles the options of every question so that the gold letter is drawn uniformly, and
re-encodes it. Questions whose options refer to other options ("all of the above", "both A and C") are dropped, because
shuffling would break them. Nothing else in the document changes.

  python balance19.py --src /opt/data17/reels65/fc_mmlu --out /opt/data17/reels65b/fc_mmlu_bal --tok tok17/bpe65536_r1.json --procs 16
"""
import argparse, glob, os, random, re, sys, collections, json
from multiprocessing import Pool
import numpy as np

BLOCK = re.compile(r'(?s)(?:(?<=\n)|^)A\. .*?\nAnswer: ([A-J])(?=\n|$)')
OPT = re.compile(r'(?m)^([A-J])\. ')
REF = re.compile(r'(?i)\b(all|none|both|neither|any|either|two|each) of (the )?(above|these|them|the following|the options|the choices)\b|\b(the )?above\b|'
                 r'\b(options?|choices?|answers?|statements?) [A-J]\b|^(both|neither|either)\b.{0,40}\band\b|\bnone\b$')
CONTEXT = re.compile(r'(?i)\b(the|this|that) (poem|passage|text|article|post|author|speaker|writer|user|poster|narrator|excerpt|comment|thread|discussion|document|'
                     r'review|context|conversation|message|video|story|study) ?(mentioned|described|discussed|above|in question|provided)?\b|'
                     r'\b(mentioned|as described|as stated|as discussed|according to the (information|perspective|view|description)|the (perspective|information|details) provided)\b')
LETREF = re.compile(r'\b[A-J] (and|or|&) [A-J]\b|\b[A-J], [A-J](,| and| or)')


DROP_CONTEXT = os.environ.get('BAL19_DROP_CONTEXT', '0') == '1'      # drop questions about a passage that is not in the document


def shuffle_block(m, rng, st):
    blk, gold = m.group(0), m.group(1)
    body = blk[:blk.rindex('\nAnswer: ')]
    cuts = [(x.start(), x.group(1)) for x in OPT.finditer(body)]
    letters = [c[1] for c in cuts]
    if letters != [chr(65 + i) for i in range(len(letters))] or not (2 <= len(letters) <= 10) or gold not in letters:
        st['unparsed'] += 1; return None
    texts = [body[cuts[i][0] + 3:(cuts[i + 1][0] if i + 1 < len(cuts) else len(body))].rstrip('\n') for i in range(len(cuts))]
    if any(REF.search(t) or LETREF.search(t) for t in texts): st['cross_reference'] += 1; return None
    if len(set(t.strip().lower() for t in texts)) < len(texts): st['duplicate_options'] += 1; return None
    g = letters.index(gold); rest = [i for i in range(len(texts)) if i != g]; rng.shuffle(rest)
    pos = rng.randrange(len(texts)); order = rest[:pos] + [g] + rest[pos:]
    st['questions'] += 1; st['gold_' + chr(65 + pos)] += 1; st['opts_%d' % len(texts)] += 1
    return '\n'.join(f'{chr(65 + i)}. {texts[j]}' for i, j in enumerate(order)) + f'\nAnswer: {chr(65 + pos)}'


def balance(doc, rng, st):
    """Returns the document with every question's options shuffled, or None when any question had to be dropped."""
    bad = []
    def rep(m):
        if DROP_CONTEXT and CONTEXT.search(doc[:m.start()].rsplit('\n\n', 1)[-1]): st['absent_context'] += 1; bad.append(1); return m.group(0)
        r = shuffle_block(m, rng, st)
        if r is None: bad.append(1); return m.group(0)
        return r
    out, n = BLOCK.subn(rep, doc)
    if not n: st['no_question'] += 1; return None
    return None if bad else out


def work(job):
    src, dst, tokp, seed = job
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tokp); rng = random.Random(seed); st = collections.Counter()
    a = np.fromfile(src, dtype=np.uint16); z = np.flatnonzero(a == 0)
    docs = [a[z[i] + 1:(z[i + 1] if i + 1 < len(z) else len(a))].tolist() for i in range(len(z))]
    docs = [d for d in docs if d]; st['docs_in'] = len(docs); out = []
    for s in range(0, len(docs), 4096):
        texts = [x for x in (balance(d, rng, st) for d in t.decode_batch(docs[s:s + 4096], skip_special_tokens=False)) if x]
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
    jobs = [(f, f'{a.out}/{os.path.basename(f)}', a.tok, 1900 + i) for i, f in enumerate(files)]
    tot = collections.Counter()
    with Pool(a.procs) as p:
        for i, st in enumerate(p.imap_unordered(work, jobs, chunksize=1)):
            tot.update(st)
            if (i + 1) % 200 == 0: print(f'BAL19 {i + 1}/{len(jobs)} files, {tot["docs"]} docs', flush=True)
    q = max(1, tot['questions'])
    rep = dict(src=a.src, files=len(jobs), **{k: v for k, v in sorted(tot.items()) if not k.startswith(('gold_', 'opts_'))},
               gold_pct={k[5:]: round(100 * v / q, 2) for k, v in sorted(tot.items()) if k.startswith('gold_')},
               options={k[5:]: v for k, v in sorted(tot.items()) if k.startswith('opts_')})
    json.dump(rep, open(f'{a.out}/_balance19.json', 'w'), indent=1); print('BAL19_DONE', json.dumps(rep), flush=True)
