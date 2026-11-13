#!/usr/bin/env python3
"""Lettered training questions in the MMLU-Pro distribution (2026-11-13).

Finding: leaderboard_mmlu_pro shows "{question}\\nA. ...\\nJ. ...\\nAnswer:" (no "Question:" prefix) and 83% of its 12,032
test questions have ten options. The training set called b17_mmlupro_style holds reading-comprehension questions with
6-8 options, and the only ten-option set (b18_mcq10) carries a "Question:" prefix. Keys I and J were almost never
trained; at step 16,500 the model is right on 3% of the questions whose key is J.

This tool reads human-written multiple-choice TRAIN questions that are already cleaned (the <set>_c reels) and, question
by question inside its document:
  * pads the options with wrong options of OTHER questions of the same set up to a target number drawn from the MMLU-Pro
    distribution of option counts. A borrowed option must look like the question's own options: of 150 random candidates
    the ones with the highest character-trigram overlap with any of its options are taken (a first version borrowed at
    random and put "He was a local reporter." into a question about electrolytes: such options are eliminated at a
    glance and train nothing). A second and third version borrowed from questions on the same subject; three readers
    then found a second defensible answer in 11 of 26 medical questions (worst for "which is NOT ..." stems, where
    every borrowed option is also "not"), spelling variants and the same number written twice. So this version puts
    correctness first: options are borrowed at random from the same human-written set, a question with a negated stem is
    left as it is, and a candidate is refused when it is a spelling variant of any option, has the same numbers, or
    shares half of its words (or more than 0.35 of its character trigrams) with the correct option. The borrowed options
    are therefore often easy to discard: this set trains the layout and the use of all ten letters, not fine
    discrimination. Model-written question sets are not padded (7 of 13 sampled questions of one were unsound)
  * shuffles all options; the key is uniform over the letters of that question
  * drops the "Question: " prefix of the stem, so the layout is the benchmark's
Questions whose options refer to positions ("all of the above", "both A and B") and questions answered with an
explanation are left as they are. Borrowed options are wrong for the question only with high probability, not by
proof: the builder's sample audit measures how often one is accidentally right.
usage: mcq_pad22.py --src DIR --out DIR --tok TOK [--seed N] [--max-tokens N]"""
import argparse, collections, glob, json, os, random, re
import numpy as np

L10 = 'ABCDEFGHIJ'
OPTL = re.compile(r'^([A-J])\. (.*)$')
ANS = re.compile(r'Answer: ([A-J])\s*')
POSREF = re.compile(r'(?i)\b(?:all|none|both|neither|either|each|any|two|three) of (?:the |these |those )?(?:above|below|following|options|choices|answers|them|these)\b|\b(?:above|below)\b'
                    r'|\b(?:options?|choices?|answers?|statements?) [A-J]\b|\b[A-J] (?:and|or|&) [A-J]\b|\bonly [A-J]\b|\b[IVX]+ (?:and|or) [IVX]+\b|\b[IVX]+ only\b')
COUNTS = [(10, .83), (9, .04), (8, .03), (7, .03), (6, .02), (5, .02), (4, .03)]      # option counts of the MMLU-Pro test set, rounded
norm = lambda s: re.sub(r'\W+', ' ', s.lower()).strip()


def tri(s):
    s = ' ' + norm(s) + ' '; return frozenset(s[i:i + 3] for i in range(len(s) - 2))


def jac(a, b):
    return len(a & b) / (len(a | b) or 1)


STOP = set('which what when where does that this with from have were they their there about would could should following these those than then them into most more some many much also been being because between other such only very each both after before during under over statement statements correct true false best describes example called known used likely least except question answer'.split())


def words(s):
    return frozenset(w for w in re.findall(r'[a-z]{4,}', s.lower()) if w not in STOP)


NEG = re.compile(r"(?i)\b(not|except|false|incorrect|untrue|wrong|least|never|no longer|cannot|isn't|aren't|doesn't|don't|exception)\b")
NUM = re.compile(r'\d+(?:[.,/]\d+)*')


def nums(s):
    return tuple(x.replace(',', '').rstrip('0').rstrip('.') if '.' in x else x.replace(',', '') for x in NUM.findall(s))


def shape(o):
    """Coarse type of an option, so that borrowed options look like the question's own."""
    o = o.strip()
    if re.fullmatch(r'\d+\s*:\s*\d+(\s*:\s*\d+)?', o): return 'ratio'
    if '%' in o and NUM.search(o): return 'pct'
    if re.match(r'(rs\.?|\$|€|£)\s*\d', o.lower()): return 'money'
    if re.fullmatch(r'[-+]?\d[\d,]*(\.\d+)?(/\d+)?', o): return 'num'
    if NUM.search(o) and len(o) <= 25: return 'numtext'
    return 'text'


def clash(c, tc, opts, key):
    """True when candidate c could be read as the same answer as an option of the question: same text, a spelling
    variant, the same numbers, one contained in the other, or a high trigram overlap with the correct option."""
    import difflib
    nc = norm(c); wc = set(nc.split()); kc = nums(c)
    for n, o in enumerate(opts):
        no = norm(o)
        if nc == no or (kc and kc == nums(o)): return True
        if difflib.SequenceMatcher(None, nc, no).ratio() > (0.6 if n == key else 0.82): return True
        wo = set(no.split())
        if n == key and wc and wo and (wc <= wo or wo <= wc or len(wc & wo) / min(len(wc), len(wo)) >= 0.5 or jac(tc, tri(o)) > 0.35): return True
    return False


class Pool(list):
    def __init__(self, items, index, df):
        super().__init__(items); self.index, self.df = index, df


def blocks(lines):
    """(start line of the options, end line (the Answer line), options, key index) for every plain lettered question."""
    i = 0
    while i < len(lines):
        if lines[i].startswith('A. '):
            j = i; opts = []
            while j < len(lines) and len(opts) < 10:
                m = OPTL.match(lines[j])
                if not m or m.group(1) != L10[len(opts)]: break
                opts.append(m.group(2).strip()); j += 1
            m = ANS.fullmatch(lines[j]) if j < len(lines) else None
            if m and len(opts) >= 2 and L10.index(m.group(1)) < len(opts):
                yield i, j, opts, L10.index(m.group(1)); i = j + 1; continue
        i += 1


def pad_doc(doc, pool, rng, st):
    lines = doc.split('\n'); out = []; cur = 0
    for i, j, opts, key in blocks(lines):
        stem = lines[cur:i]
        for s in range(len(stem) - 1, -1, -1):                    # the stem's own "Question: " line (the nearest one above)
            if stem[s].startswith('Question: '): stem[s] = stem[s][len('Question: '):]; break
            if not stem[s].strip(): break
        out += stem; cur = j + 1; st['questions'] += 1
        nset = {norm(o) for o in opts}
        if any(POSREF.search(o) for o in opts) or len(nset) < len(opts) or any(len(o) > 300 or not o for o in opts):
            out += lines[i:j + 1]; st['left_as_is'] += 1; st[f'key|{len(opts)}|{L10[key]}'] += 1; continue
        r = rng.random(); acc = 0.0; want = 10
        for n, p in COUNTS:
            acc += p
            if r < acc: want = n; break
        mean = sum(len(o) for o in opts) / len(opts); extra = []; need = want - len(opts); tries = 0
        qline = next((x for x in reversed(stem) if x.strip()), '')     # the question itself: the last line before the options (a passage above it is not searched)
        if NEG.search(qline[-400:]):                              # "which is NOT ...": any borrowed option would also be "not", so the key would stop being unique
            out += lines[i:j + 1]; st['left_negated'] += 1; st[f'key|{len(opts)}|{L10[key]}'] += 1; continue
        sg = shape(opts[key])
        while len(extra) < need and tries < 900:
            tries += 1; c, tc, _ = pool[rng.randrange(len(pool))]
            if sg != 'text' and tries < 700 and shape(c) != sg: continue          # a ratio among ratios, a sum of money among sums of money
            if sg == 'text' and shape(c) != 'text' and tries < 700: continue
            if not (0.4 * mean <= len(c) <= 2.5 * mean + 8) or clash(c, tc, opts + extra, key): continue
            extra.append(c)
        gold = opts[key]; allo = opts + extra; rng.shuffle(allo); k = allo.index(gold)
        out += [f'{L10[x]}. {o}' for x, o in enumerate(allo)] + [f'Answer: {L10[k]}']
        st['padded'] += bool(extra); st[f'key|{len(allo)}|{L10[k]}'] += 1
    out += lines[cur:]
    return '\n'.join(out)


def work(src, dst, tokp, seed, max_tokens):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tokp); rng = random.Random(seed); st = collections.Counter()
    a = np.fromfile(src, dtype=np.uint16, count=max_tokens if max_tokens else -1); z = np.flatnonzero(a == 0)
    docs = [a[z[i] + 1:z[i + 1]].tolist() for i in range(len(z) - 1)]; docs = [d for d in docs if d]
    texts = [x for s in range(0, len(docs), 4096) for x in t.decode_batch(docs[s:s + 4096], skip_special_tokens=False)]
    pool = []
    for x in texts:
        lines = x.split('\n'); cur = 0
        for i, j, opts, key in blocks(lines):
            w = words(' '.join(lines[cur:i][-3:]) + ' ' + opts[key]); cur = j + 1
            pool += [(o, w) for n, o in enumerate(opts) if n != key and 0 < len(o) <= 300 and not POSREF.search(o)]
    if len(pool) > 400000: pool = rng.sample(pool, 400000)
    df = collections.Counter(w for _, ws in pool for w in ws); index = collections.defaultdict(list)
    for n, (o, ws) in enumerate(pool):
        for w in ws:
            if 2 <= df[w] <= 4000: index[w].append(n)
    pool = Pool([(o, tri(o), ws) for o, ws in pool], index, df)
    st['docs_in'] = len(texts); st['pool'] = len(pool); out = []; keep = []
    if len(pool) < 2000: return st, keep
    for s in range(0, len(texts), 4096):
        new = [pad_doc(x, pool, rng, st) for x in texts[s:s + 4096]]
        if len(keep) < 200: keep += new[:200 - len(keep)]
        for e in t.encode_batch(new, add_special_tokens=False): out.append(np.concatenate([[0], np.asarray(e.ids, dtype=np.uint32)]))
    arr = np.concatenate(out + [np.zeros(1, np.uint32)]); assert arr.max() < 65536
    arr.astype(np.uint16).tofile(dst + '.tmp'); os.replace(dst + '.tmp', dst); st['docs'] = len(out); st['tokens'] = int(len(arr))
    return st, keep


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src'); ap.add_argument('--out'); ap.add_argument('--tok'); ap.add_argument('--seed', type=int, default=22)
    ap.add_argument('--max-tokens', type=int, default=0); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); tot = collections.Counter(); samples = []
    for i, f in enumerate(sorted(glob.glob(f'{a.src}/*.u16'))):
        st, keep = work(f, f'{a.out}/{os.path.basename(f)}', a.tok, a.seed + i, a.max_tokens); tot.update(st); samples += keep[:200 - len(samples)]
        if a.max_tokens and tot['tokens'] >= a.max_tokens: break
    by = collections.defaultdict(dict)
    for k, v in tot.items():
        if k.startswith('key|'): _, n, L = k.split('|'); by[int(n)][L] = v
    rep = dict(src=a.src, seed=a.seed, **{k: v for k, v in sorted(tot.items()) if not k.startswith('key|')},
               options={n: sum(c.values()) for n, c in sorted(by.items())}, ten_option_keys={L: v for L, v in sorted(by.get(10, {}).items())})
    json.dump(rep, open(f'{a.out}/_mcq_pad22.json', 'w'), indent=1)
    with open(f'{a.out}/_samples.jsonl', 'w') as f:
        for x in samples: f.write(json.dumps({'text': x}, ensure_ascii=False) + '\n')
    print('MCQPAD22_DONE', json.dumps(rep), flush=True)
