"""Uniform answer keys for benchmark-format multiple-choice reels whose answers come with a worked explanation.

mcq_fix19.py only reads "A. ...\nAnswer: X". The MedMCQA and AQuA format sets also hold the chain-of-thought layout
    A. ...\nB. ...\nAnswer: Let's think step by step. <explanation> So the answer is (X).
and many documents chain several questions. mcq_fix19 dropped all of those (MedMCQA 25.0K -> 8.4K documents, AQuA
26.5K -> 7.5K). This tool reads both layouts, question by question:
  * options are shuffled so that the key's position is uniform; the number of options is kept (it is the benchmark's)
  * in an explanation, explicit letter references are rewritten to the new letters: "So the answer is (E)",
    "Answer : D", "Ans. A", "option B", "solution is D", "AnswerD" and "111Answer is A" (glued), "(C)". A question is dropped when its explanation refers to an option in a way
    this cannot rewrite safely ("A and B", "C is incorrect", "the last option", "B)"), or when an explicit answer
    reference disagrees with the final answer
  * options that depend on their position ("all of the above", "both A and C") or are duplicated drop the question;
    "none of these" / "all of these" do not depend on position and are kept
  * a dropped question is cut out of its document (its stem, options and answer); the other questions stay
usage: mcq_fix20.py --src DIR --out DIR --tok TOK [--seed N]"""
import argparse, collections, glob, json, os, random, re
import numpy as np

QRE = re.compile(r'(?m)^A\. [^\n]*(?:\n[B-J]\. [^\n]*)+\nAnswer: ')
OPT = re.compile(r'(?m)^([A-J])\. ([^\n]*)$')
FINAL = re.compile(r"So the answer is \(([A-J])\)\.")
POSREF = re.compile(r'(?i)\b(?:all|none|both|neither|either|each) of (?:the )?(?:above|below|following|options|choices)\b|\b(?:the )?(?:above|below)\b'
                    r'|\b(?:options?|choices?|answers?|statements?) [A-J]\b') 
LETREF = re.compile(r'\b[A-J] (?:and|or|&) [A-J]\b|\b[A-J], [A-J](?:,| and| or)|\bonly [A-J]\b')
# explicit references inside an explanation (rewritten): a keyword then the letter, or the letter in brackets
REFX = re.compile(r"((?i:(?<![A-Za-z])(?:the\s+)?(?:correct\s+|right\s+)?(?:answer|ans|option|opt|choice|solution|alternative)s?)\s*(?:(?i:is|would be|should be|=)\s*)?[:.\-]?\s*)(\(?)([A-J])(\)?)(?![A-Za-z0-9])")
BRK = re.compile(r'(?<![A-Za-z0-9])\(([A-J])\)')
AMB = re.compile(r'\b[A-J]\s*(?:and|or|&|,)\s*[A-J]\b(?![A-Za-z])|\b[A-J]\s+(?i:is|are|was)\s+(?i:correct|incorrect|wrong|right|true|false|the answer|not)\b'
                 r'|(?i:\b(?:first|second|third|fourth|fifth|last)\s+(?:option|choice|alternative)\b)|(?<![A-Za-z0-9(])[A-J]\)'
                 r'|(?i:\b(?:is|=|was|be|are)\s*)\(?[A-J]\)?(?=[\s.,;:!]|$)')      # "... is D" with an unknown keyword: cannot be told from a variable
norm = lambda s: re.sub(r'\W+', ' ', s.lower()).strip()


def parse(doc):
    """[(start, opts_start, end, letters, texts, kind, gold, expl_span)] for every question in the document."""
    out = []
    ms = list(QRE.finditer(doc))
    for k, m in enumerate(ms):
        nxt = ms[k + 1].start() if k + 1 < len(ms) else len(doc)
        block = doc[m.start():m.end() - len('\nAnswer: ')]
        opts = OPT.findall(block); letters = [L for L, _ in opts]
        if letters != [chr(65 + i) for i in range(len(letters))] or not (2 <= len(letters) <= 10): out.append(None); continue
        rest = doc[m.end():nxt]
        d = re.match(r'([A-J])(?=\n|$)', rest)
        if d: out.append((m.start(), m.end(), m.end() + 1, letters, [t for _, t in opts], 'direct', d.group(1), None)); continue
        if rest.startswith("Let's think step by step."):
            f = FINAL.search(rest)
            if f: out.append((m.start(), m.end(), m.end() + f.end(), letters, [t for _, t in opts], 'cot', f.group(1), (m.end(), m.end() + f.end()))); continue
        out.append(None)
    return ms, out


def fix_question(q, rng, st, doc):
    _, ans_start, end, letters, texts, kind, gold, span = q
    if any(not t.strip() or POSREF.search(t) or LETREF.search(t) for t in texts): st['position_dependent_option'] += 1; return None
    if len({norm(t) for t in texts}) < len(texts): st['duplicate_options'] += 1; return None
    g = letters.index(gold)
    expl = doc[span[0]:span[1]] if span else ''
    if kind == 'cot':
        refs = [(m.group(3), m.start(3)) for m in REFX.finditer(expl)] + [(m.group(1), m.start(1)) for m in BRK.finditer(expl)]
        masked = REFX.sub(lambda m: m.group(1) + m.group(2) + '#' + m.group(4), expl); masked = BRK.sub('(#)', masked)
        if AMB.search(masked): st['ambiguous_explanation'] += 1; return None
        if any(L not in letters for L, _ in refs): st['reference_out_of_range'] += 1; return None
        ans_refs = [m.group(3) for m in REFX.finditer(expl) if re.search(r'(?i)answer|ans', m.group(1))] + [m.group(1) for m in BRK.finditer(expl)]
        if any(L != gold for L in ans_refs): st['explanation_disagrees'] += 1; return None
    n = len(texts); others = [i for i in range(n) if i != g]; rng.shuffle(others)
    pos = rng.randrange(n); order = others[:pos] + [g] + others[pos:]          # order[new_position] = old index
    newletter = {letters[old]: chr(65 + new) for new, old in enumerate(order)}
    opts = '\n'.join(f'{chr(65 + i)}. {texts[j]}' for i, j in enumerate(order))
    if kind == 'direct':
        ans = newletter[gold]
    else:
        pos_ = {m.start(3) for m in REFX.finditer(expl)} | {m.start(1) for m in BRK.finditer(expl)}      # one pass: a letter is rewritten once
        ans = ''.join(newletter[c] if i in pos_ else c for i, c in enumerate(expl))
    st['questions'] += 1; st[f'key|{n}|{chr(65 + pos)}'] += 1; st[kind] += 1
    return opts + '\nAnswer: ' + ans


def fix_doc(doc, rng, st):
    ms, qs = parse(doc)
    if not ms: st['no_question'] += 1; return None
    out, cur, kept = [], 0, 0
    for m, q in zip(ms, qs):
        seg_start = cur
        if q is None: st['unparsed'] += 1; cur = m.end(); out.append(None); continue
        r = fix_question(q, rng, st, doc)
        stem = doc[seg_start:q[0]]
        if r is None: out.append(None)
        else: out.append(stem + r); kept += 1
        cur = q[2]
    # a dropped question takes its own stem with it; text after the last answer is kept only if it holds no options
    tail = doc[cur:]
    if OPT.search(tail): tail = ''
    if not kept: return None
    text = ''.join(x for x in out if x) + tail
    return text.lstrip('\n')


def work(job):
    src, dst, tokp, seed = job
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tokp); rng = random.Random(seed); st = collections.Counter()
    a = np.fromfile(src, dtype=np.uint16); z = np.flatnonzero(a == 0)
    docs = [a[z[i] + 1:(z[i + 1] if i + 1 < len(z) else len(a))].tolist() for i in range(len(z))]; docs = [d for d in docs if d]
    st['docs_in'] = len(docs); out = []
    for s in range(0, len(docs), 4096):
        texts = [x for x in (fix_doc(d, rng, st) for d in t.decode_batch(docs[s:s + 4096], skip_special_tokens=False)) if x]
        for e in t.encode_batch(texts, add_special_tokens=False): out.append(np.concatenate([[0], np.asarray(e.ids, dtype=np.uint32)]))
    st['docs'] = len(out)
    if out:
        arr = np.concatenate(out + [np.zeros(1, np.uint32)]); assert arr.max() < 65536
        arr.astype(np.uint16).tofile(dst + '.tmp'); os.replace(dst + '.tmp', dst); st['tokens'] = int(len(arr))
    return st


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src'); ap.add_argument('--out'); ap.add_argument('--tok')
    ap.add_argument('--seed', type=int, default=2020, help='another seed gives another shuffle of the same questions (fmt_versions22.sh)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); tot = collections.Counter()
    for i, f in enumerate(sorted(glob.glob(f'{a.src}/*.u16'))): tot.update(work((f, f'{a.out}/{os.path.basename(f)}', a.tok, a.seed + i)))
    by = collections.defaultdict(dict)
    for k, v in tot.items():
        if k.startswith('key|'): _, n, L = k.split('|'); by[int(n)][L] = v
    rep = dict(src=a.src, **{k: v for k, v in sorted(tot.items()) if not k.startswith('key|')},
               keys={n: dict(questions=sum(c.values()), pct={L: round(100 * v / sum(c.values()), 2) for L, v in sorted(c.items())}) for n, c in sorted(by.items())})
    json.dump(rep, open(f'{a.out}/_mcq_fix20.json', 'w'), indent=1); print('MCQFIX20_DONE', json.dumps(rep), flush=True)
