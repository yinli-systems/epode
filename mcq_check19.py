"""Independent check of a mcq_fix19.py output against its source (own parser, decoded text):
  1 every output question exists in the source (same question text) and its key points at the SAME answer text
  2 the original options that remain are unchanged; options that were added are not options of that source question
  3 no duplicate options, letters run A.. without gaps, the key letter exists
  4 key letters are uniform for every number of options (chi-square p-value), and E-J really occur as keys
  5 nothing but the option block changed (text before / after it is identical)
usage: mcq_check19.py --src DIR --out DIR --tok TOK [--files 12] [--procs 12]"""
import argparse, collections, glob, json, math, os, random, re
from multiprocessing import Pool
import numpy as np
Q = re.compile(r'(?s)(.*?)((?:^|(?<=\n))A\. .*?)\nAnswer: ([A-J])(\n|$)')
def parse(doc):
    out, pos = [], 0
    for m in Q.finditer(doc):
        lines = m.group(2).split('\n'); opts = []
        for l in lines:
            mm = re.match(r'([A-J])\. (.*)', l)
            if mm and mm.group(1) == chr(65 + len(opts)): opts.append(mm.group(2))
            elif opts: opts[-1] += '\n' + l
        out.append((m.group(1), [o.strip() for o in opts], m.group(3))); pos = m.end()      # the source sometimes has a blank line before "Answer:"
    return out, doc[pos:]
def docs_of(path, t):
    a = np.fromfile(path, dtype=np.uint16); z = np.flatnonzero(a == 0)
    ids = [a[z[i] + 1:(z[i + 1] if i + 1 < len(z) else len(a))].tolist() for i in range(len(z))]; ids = [d for d in ids if d]
    out = []
    for s in range(0, len(ids), 4096): out += t.decode_batch(ids[s:s + 4096], skip_special_tokens=False)
    return out
def work(job):
    src, dst, tokp = job
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tokp); st = collections.Counter(); bad = []
    S = collections.defaultdict(list)
    for d in docs_of(src, t):
        qs, tail = parse(d)
        for stem, opts, key in qs: S[stem].append((opts, opts[ord(key) - 65] if ord(key) - 65 < len(opts) else None, tail if len(qs) == 1 else None))
    for d in docs_of(dst, t):
        qs, tail = parse(d); st['docs'] += 1
        if not qs: st['E_no_question'] += 1; continue
        for stem, opts, key in qs:
            st['questions'] += 1; k = ord(key) - 65
            if k >= len(opts): st['E_key_out_of_range'] += 1; continue
            if len({o.strip().lower() for o in opts}) < len(opts): st['E_duplicate_option'] += 1
            cands = S.get(stem)
            if not cands: st['E_question_not_in_source'] += 1; bad.append(stem[-120:]); continue
            ok = [c for c in cands if c[1] == opts[k]]
            if not ok: st['E_key_text_changed'] += 1; bad.append(stem[-120:] + ' || ' + opts[k][:60]); continue
            so = max(ok, key=lambda c: len(set(c[0]) & set(opts)))
            kept = [o for o in opts if o in so[0]]; added = [o for o in opts if o not in so[0]]
            st['options_kept'] += len(kept); st['options_added'] += len(added); st['options_removed'] += len(so[0]) - len(kept)
            if len(opts) <= len(so[0]) and added: st['E_unknown_option'] += 1
            if len(qs) == 1 and so[2] is not None and so[2] != tail: st['E_tail_changed'] += 1
            st[f'key|{len(opts)}|{key}'] += 1
    return st, bad[:5]
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src'); ap.add_argument('--out'); ap.add_argument('--tok'); ap.add_argument('--files', type=int, default=12); ap.add_argument('--procs', type=int, default=12)
    a = ap.parse_args(); fs = sorted(glob.glob(f'{a.out}/*.u16')); random.seed(7); pick = random.sample(fs, min(a.files, len(fs)))
    tot = collections.Counter(); bad = []
    with Pool(a.procs) as p:
        for st, b in p.imap_unordered(work, [(f'{a.src}/{os.path.basename(f)}', f, a.tok) for f in pick]): tot.update(st); bad += b
    by = collections.defaultdict(dict)
    for k, v in tot.items():
        if k.startswith('key|'): _, n, L = k.split('|'); by[int(n)][L] = v
    def pval(c, n):
        tot_ = sum(c.values()); e = tot_ / n; chi = sum((c.get(chr(65 + i), 0) - e) ** 2 / e for i in range(n)); df = n - 1
        z = ((chi / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df)) if df else 0          # Wilson-Hilferty
        return round(0.5 * math.erfc(z / math.sqrt(2)), 4)
    rep = dict(files=len(pick), **{k: v for k, v in sorted(tot.items()) if not k.startswith('key|')},
               errors=sum(v for k, v in tot.items() if k.startswith('E_')),
               keys={n: dict(questions=sum(c.values()), pct={L: round(100 * v / sum(c.values()), 2) for L, v in sorted(c.items())}, uniform_p=pval(c, n)) for n, c in sorted(by.items())}, examples_of_errors=bad[:8])
    print('MCQCHECK', json.dumps(rep, ensure_ascii=False))
