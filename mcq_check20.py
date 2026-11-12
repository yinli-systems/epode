"""Independent check of mcq_fix20.py output against its source (own parser; shares no code with the tool).
For every output question: the same stem exists in the source; the option texts are the same set; the key points at the
same option text; in a worked explanation, every "(X)" and every "answer/ans/option X" points at the same option text as in
the source; the final "(X)" equals the key. Keys must be uniform per number of options.
usage: mcq_check20.py --src DIR --out DIR --tok TOK"""
import argparse, collections, glob, json, math, os, re
import numpy as np
from tokenizers import Tokenizer
Q = re.compile(r'(?m)^A\. ')


def questions(doc):
    """Split a document into (stem, [options], answer_text) by the 'A. ' lines and the following 'Answer: ' line."""
    out = []; starts = [m.start() for m in Q.finditer(doc)]; prev = 0
    for k, s in enumerate(starts):
        nxt = starts[k + 1] if k + 1 < len(starts) else len(doc)
        seg = doc[s:nxt]; i = seg.find('\nAnswer: ')
        if i < 0: continue
        opts = []
        for line in seg[:i].split('\n'):
            m = re.match(r'([A-J])\. (.*)', line)
            if not m or m.group(1) != chr(65 + len(opts)): opts = None; break
            opts.append(m.group(2))
        if not opts: continue
        ans = seg[i + len('\nAnswer: '):]
        stem = doc[prev:s].strip().split('\n\n')[-1].strip()
        out.append((stem, opts, ans)); prev = s + i + len('\nAnswer: ')
    return out


def key_and_refs(opts, ans):
    if re.match(r'[A-J](\n|$)', ans): return ans[0], []
    f = re.search(r"So the answer is \(([A-J])\)\.", ans)
    if not f: return None, None
    body = ans[:f.end()]
    refs = re.findall(r'(?<![A-Za-z0-9])\(([A-J])\)', body) + re.findall(r'(?<![A-Za-z])(?i:answer|ans|option|opt|choice|solution|alternative)s?\s*(?:(?i:is|would be|should be|=)\s*)?[:.\-]?\s*\(?([A-J])(?![A-Za-z0-9])', body)
    return f.group(1), [opts[ord(r) - 65] if ord(r) - 65 < len(opts) else None for r in refs]


def docs_of(path, t):
    a = np.fromfile(path, dtype=np.uint16); z = np.flatnonzero(a == 0)
    ids = [a[z[i] + 1:(z[i + 1] if i + 1 < len(z) else len(a))].tolist() for i in range(len(z))]; ids = [d for d in ids if d]
    out = []
    for s in range(0, len(ids), 4096): out += t.decode_batch(ids[s:s + 4096], skip_special_tokens=False)
    return out


ap = argparse.ArgumentParser(); ap.add_argument('--src'); ap.add_argument('--out'); ap.add_argument('--tok'); a = ap.parse_args()
t = Tokenizer.from_file(a.tok); st = collections.Counter(); keys = collections.defaultdict(collections.Counter); bad = []
for f in sorted(glob.glob(a.out + '/*.u16')):
    S = collections.defaultdict(list)
    for d in docs_of(f'{a.src}/{os.path.basename(f)}', t):
        for stem, opts, ans in questions(d):
            k, refs = key_and_refs(opts, ans)
            if k and ord(k) - 65 < len(opts): S[stem].append((sorted(opts), opts[ord(k) - 65], sorted(r for r in refs if r) if refs is not None else None))
    for d in docs_of(f, t):
        for stem, opts, ans in questions(d):
            st['questions'] += 1; k, refs = key_and_refs(opts, ans)
            if not k or ord(k) - 65 >= len(opts): st['E_no_key'] += 1; bad.append(stem[-80:]); continue
            cands = S.get(stem)
            if not cands: st['E_stem_not_in_source'] += 1; bad.append(stem[-80:]); continue
            ok = [c for c in cands if c[0] == sorted(opts) and c[1] == opts[ord(k) - 65]]
            if not ok: st['E_key_or_options_changed'] += 1; bad.append(stem[-80:] + ' || ' + opts[ord(k) - 65][:40]); continue
            if refs and not any(c[2] == sorted(r for r in refs if r) for c in ok): st['E_explanation_refs_changed'] += 1; bad.append(stem[-80:]); continue
            if refs and any(r is None for r in refs): st['E_ref_out_of_range'] += 1; continue
            keys[len(opts)][k] += 1
def pval(c, n):
    tot = sum(c.values()); e = tot / n; chi = sum((c.get(chr(65 + i), 0) - e) ** 2 / e for i in range(n)); df = n - 1
    z = ((chi / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df)); return round(0.5 * math.erfc(z / math.sqrt(2)), 4)
print('MCQCHECK20', json.dumps(dict(**st, errors=sum(v for k, v in st.items() if k.startswith('E_')),
      keys={n: dict(questions=sum(c.values()), pct={L: round(100 * v / sum(c.values()), 1) for L, v in sorted(c.items())}, uniform_p=pval(c, n)) for n, c in sorted(keys.items())},
      examples=bad[:6]), ensure_ascii=False))
