"""Answer-letter and yes/no bias audit of every training domain of a mix (decoded text, a spread sample of each domain).
For each domain: how many multiple-choice answers it holds per 1M tokens, the gold-letter distribution overall and per number
of options, which answer formats occur, and the yes/no (true/false) balance of short answers.
usage: bias_audit19.py --reels /opt/data17/reels65 --mix-env mix7b65.env --tok tok17/bpe65536_r1.json --out audit.json [--procs 48]"""
import argparse, collections, glob, json, os, re
from multiprocessing import Pool
import numpy as np
C = collections.Counter
BLOCK = re.compile(r'(?s)(?:(?<=\n)|^)A[.)] .*?\n(?:Answer|Correct answer|The answer is)[: ]+\(?([A-J])\)?(?=[\s.,)]|$)')
OPT = re.compile(r'(?m)^([A-J])[.)] ')
PAREN = re.compile(r'(?s)\(A\) .*?(?:[Aa]nswer(?: is)?[: ]+|answer is )\(?([A-J])\)?(?=[\s.,)]|$)')
POPT = re.compile(r'\(([A-J])\) ')
ANY = re.compile(r'(?:[Aa]nswer(?: is)?:? ?|答案[:：是为]? ?)\(?([A-J])\)?(?=[\s.,)。，]|$)')
YN = re.compile(r'(?i)(?:answer(?: is)?:? ?|答案[:：是为]? ?)(yes|no|true|false|是|否|对|错|正确|错误)(?=[\s.,。，]|$)')

def work(job):
    dom, path, tokp, cap = job
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tokp); a = np.fromfile(path, dtype=np.uint16, count=cap); z = np.flatnonzero(a == 0)
    docs = [a[z[i] + 1:z[i + 1]].tolist() for i in range(len(z) - 1)]; docs = [d for d in docs if d]
    st = C(tokens=int(len(a)), docs=len(docs))
    for s in range(0, len(docs), 4096):
        for x in t.decode_batch(docs[s:s + 4096], skip_special_tokens=False):
            for m in BLOCK.finditer(x):
                n = len(set(OPT.findall(m.group(0)))); st[f'dot|{n}|{m.group(1)}'] += 1
            for m in PAREN.finditer(x):
                n = len(set(POPT.findall(m.group(0)))); st[f'paren|{n}|{m.group(1)}'] += 1
            for m in ANY.finditer(x): st['any|' + m.group(1)] += 1
            for m in YN.finditer(x): st['yn|' + m.group(1).lower()] += 1
    return dom, st

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--reels'); ap.add_argument('--mix-env'); ap.add_argument('--tok'); ap.add_argument('--out')
    ap.add_argument('--procs', type=int, default=48); ap.add_argument('--files', type=int, default=8); ap.add_argument('--cap', type=int, default=12_000_000)
    ap.add_argument('--domains', default='')
    a = ap.parse_args()
    doms = a.domains.split(',') if a.domains else sorted({kv.split('=')[0] for l in open(a.mix_env) if l.startswith('KF_') for kv in l.split('"')[1].split(',')})
    jobs = []
    for d in doms:
        fs = sorted(glob.glob(f'{a.reels}/{d}/*.u16'))
        if not fs: print('missing', d); continue
        pick = [fs[i] for i in sorted({round(k * (len(fs) - 1) / max(1, a.files - 1)) for k in range(a.files)})]
        jobs += [(d, f, a.tok, a.cap) for f in pick]
    tot = collections.defaultdict(C)
    with Pool(a.procs) as p:
        for d, st in p.imap_unordered(work, jobs, chunksize=1): tot[d].update(st)
    rep = {}
    for d in doms:
        st = tot.get(d)
        if not st: continue
        r = dict(tokens=st['tokens'], docs=st['docs'])
        for kind in ('dot', 'paren'):
            by = collections.defaultdict(C)
            for k, v in st.items():
                if k.startswith(kind + '|'): _, n, L = k.split('|'); by[int(n)][L] += v
            if by:
                r[kind] = {n: dict(total=sum(c.values()), pct={L: round(100 * v / sum(c.values()), 1) for L, v in sorted(c.items())}) for n, c in sorted(by.items()) if sum(c.values()) >= 20}
        anyc = C({k[4:]: v for k, v in st.items() if k.startswith('any|')}); yn = C({k[3:]: v for k, v in st.items() if k.startswith('yn|')})
        if anyc: r['any_letter'] = dict(total=sum(anyc.values()), per_1M_tokens=round(1e6 * sum(anyc.values()) / st['tokens'], 1), pct={L: round(100 * v / sum(anyc.values()), 1) for L, v in sorted(anyc.items())})
        if yn: r['yes_no'] = dict(total=sum(yn.values()), per_1M_tokens=round(1e6 * sum(yn.values()) / st['tokens'], 1), pct={L: round(100 * v / sum(yn.values()), 1) for L, v in yn.most_common()})
        rep[d] = r
    json.dump(rep, open(a.out, 'w'), indent=1, ensure_ascii=False)
    for d, r in rep.items():
        al = r.get('any_letter'); yn = r.get('yes_no')
        if (al and al['per_1M_tokens'] >= 5) or (yn and yn['per_1M_tokens'] >= 5):
            print(d.ljust(18), 'letters/1M', str(al and al['per_1M_tokens']).rjust(8), json.dumps(al and al['pct']), '| yn/1M', yn and yn['per_1M_tokens'], json.dumps(yn and yn['pct'], ensure_ascii=False))
    print('AUDIT_DONE', len(rep), 'domains')
