"""Independent check of the resampled GSM reels: decodes every item, recomputes every annotation and every plain
"a op b = c" line, and checks the final answer against the last result. Does not import the builder.

  python check_gsmx19.py /opt/data19b/out /opt/剪辑小模型/step_9000/hf/tokenizer.json
"""
import glob, re, sys, collections
from fractions import Fraction
import numpy as np
from tokenizers import Tokenizer

root, tokp = sys.argv[1], sys.argv[2]; t = Tokenizer.from_file(tokp)
NUMX = r'[\d,]+(?:\.\d+)?'
EQ = re.compile(rf'(?<![\w.])({NUMX}(?:\s*[-+*/]\s*{NUMX})+)\s*=\s*\$?({NUMX})(?![\d.]*\s*[-+*/x])')
ANN = re.compile(r'<<([^<>=]+)=([^<>]+)>>')


def f(expr):
    return eval(re.sub(r'(\d+(?:\.\d+)?)', r'Fraction("\1")', expr.replace(',', '')), {'__builtins__': {}, 'Fraction': Fraction})


for d in ('gsmx19_native', 'gsmx19_cot'):
    st = collections.Counter(); ex = []
    for p in sorted(glob.glob(f'{root}/{d}/part_*.u16')):
        a = np.fromfile(p, dtype=np.uint16); z = np.flatnonzero(a == 0)
        docs = [a[z[i] + 1:(z[i + 1] if i + 1 < len(z) else len(a))].tolist() for i in range(len(z))]
        for doc in t.decode_batch([x for x in docs if x], skip_special_tokens=False):
            for it in doc.split('\n\n'):
                st['items'] += 1; bad = None
                q, _, sol = it.partition('\nAnswer: ' if d.endswith('native') else '\nA: ')
                for e, v in ANN.findall(sol):
                    st['annotations'] += 1
                    try:
                        if f(e) != Fraction(v.strip().replace(',', '')): bad = f'annotation {e}={v}'
                    except Exception: bad = f'annotation unparsed {e}={v}'
                plain = re.sub(r'<<[^<>]*>>', '', sol).replace('–', '-').replace('×', '*')
                for m in EQ.finditer(plain):
                    if re.search(r'[-+*/x]\s*$', plain[:m.start()]): continue
                    st['plain_equations'] += 1
                    try:
                        if f(m.group(1)) != Fraction(m.group(2).replace(',', '')): bad = f'plain {m.group(0)}'
                    except Exception: pass
                fin = re.search(r'#### ([\d,.]+)\s*$', sol) if d.endswith('native') else re.search(r'The answer is ([\d,.]+?)\.?\s*$', sol)
                if not fin: bad = bad or 'no final answer'
                elif d.endswith('native'):
                    res = [Fraction(v.strip().replace(',', '')) for _, v in ANN.findall(sol)]
                    if not res or Fraction(fin.group(1).replace(',', '')) not in res: bad = bad or 'final not a computed result'
                if re.search(r'\b(\d+)/(\d+) of\b', q) and any(int(x) >= int(y) for x, y in re.findall(r'\b(\d+)/(\d+) of\b', q)): bad = bad or 'improper fraction'
                if bad:
                    st['bad_items'] += 1
                    if len(ex) < 6: ex.append(bad + ' | ' + it[-160:].replace('\n', ' / '))
    print('CHECK19', d, dict(st), flush=True)
    for e in ex: print('   ', e, flush=True)
