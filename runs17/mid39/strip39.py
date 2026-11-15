"""strip39: spec_unconditionalalgorithmic_m39b -> _m39c (2026-11-16).  Readers found wrong claims in 5/20 SOLUTION
EXPLANATIONS (merge conditions, worked XOR sets, complexity "passes the limits"), while the programs reproduce every
worked example.  The docstring is cut before the solution explanation (first heading such as "Solution Explanation",
"Explanation of ...", "How the code works", "Complexit...", "Approach", "Key observation", "DP ...", or a plain
"Explanation" heading after the last Output / Sample Output heading); <Question>/<Solution> tags and markdown '#' heading
markers removed.  The statement (with its examples) + the verified program remain.  Docs whose remaining statement is
< 200 chars or has no Input/Output section are dropped.
usage: strip39.py"""
import sys, re, collections
sys.path.insert(0, '/opt/t18/weak')
from decon36 import TOK
from math36 import docs
from m39lib import finalize
HEAD = re.compile(r'(?m)^[ \t]*(?:#+[ \t]*)?(?:<\w+>[ \t]*)?([A-Z][^\n]{0,60}?)[ \t]*:?[ \t]*$')
SOL = re.compile(r'(?i)^(solution\b|explanation (of|\()|how (the code|it) works|complexit|approach|key observation|dp |algorithm|idea|reasoning|proof|correctness)')
OUTH = re.compile(r'(?i)^(sample )?output\b|^examples?\b')
def cut(p):
    hs = [(m.start(), m.group(1).strip()) for m in HEAD.finditer(p)]
    last_out = max([s for s, h in hs if OUTH.match(h)], default=-1)
    for s, h in hs:
        if SOL.match(h) or (re.match(r'(?i)^explanation\s*$', h) and s > last_out): return p[:s].rstrip()
    return p.rstrip()
def main():
    C = collections.Counter(); out = []
    for w in (0, 1):
        for d in docs(f'/workspace/kf_data39/out/w{w}/spec_unconditionalalgorithmic_m39b/part_0000.u16'):
            t = TOK.decode(d.tolist()); C['in'] += 1
            m = re.match(r'(?s)r"""\n(.*?)\n"""\n\n(.*)$', t)
            if not m: C['bad_layout'] += 1; continue
            p, code = m.group(1), m.group(2)
            q = cut(p); q = re.sub(r'</?\w+>', '', q); q = re.sub(r'(?m)^[ \t]*#+[ \t]*', '', q); q = re.sub(r'\n{3,}', '\n\n', q).strip()
            if len(q) < 200 or not re.search(r'(?i)\binput\b', q) or not re.search(r'(?i)\boutput\b', q): C['short_or_no_io'] += 1; continue
            C['cut_chars'] += len(p) - len(q); out.append({'text': f'r"""\n{q}\n"""\n\n{code}', 'qs': []})
    C['out'] = len(out); print('STRIP39', dict(C), flush=True)
    finalize('spec_unconditionalalgorithmic_m39c', out)
if __name__ == '__main__':
    main(); print('STRIP39_DONE', flush=True)
