"""Read-only placeholder-template scan of code reels (2026-11-15).  usage: scancode39.py <name> <glob> [<name> <glob> ...]
Per domain: a random sample of up to 5,000 decoded documents (evenly over the files), share containing
  placeholder_text   "Your code here" / "your code goes here" / TODO (upper case) / "Write your code" / "implement this" / "# ..."
  pass_only_body     a def whose body (after the docstring) is only pass or ...
  solution_layout    a line starting "Solution:"           md_fence   a ``` fence
Single process, no writes except stdout."""
import sys, re, ast, glob, random, json, numpy as np
from tokenizers import Tokenizer
TOK = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
PLACE = re.compile(r"(?im)your code here|your code goes here|(?-i:\bTODO\b)|write your code|implement this|^\s*#\s*\.\.\.\s*$")
DEF = re.compile(r'(?m)^([ \t]*)def \w+\(.*\)[^\n]*:\s*\n((?:\1[ \t]+.*\n?|\s*\n)+)')
def pass_only(t):
    for m in DEF.finditer(t):
        body = re.sub(r'(?s)^\s*("""|\'\'\').*?\1', '', m.group(2)).strip()
        if body in ('pass', '...') or re.fullmatch(r'(#[^\n]*\n\s*)*(pass|\.\.\.)', body): return True
    return False
for i in range(1, len(sys.argv), 2):
    name, pat = sys.argv[i], sys.argv[i + 1]; files = sorted(glob.glob(pat)); rng = random.Random(7); docs = []
    for f in files:
        a = np.memmap(f, dtype=np.uint16, mode='r'); z = np.flatnonzero(np.asarray(a[:min(len(a), 60_000_000)]) == 0)
        sp = list(zip(z[:-1], z[1:])); sp = [x for x in sp if x[1] - x[0] > 1]
        for s, e in rng.sample(sp, min(len(sp), max(1, 5000 // len(files)))): docs.append(np.asarray(a[s + 1:e]))
    T = TOK.decode_batch([d.tolist() for d in docs]); n = len(T)
    c = {'placeholder_text': sum(bool(PLACE.search(t)) for t in T), 'pass_only_body': sum(pass_only(t) for t in T),
         'solution_layout': sum(bool(re.search(r'(?m)^\s*Solution:', t)) for t in T), 'md_fence': sum('```' in t for t in T)}
    print('SCAN', name, 'docs', n, {k: f'{v} ({100 * v / max(1, n):.2f}%)' for k, v in c.items()}, flush=True)
