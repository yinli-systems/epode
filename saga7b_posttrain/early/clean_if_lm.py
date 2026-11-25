"""2026-11-25 audit filters (originals untouched, new files next to them):
if_verified.clean.jsonl: drop answers that satisfy a formatting rule only with a literal placeholder ("*highlighted section*"),
  answers that switch a Chinese user to English when no rule asks for English, and code-mixed English answers.
longmagpie.grounded.jsonl: keep answers whose names/numbers (>= 8 of them) are at least 60% present in the given documents."""
import json, re
def zh(s): return len(re.findall(r'[一-鿿]', s)) / max(1, len(s))
src = '/opt/saga_loop/data/big/if_verified.jsonl'; kept = drop = 0
with open(src.replace('.jsonl', '.clean.jsonl'), 'w') as g:
    for l in open(src):
        r = json.loads(l); m = r['messages']; u = next((x['content'] for x in m if x['role'] == 'user'), ''); a = m[-1]['content']
        lit = bool(re.search(r'\*highlighted section\*', a, re.I)) or bool(re.search(r'^\s*(SECTION|Section) X\b', a, re.M))
        eng = bool(re.search(r'in English|English language|英文|用英语', u, re.I))
        switch = zh(u.split('\n\n')[0]) > 0.2 and zh(a) < 0.05 and not eng and len(a) > 50
        mixed = 0 < zh(a) < 0.03 and bool(re.search(r'[a-z][一-鿿]|[一-鿿][a-z]', a))
        if lit or switch or mixed: drop += 1; continue
        g.write(l); kept += 1
print('if_verified.clean', kept, 'kept', drop, 'dropped')
def keys(t): return set(re.findall(r'\b(?:[A-Z][a-zA-Z]{3,}|\d[\d.,:%]*\d|\d)\b', t))
src = '/opt/saga_loop/data/big/longmagpie.jsonl'; kept = drop = 0
with open(src.replace('.jsonl', '.grounded.jsonl'), 'w') as g:
    for l in open(src):
        r = json.loads(l); m = r['messages']; u = ' '.join(x['content'] for x in m if x['role'] in ('user', 'system')); k = keys(m[-1]['content'])
        if len(k) >= 8 and len([x for x in k if x in u]) / len(k) >= 0.6: g.write(l); kept += 1
        else: drop += 1
print('longmagpie.grounded', kept, 'kept', drop, 'dropped')
