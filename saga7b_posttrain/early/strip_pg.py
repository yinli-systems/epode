"""Strip Project Gutenberg license header/footer + BOM from book corpora (in place; .orig kept). usage: strip_pg.py FILE..."""
import json, re, sys, os
S = re.compile(r'\*{3}\s*START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\*{3}', re.I); E = re.compile(r'\*{3}\s*END OF (THE|THIS) PROJECT GUTENBERG|End of (the )?Project Gutenberg', re.I)
for f in sys.argv[1:]:
    o = f.replace('.jsonl', '.orig.jsonl')
    if not os.path.exists(o): os.rename(f, o)
    n = c = 0
    with open(f, 'w') as g:
        for l in open(o):
            r = json.loads(l); t = r.get('text', '').replace('﻿', '').replace('ï»¿', ''); n += 1
            m = S.search(t[:20000])
            if m: t = t[m.end():]; c += 1
            e = E.search(t[-40000:]) if len(t) > 40000 else E.search(t)
            if e: t = t[:len(t) - (40000 if len(t) > 40000 else len(t)) + e.start()] if len(t) > 40000 else t[:e.start()]
            r['text'] = t.strip(); g.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('STRIP', f, n, 'headers', c, flush=True)
