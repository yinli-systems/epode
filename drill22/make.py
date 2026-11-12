#!/usr/bin/env python3
"""drill22 driver. Writes JSON lines.

  make.py train <n per family> <seed> <out.jsonl>   training bodies {"family", "area", "layout", "text"}; each item appears in
                                                     ONE layout: about 45% step-by-step, 15% plain, 40% lettered (2-10 options)
  make.py probe <n per family> <seed> <out.jsonl>   held-out families only {"family", "area", "q", "answer", "wrong", "unit"};
                                                     the scorer (probe_eval.py) shows the options in several orders itself
The pod-side build groups 3-6 training bodies of mixed families into one document, runs the 13-token decontamination of
data19.py and writes the token reels per worker."""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, cond, rel, formal  # noqa: F401  (the imports register the families)

mode, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rng = random.Random(seed); rows = 0
with open(out, 'w') as f:
    for name, (area, split, fn) in core.FAMS.items():
        if (split == 'probe') != (mode == 'probe'): continue
        seen = set(); made = 0; tries = 0
        while made < n and tries < 30 * n:
            tries += 1; it = core.check(fn(rng))
            if it['q'] in seen: continue
            seen.add(it['q'])
            if mode == 'probe':
                wrong = it['wrong'][:9]
                if len(wrong) < 3 and (it['kind'] == 'num' or it['a'].startswith('$')):
                    r = core.as_mc(dict(it, unit=''), 4, rng)
                    if r: wrong = [l[3:] for l in r[0].split('\n')[-5:-1] if l[3:] != it['a']]
                rec = dict(family=name, area=area, q=it['q'], answer=it['a'], wrong=wrong, unit=it['unit'] if it['kind'] == 'num' else '')
            else:
                x = rng.random(); lay = 'cot' if x < .30 else 'native' if x < .45 else 'qa' if x < .60 else 'mcall' if x < .75 else 'mc4' if x < .83 else 'mc5' if x < .90 else 'mc10'
                text = core.render(it, lay, rng)
                if text is None:
                    for lay in ('cot', 'mcall', 'qa'):
                        text = core.render(it, lay, rng)
                        if text: break
                rec = dict(family=name, area=area, layout=lay, text=text)
            f.write(json.dumps(rec, ensure_ascii=False) + '\n'); made += 1; rows += 1
print('wrote', rows, 'rows to', out)
