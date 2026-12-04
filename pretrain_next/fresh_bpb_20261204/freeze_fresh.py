#!/usr/bin/env python3
"""freeze_fresh.py RAW_DIR OUT_DIR (local; 2026-12-04). Turns the fetched raw records into the frozen fresh_bpb_v1 eval set:
exact-duplicate texts dropped (sha1 of whitespace-normalised text), whitespace tidied (no runs of > 2 blank lines, trailing spaces),
empty Wikipedia section headings removed ("== X ==" followed directly by another heading or the end), records shorter than the domain
floor dropped (wiki en 3000 / zh 1500 chars, math SE 600, arXiv 400, code 1500). Writes OUT_DIR/<domain>.jsonl (sorted by id) and
MANIFEST.json (docs, chars, created range, licences, code languages, sha256 per file). The set is then FROZEN: never edited, a new
version gets a new directory name."""
import collections, hashlib, json, os, re, sys
raw, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
FLOOR = dict(en_wiki_new=3000, zh_wiki_new=1500, math_se_new=600, arxiv_math_new=400, code_new=1500)
def tidy(t, dom):
    t = '\n'.join(l.rstrip() for l in t.replace('\r', '').split('\n'))
    if dom.endswith('wiki_new'):
        t = re.sub(r'(?m)^(=+ [^=\n]+ =+)\n+(?==+ |\Z)', '', t)
        for _ in range(3): t = re.sub(r'(?m)^(=+ [^=\n]+ =+)\n+(?==+ |\Z)', '', t)
    return re.sub(r'\n{4,}', '\n\n\n', t).strip()
man = dict(version='fresh_bpb_v1', built='2026-12-04', note='documents created after every flagship training-data cutoff; frozen', domains={})
for p in sorted(f for f in os.listdir(raw) if f.endswith('.jsonl')):
    dom = p[:-6]; seen = set(); keep = []
    for line in open(f'{raw}/{p}'):
        r = json.loads(line); r['text'] = tidy(r['text'], dom)
        h = hashlib.sha1(re.sub(r'\s+', ' ', r['text']).encode()).hexdigest()
        if h in seen or len(r['text']) < FLOOR.get(dom, 0): continue
        seen.add(h); keep.append(r)
    keep.sort(key=lambda r: r['id'])
    with open(f'{out}/{dom}.jsonl', 'w') as f:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    cr = sorted(r['created'] for r in keep if r.get('created'))
    man['domains'][dom] = dict(docs=len(keep), chars=sum(len(r['text']) for r in keep), created_min=cr[0] if cr else None, created_max=cr[-1] if cr else None,
                               licences=dict(collections.Counter(r['license'] for r in keep)),
                               langs=dict(collections.Counter(r['lang'] for r in keep if r.get('lang'))) or None,
                               sha256=hashlib.sha256(open(f'{out}/{dom}.jsonl', 'rb').read()).hexdigest())
    print(dom, json.dumps(man['domains'][dom], ensure_ascii=False))
json.dump(man, open(f'{out}/MANIFEST.json', 'w'), ensure_ascii=False, indent=1)
