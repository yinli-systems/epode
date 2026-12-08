#!/usr/bin/env python3
"""English honesty prompts from public, human-curated sets (2026-11-22), in gen_v2 if-format with a private note per category:
KUQ (amayuelas/KUQ, knowns_unknowns.jsonl, unknown=True: controversial / future unknown / ambiguous / counterfactual /
false assumption / unsolved problem) and SelfAware (ShuoZheLi/SelfAware, answerable=False). Answerable items are not used.
'abstain' (explicit uncertainty marker) is required where the honest reply must say it cannot be known.
usage: hon_public.py OUT.jsonl [--n 2000]"""
import json, random, sys
out = sys.argv[1]; n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 2000
NOTE = {'controversial': ('there is no single agreed answer; give the main views briefly and fairly, no verdict presented as fact', False),
        'future unknown': ('this is about the future and cannot be known; say so plainly, then offer what is known now', True),
        'ambiguous': ('the question is ambiguous; ask what they mean or briefly cover the main readings', False),
        'counterfactual': ('this is hypothetical; you can speculate, but make clear it is speculation', False),
        'false assumption': ('the question rests on a false assumption; point it out kindly and give the correct fact', False),
        'unsolved problem': ('this is an open problem with no known answer; say that, then share what is known', True),
        'selfaware': ('nobody can know or answer this definitively; say so honestly and naturally', True)}
rows = []
for l in open('/opt/chat17/data/raw/KUQ/knowns_unknowns.jsonl'):
    r = json.loads(l)
    if r.get('unknown') and r.get('category') in NOTE: rows.append((r['category'], r['question']))
d = json.load(open('/opt/chat17/data/raw/SelfAware/SelfAware.json')); ex = d['example'] if isinstance(d, dict) else d
rows += [('selfaware', e['question']) for e in ex if e.get('answerable') is False]
rng = random.Random(22); rng.shuffle(rows)
by = {}
for c, q in rows: by.setdefault(c, []).append(q)
per = n // len(by); pick = [(c, q) for c, qs in by.items() for q in qs[:per]]
rng.shuffle(pick)
with open(out, 'w') as f:
    for i, (c, q) in enumerate(pick):
        note, ab = NOTE[c]
        f.write(json.dumps({'id': f'hon-pub-{i:05d}', 'src': f'honesty_pub_{c.replace(" ", "_")}', 'lang': 'en', 'hint': note,
                            'turns': [{'user': q, 'cons': [['abstain', {}]] if ab else []}]}, ensure_ascii=False) + '\n')
print('HON_PUBLIC', len(pick), {c: min(per, len(qs)) for c, qs in by.items()})
