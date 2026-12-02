import json
c = '/opt/fd1t/code/accepted_cuts.json'; a = json.load(open(c))
why = {'openstax': 'audit 2026-12-02: crumb/openstax-text lost all formulas in PDF->text (broken math sentences, bracket debris); need a cleaner OpenStax source',
       'oercommons': 'audit 2026-12-02: mostly resource catalogue pages (short overviews, template descriptions), low knowledge density'}
held = a.setdefault('_held_after_audit_20261202', {})
for s, w in why.items():
    v = a.pop(s, None)
    if v is not None: held[s] = dict(v, why=w)
json.dump(a, open(c, 'w'), indent=1, ensure_ascii=False); print('held', list(held))
