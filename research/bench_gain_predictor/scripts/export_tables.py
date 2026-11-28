"""Export the unified record table:
  tables/runs.csv         one row per evaluated model (run_id, family, line, suite, stage, parent, merge, data/hp summary, source)
  tables/transitions.csv  one row per (run, metric) with reference, new value, delta, nonreg tolerance, z, label, source
  tables/rule_hits.csv    which known-pitfall rule fired on which (run, metric) and what actually happened
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from bgp import data as D
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
recs = D.load_records()
runs = []
for rid, r in recs.items():
    d = r.get('data') or {}; hp = r.get('hp') or {}
    runs.append(dict(run_id=rid, family=r.get('family'), line=r.get('line'), eval_suite=r.get('eval_suite'), stage=r.get('stage'),
                     parent=r.get('parent'), merge_parents=json.dumps(r.get('merge_parents'), ensure_ascii=False) if r.get('merge_parents') else '',
                     n_metrics=len(r['scores']), data=json.dumps({k: v for k, v in d.items() if v is not None}, ensure_ascii=False)[:600],
                     hp=json.dumps({k: v for k, v in hp.items() if v is not None}, ensure_ascii=False)[:300], notes=(r.get('notes') or '')[:300],
                     record_file=r['_file'], source=r.get('source', '')))
pd.DataFrame(runs).to_csv(f'{B}/tables/runs.csv', index=False)
df = D.add_rules(D.build_rows(recs))
df[['run_id', 'parent', 'family', 'line', 'suite', 'stage', 'metric', 'group', 'ref', 'new', 'delta', 'tol', 'z', 'label', 'refsrc', 'src']] \
    .to_csv(f'{B}/tables/transitions.csv', index=False)
rc = [c for c in df if c.startswith('r_')]
hits = []
for c in rc:
    s = df[df[c].abs() > 1e-9]
    for _, x in s.iterrows():
        hits.append(dict(rule=c, run_id=x.run_id, metric=x.metric, rule_value=round(x[c], 3), z=round(x.z, 2), label=x.label))
pd.DataFrame(hits).to_csv(f'{B}/tables/rule_hits.csv', index=False)
print('runs', len(runs), 'transition rows', len(df), 'rule hits', len(hits))
