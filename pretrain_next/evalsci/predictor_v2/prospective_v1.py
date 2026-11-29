"""Prospective test of the v1 predictor: the saved v1 model (fit on the v1 tables only, models/ensemble.pkl) predicts the
transitions that were evaluated AFTER it was built (records_new). This is the only truly out-of-sample check available."""
import json, os, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2data as V
from bgp import data as D, models as MD  # noqa

recs = V.records(True)
new_ids = {json.loads(l)['run_id'] for f in V.NEW for l in open(f)} - {'epode:canto_base'}
df = V.rows(recs); df = df[df.run_id.isin(new_ids)].reset_index(drop=True)
pk = pickle.load(open(f'{V.BGP}/models/ensemble.pkl', 'rb'))
X = D.design(df, pk['cols'])
P = pk['model'].predict_proba(df, X)
train = pk['train']
base = MD.BaseRate().fit(train, None).predict_proba(df, None)
y = df['y'].values + 1
acc = lambda Pm: float((Pm.argmax(1) == y).mean())
brier = lambda Pm: float(((Pm - np.eye(3)[y]) ** 2).sum(1).mean())
out = dict(n_rows=len(df), n_runs=int(df.run_id.nunique()), runs=sorted(new_ids), label_counts=df['label'].value_counts().to_dict(),
           v1=dict(acc=acc(P), brier=brier(P)), base_rate=dict(acc=acc(base), brier=brier(base)), always_flat=float((y == 1).mean()))
per = []
for rid, g in df.groupby('run_id'):
    i = g.index.values
    per.append(dict(run=rid, n=len(i), v1_acc=round(float((P[i].argmax(1) == y[i]).mean()), 3), base_acc=round(float((base[i].argmax(1) == y[i]).mean()), 3),
                    flat=round(float((y[i] == 1).mean()), 3)))
out['per_run'] = per
hd = df[df.metric.isin(['ifeval_ps', 'mtc', 'gsm8k_chat', 'math500', 'humaneval_plus', 'mbpp_plus', 'stop_rate', 'avg8', 'mmlu', 'humaneval', 'gsm8k', 'multiif'])]
out['headline_rows'] = [dict(run=r.run_id.split(':')[1], metric=r.metric, ref=r.ref, new=r.new, delta=round(r.delta, 2), label=r.label,
                             p_down=round(P[i, 0], 2), p_flat=round(P[i, 1], 2), p_up=round(P[i, 2], 2), hit=bool(P[i].argmax() == y[i]))
                        for i, r in hd.iterrows()]
json.dump(out, open(f'{V.H}/reports/prospective_v1.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('headline_rows', 'runs')}, indent=1))
