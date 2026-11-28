"""Fit and validate all models with leave-one-run-out (LORO), leave-one-family-out (LOFO) and leave-one-line-out (LOLO).

Writes reports/validation.json, reports/validation_zh.md tables, reports/oof_<scheme>.csv, and the final model
(models/ensemble.pkl, fitted on all rows).
usage: .venv/bin/python scripts/fit_validate.py [--fast]
"""
import sys, os, json, pickle, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import LeaveOneGroupOut
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bgp import data as D, models as MD

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAST = '--fast' in sys.argv


class Flat:
    name = 'always_flat'
    def fit(self, df, X): return self
    def predict_proba(self, df, X): return np.tile([0.0 + MD.EPS, 1.0, MD.EPS], (len(df), 1))


def models():
    return [Flat(), MD.BaseRate(), MD.LR(C=0.3, cols=['r_', 'g_']), MD.LR(C=0.3), MD.GBR(), MD.PriorGBR(), MD.GBC(), MD.Ensemble()]


def names():
    n = [m.name for m in models()]; n[2] = 'rules_only'; return n


def score(y, P):
    y = np.asarray(y) + 1; n = len(y)
    if n == 0: return {}
    Y = np.eye(3)[y]
    conf = P.max(1); pred = P.argmax(1); hit = (pred == y)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs(hit[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    f1 = []
    for c in range(3):
        tp = ((pred == c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum(); fn = ((pred != c) & (y == c)).sum()
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return dict(n=int(n), acc=float(hit.mean()), brier=float(((P - Y) ** 2).sum(1).mean()),
                logloss=float(-np.log(np.clip(P[np.arange(n), y], 1e-6, 1)).mean()), ece=float(ece), macro_f1=float(np.mean(f1)),
                # direction-only accuracy on rows whose truth is not flat (does it call the sign right?)
                sign_acc=float(((P[:, 2] > P[:, 0]) == (y == 2))[y != 1].mean()) if (y != 1).any() else float('nan'))


def run_fold(df, X, tr, te):
    out = []
    for m in models():
        m.fit(df.iloc[tr], X.iloc[tr]); out.append(m.predict_proba(df.iloc[te], X.iloc[te]))
    return te, out


def cv(df, X, groups, label):
    splits = list(LeaveOneGroupOut().split(X, df['y'], groups))
    t = time.time()
    res = Parallel(n_jobs=8)(delayed(run_fold)(df, X, tr, te) for tr, te in splits)
    nm = names(); P = {n: np.zeros((len(df), 3)) for n in nm}
    for te, outs in res:
        for n, p in zip(nm, outs): P[n][te] = p
    print(f'{label}: {len(splits)} folds in {time.time() - t:.0f}s', flush=True)
    return P


def main():
    recs = D.load_records(); df = D.add_rules(D.build_rows(recs)).reset_index(drop=True)
    X = D.design(df); cols = list(X.columns)
    print('records', len(recs), 'rows', len(df), 'transitions', df.run_id.nunique(), 'features', X.shape[1], flush=True)
    os.makedirs(f'{B}/reports', exist_ok=True); os.makedirs(f'{B}/models', exist_ok=True)
    report = dict(n_records=len(recs), n_rows=len(df), n_transitions=int(df.run_id.nunique()), n_features=X.shape[1],
                  class_balance=df['label'].value_counts().to_dict(), schemes={})
    schemes = [('LORO', df['run_id'].values), ('LOFO', df['family'].values), ('LOLO', df['line'].values)]
    if FAST: schemes = schemes[1:]
    for label, groups in schemes:
        if len(set(groups)) < 2: continue
        P = cv(df, X, groups, label)
        rep = {n: score(df['y'], p) for n, p in P.items()}
        E = P['ensemble']
        per_metric = {}
        for m, s in df.groupby('metric'):
            idx = s.index.values
            per_metric[m] = dict(ens=score(s['y'], E[idx]), base=score(s['y'], P['base_rate'][idx]), flat=score(s['y'], P['always_flat'][idx]))
        per_group = {g: dict(ens=score(s['y'], E[s.index.values]), base=score(s['y'], P['base_rate'][s.index.values]))
                     for g, s in df.groupby('group')}
        per_family = {f: dict(ens=score(s['y'], E[s.index.values]), base=score(s['y'], P['base_rate'][s.index.values]))
                      for f, s in df.groupby('family')}
        per_stage = {f: dict(ens=score(s['y'], E[s.index.values]), base=score(s['y'], P['base_rate'][s.index.values]))
                     for f, s in df.groupby('stage')}
        # calibration table (ensemble, P(up) and P(down) reliability)
        cal = []
        for c, cname in ((2, 'up'), (0, 'down')):
            p = E[:, c]; t = (df['y'].values + 1 == c)
            for lo in np.arange(0, 1, 0.2):
                mk = (p >= lo) & (p < lo + 0.2 + (lo >= 0.8) * 0.01)
                if mk.any(): cal.append(dict(cls=cname, bin=f'{lo:.1f}-{lo + 0.2:.1f}', n=int(mk.sum()), mean_p=float(p[mk].mean()), freq=float(t[mk].mean())))
        report['schemes'][label] = dict(models=rep, per_metric=per_metric, per_group=per_group, per_family=per_family,
                                        per_stage=per_stage, calibration=cal)
        o = df[['run_id', 'family', 'line', 'stage', 'metric', 'group', 'ref', 'new', 'delta', 'z', 'label']].copy()
        for n in ('ensemble', 'base_rate', 'logreg', 'gbr_ordinal', 'prior_gbr'):
            o[f'{n}_p_down'], o[f'{n}_p_flat'], o[f'{n}_p_up'] = P[n][:, 0], P[n][:, 1], P[n][:, 2]
        o.to_csv(f'{B}/reports/oof_{label}.csv', index=False)
    json.dump(report, open(f'{B}/reports/validation.json', 'w'), indent=1, ensure_ascii=False)
    # final model on all rows
    ens = MD.Ensemble().fit(df, X)
    pickle.dump(dict(model=ens, cols=cols, train=df), open(f'{B}/models/ensemble.pkl', 'wb'))
    print('saved models/ensemble.pkl; stacking', ens.par)
    for label in report['schemes']:
        print(label, json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items() if kk in ('acc', 'brier', 'logloss', 'ece', 'sign_acc')}
                                 for k, v in report['schemes'][label]['models'].items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
