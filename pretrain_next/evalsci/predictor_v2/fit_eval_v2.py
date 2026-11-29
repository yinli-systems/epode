#!/usr/bin/env python3
"""Fit and validate predictor v2 (v2model.py) on the v1 tables + the new records; compare with v1 and base rates.

Validation schemes: LORO (leave one run out), LOFO (leave one family out), PROSPECTIVE (fit on the v1 runs, predict the runs
evaluated after v1 was built). For each: classification (accuracy, Brier, log loss, direction accuracy) and regression
(MAE of z, Spearman of predicted vs measured z, coverage and width of the 80% / 90% conformal intervals), against
always-flat, the stage x metric-group base rate (v1's BaseRate), the stage x group mean delta, and v1's own out-of-fold
predictions (reports/oof_LORO.csv, oof_LOFO.csv of bench_gain_predictor, on the rows both tables share).
Also tests the "loss deltas as features" hypothesis on the pretraining suites that have BPB slices.
Outputs: reports/v2_validation.json, reports/v2_validation_zh.md, reports/v2_oof_<scheme>.csv, models/v2_full.pkl
usage: <bench_gain_predictor>/.venv/bin/python fit_eval_v2.py
"""
import json, os, pickle, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2data as V
import v2model as VM
from bgp import data as D, models as MD  # noqa

OUTR = f'{V.H}/reports'; OUTM = f'{V.H}/models'
os.makedirs(OUTR, exist_ok=True); os.makedirs(OUTM, exist_ok=True)


def prep():
    recs = V.records(True); df = V.rows(recs)
    se = np.array([V.se_delta(m, r, 0.7) for m, r in zip(df.metric, df.ref)]) / df['tol'].values
    gmed = pd.Series(se).groupby(df['group'].values).transform('median').values
    se = np.where(np.isnan(se), np.where(np.isnan(gmed), 0.5, gmed), se)
    df['se_z'] = se; df['zc'] = np.clip(df['z'].values, -8, 8)
    X = D.design(df)
    new_ids = {json.loads(l)['run_id'] for f in V.NEW for l in open(f)}
    df['is_new'] = df.run_id.isin(new_ids - {'epode:canto_base'})
    return recs, df, X


def fit_fold(df, X, tr, te):
    w = 1.0 / (df['se_z'].values[tr] ** 2 + VM.TAU2)
    m = VM.MeanModel().fit(X.iloc[tr], df['zc'].values[tr], w)
    mu, a, b = m.predict(X.iloc[te])
    br = MD.BaseRate().fit(df.iloc[tr]).predict_proba(df.iloc[te])
    gm = df.iloc[tr].groupby(['stage', 'group'])['zc'].mean(); gg = df.iloc[tr].groupby('group')['zc'].mean()
    sg = np.array([gm.get((s, g), gg.get(g, 0.0)) for s, g in zip(df['stage'].values[te], df['group'].values[te])])
    return te, mu, br, sg


def run_scheme(df, X, groups, label, train_mask=None):
    t0 = time.time()
    if label == 'PROSPECTIVE':
        tr = np.where(~df['is_new'].values)[0]; te = np.where(df['is_new'].values)[0]; splits = [(tr, te)]
    else:
        u = pd.unique(groups); splits = [(np.where(groups != g)[0], np.where(groups == g)[0]) for g in u]
    res = Parallel(n_jobs=8)(delayed(fit_fold)(df, X, tr, te) for tr, te in splits)
    n = len(df); mu = np.full(n, np.nan); br = np.full((n, 3), np.nan); sg = np.full(n, np.nan); fold = np.full(n, -1)
    for k, (te, m, b, s) in enumerate(res):
        mu[te] = m; br[te] = b; sg[te] = s; fold[te] = k
    print(label, len(splits), 'folds', round(time.time() - t0), 's', flush=True)
    # pass 2: noise-aware predictive distribution and conformal intervals from OTHER folds' residuals only
    z = df['zc'].values; se = df['se_z'].values; grp = df['group'].values
    P = np.full((n, 3), np.nan); S = np.full(n, np.nan); lo80 = np.full(n, np.nan); hi80 = lo80.copy(); lo90 = lo80.copy(); hi90 = lo80.copy()
    have = ~np.isnan(mu)
    for k in np.unique(fold[fold >= 0]):
        te = fold == k
        if label == 'PROSPECTIVE':                                # calibration: LORO residuals of the training runs
            other = None
        else:
            other = have & ~te
        if other is None:
            continue
        sig = VM.group_sigma(z[other] - mu[other], se[other], grp[other])
        s_oth = np.sqrt(np.array([sig.get(g, sig['_all']) for g in grp[other]]) + se[other] ** 2)
        q80 = VM.conformal_q((z[other] - mu[other]) / s_oth, grp[other], 0.2); q90 = VM.conformal_q((z[other] - mu[other]) / s_oth, grp[other], 0.1)
        s_te = np.sqrt(np.array([sig.get(g, sig['_all']) for g in grp[te]]) + se[te] ** 2)
        P[te] = VM.class_probs(mu[te], s_te); S[te] = s_te
        a80 = np.array([q80.get(g) or q80['_all'] for g in grp[te]]); a90 = np.array([q90.get(g) or q90['_all'] for g in grp[te]])
        lo80[te], hi80[te] = mu[te] - a80 * s_te, mu[te] + a80 * s_te; lo90[te], hi90[te] = mu[te] - a90 * s_te, mu[te] + a90 * s_te
    R = dict(mu=mu, P=P, S=S, base=br, sg=sg, lo80=lo80, hi80=hi80, lo90=lo90, hi90=hi90, fold=fold)
    if label != 'PROSPECTIVE':
        R['Pcal'] = stack_cal(df, R)
    return R


def cal_feats(R, idx):
    mu, s, b = R['mu'][idx], R['S'][idx], np.log(np.clip(R['base'][idx], 1e-4, 1))
    return np.column_stack([mu, np.abs(mu), s, mu / s, np.clip(mu, -3, 3) ** 2, b])


def stack_cal(df, R, train_idx=None, test_idx=None):
    """Calibrated classes: multinomial logistic regression of the label on (mu, |mu|, s, mu/s, mu^2, log base-rate), fitted on
    the out-of-fold predictions of OTHER runs only (per test fold), so the test run never informs its own calibration."""
    from sklearn.linear_model import LogisticRegression
    y = df['y'].values; n = len(df); Pc = np.full((n, 3), np.nan)
    ok = ~np.isnan(R['mu']) & ~np.isnan(R['S'])
    if train_idx is not None:
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(cal_feats(R, train_idx), y[train_idx])
        p = lr.predict_proba(cal_feats(R, test_idx)); Pc[test_idx] = 0
        for j, c in enumerate(lr.classes_): Pc[test_idx, c + 1] = p[:, j]
        return Pc
    for k in np.unique(R['fold'][R['fold'] >= 0]):
        te = np.where((R['fold'] == k) & ok)[0]; tr = np.where((R['fold'] != k) & ok)[0]
        if not len(te):
            continue
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(cal_feats(R, tr), y[tr])
        p = lr.predict_proba(cal_feats(R, te)); Pc[te] = 0
        for j, c in enumerate(lr.classes_): Pc[te, c + 1] = p[:, j]
    return Pc


def cls_scores(y, P):
    k = ~np.isnan(P).any(1); y = np.asarray(y)[k] + 1; P = P[k]
    if not len(y):
        return {}
    Y = np.eye(3)[y]; hit = P.argmax(1) == y
    return dict(n=int(len(y)), acc=round(float(hit.mean()), 3), brier=round(float(((P - Y) ** 2).sum(1).mean()), 3),
                logloss=round(float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1)).mean()), 3),
                sign_acc=round(float(((P[:, 2] > P[:, 0]) == (y == 2))[y != 1].mean()), 3) if (y != 1).any() else None)


def reg_scores(z, mu, lo80=None, hi80=None, lo90=None, hi90=None):
    k = ~np.isnan(mu); z = np.asarray(z)[k]; mu = mu[k]
    out = dict(n=int(len(z)), mae_z=round(float(np.abs(z - mu).mean()), 3), spearman=round(float(spearmanr(mu, z).correlation), 3) if len(z) > 3 else None)
    if lo80 is not None:
        l8, h8, l9, h9 = lo80[k], hi80[k], lo90[k], hi90[k]; kk = ~np.isnan(l8)
        if kk.any():
            out.update(cover80=round(float(((z >= l8) & (z <= h8))[kk].mean()), 3), cover90=round(float(((z >= l9) & (z <= h9))[kk].mean()), 3),
                       width80_z=round(float(np.median(h8[kk] - l8[kk])), 2), width90_z=round(float(np.median(h9[kk] - l9[kk])), 2))
    return out


def v1_oof(df, label):
    p = f'{V.BGP}/reports/oof_{label}.csv'
    if not os.path.exists(p):
        return None
    o = pd.read_csv(p)[['run_id', 'metric', 'ensemble_p_down', 'ensemble_p_flat', 'ensemble_p_up']]
    m = df[['run_id', 'metric']].reset_index().merge(o, on=['run_id', 'metric'], how='left').set_index('index').reindex(df.index)
    return m[['ensemble_p_down', 'ensemble_p_flat', 'ensemble_p_up']].values


def summarize(df, R, label):
    y = df['y'].values; z = df['zc'].values
    flat = np.tile([1e-4, 1.0, 1e-4], (len(df), 1)); flat[np.isnan(R['mu'])] = np.nan
    out = dict(classification=dict(always_flat=cls_scores(y, flat), base_rate=cls_scores(y, R['base']), v2_raw=cls_scores(y, R['P']),
                                   v2=cls_scores(y, R['Pcal'])),
               regression=dict(zero=reg_scores(z, np.where(np.isnan(R['mu']), np.nan, 0.0)), stage_group_mean=reg_scores(z, R['sg']),
                               v2=reg_scores(z, R['mu'], R['lo80'], R['hi80'], R['lo90'], R['hi90'])))
    v1 = v1_oof(df, label) if label in ('LORO', 'LOFO') else None
    if v1 is not None:
        common = ~np.isnan(v1).any(1) & ~np.isnan(R['Pcal']).any(1)
        avg = (v1 + R['Pcal']) / 2
        out['common_rows_with_v1'] = dict(n=int(common.sum()), v1=cls_scores(y[common], v1[common]), v2=cls_scores(y[common], R['Pcal'][common]),
                                          v1_v2_average=cls_scores(y[common], avg[common]),
                                          base_rate=cls_scores(y[common], R['base'][common]),
                                          always_flat=cls_scores(y[common], np.tile([1e-4, 1.0, 1e-4], (int(common.sum()), 1))))
    # by group / family / stage
    for col in ('group', 'family', 'stage'):
        out['by_' + col] = {g: dict(v2=cls_scores(y[i], R['Pcal'][i]), base=cls_scores(y[i], R['base'][i]), reg=reg_scores(z[i], R['mu'][i], R['lo80'][i], R['hi80'][i], R['lo90'][i], R['hi90'][i]))
                            for g, i in ((g, np.where(df[col].values == g)[0]) for g in pd.unique(df[col]))}
    # clear moves only (|z| > 2): is the direction right when the change is unambiguous?
    big = np.abs(z) > 2
    out['clear_moves'] = dict(n=int(big.sum()), v2_sign=round(float((np.sign(R['mu'][big]) == np.sign(z[big]))[~np.isnan(R['mu'][big])].mean()), 3),
                              stage_group_mean_sign=round(float((np.sign(R['sg'][big]) == np.sign(z[big]))[~np.isnan(R['sg'][big])].mean()), 3))
    return out


def s_te_full(s_te, te, n):
    out = np.full(n, np.nan); out[te] = s_te; return out


def loss_delta_hypothesis(recs, df, X):
    """Do concurrent BPB-slice deltas (same transition) add information beyond data-mix features? Pretraining suites only."""
    rows = []
    bpbk = ['bpb', 'bpb_wiki_en', 'bpb_wiki_zh', 'bpb_edu_en', 'bpb_code_py', 'bpb_code_doc', 'bpb_math', 'bpb_math_web']
    feats = {}
    for i, r in df.iterrows():
        c = recs[r.run_id]; p = recs.get(r.parent)
        if p is None:
            continue
        d = {f'd_{k}': c['scores'][k] - p['scores'][k] for k in bpbk if k in c['scores'] and k in p['scores']}
        if len(d) == len(bpbk) and not r.metric.startswith('bpb'):
            feats[i] = d
    if len(feats) < 50:
        return dict(n=len(feats), note='too few rows')
    idx = np.array(sorted(feats)); sub = df.loc[idx].reset_index(drop=True); Xs = X.loc[idx].reset_index(drop=True)
    F = pd.DataFrame([feats[i] for i in idx]); Fx = pd.DataFrame({f'{g}*{c}': (sub['group'].values == g) * F[c].values
                                                                  for g in sub['group'].unique() for c in F.columns})
    res = {}
    for name, XX in (('mix_features', Xs), ('mix+loss_deltas', pd.concat([Xs, F, Fx], axis=1)), ('loss_deltas_only', pd.concat([F, Fx], axis=1))):
        R = run_scheme(sub, XX, sub['run_id'].values, 'LORO')
        res[name] = dict(cls=cls_scores(sub['y'].values, R['Pcal']), reg=reg_scores(sub['zc'].values, R['mu']))
    res['n_rows'] = int(len(sub)); res['n_runs'] = int(sub.run_id.nunique()); res['suites'] = sub['suite'].value_counts().to_dict()
    return res


def main():
    recs, df, X = prep()
    print('rows', len(df), 'runs', df.run_id.nunique(), 'new rows', int(df.is_new.sum()), 'features', X.shape[1], flush=True)
    rep = dict(n_rows=len(df), n_runs=int(df.run_id.nunique()), n_new_rows=int(df.is_new.sum()), schemes={})
    for label, groups in (('LORO', df['run_id'].values), ('LOFO', df['family'].values), ('PROSPECTIVE', None)):
        R = run_scheme(df, X, groups, label)
        if label == 'PROSPECTIVE':                              # calibrate with LORO residuals of the training runs
            Rl = rep['_loro_R']; tr = ~df['is_new'].values; te = df['is_new'].values
            z = df['zc'].values; se = df['se_z'].values; grp = df['group'].values
            sig = VM.group_sigma(z[tr] - Rl['mu'][tr], se[tr], grp[tr])
            s_te = np.sqrt(np.array([sig.get(g, sig['_all']) for g in grp[te]]) + se[te] ** 2)
            s_tr = np.sqrt(np.array([sig.get(g, sig['_all']) for g in grp[tr]]) + se[tr] ** 2)
            q80 = VM.conformal_q((z[tr] - Rl['mu'][tr]) / s_tr, grp[tr], 0.2); q90 = VM.conformal_q((z[tr] - Rl['mu'][tr]) / s_tr, grp[tr], 0.1)
            R['P'][te] = VM.class_probs(R['mu'][te], s_te); R['S'][te] = s_te
            Rl2 = dict(Rl); Rl2['mu'] = np.where(te, R['mu'], Rl['mu']); Rl2['S'] = np.where(te, s_te_full(s_te, te, n=len(df)), Rl['S'])
            Rl2['base'] = np.where(te[:, None], R['base'], Rl['base'])
            R['Pcal'] = stack_cal(df, Rl2, np.where(tr & ~np.isnan(Rl['S']))[0], np.where(te)[0])
            a80 = np.array([q80.get(g) or q80['_all'] for g in grp[te]]); a90 = np.array([q90.get(g) or q90['_all'] for g in grp[te]])
            R['lo80'][te], R['hi80'][te] = R['mu'][te] - a80 * s_te, R['mu'][te] + a80 * s_te
            R['lo90'][te], R['hi90'][te] = R['mu'][te] - a90 * s_te, R['mu'][te] + a90 * s_te
            pv1 = json.load(open(f'{OUTR}/prospective_v1.json'))
        rep['schemes'][label] = summarize(df, R, label)
        if label == 'PROSPECTIVE':
            rep['schemes'][label]['v1_saved_model'] = dict(acc=round(pv1['v1']['acc'], 3), brier=round(pv1['v1']['brier'], 3), n=pv1['n_rows'])
        if label == 'LORO':
            rep['_loro_R'] = R
        o = df[['run_id', 'family', 'stage', 'metric', 'group', 'ref', 'new', 'delta', 'tol', 'z', 'se_z', 'label']].copy()
        o['mu_z'] = R['mu']; o['lo80_z'] = R['lo80']; o['hi80_z'] = R['hi80']; o['lo90_z'] = R['lo90']; o['hi90_z'] = R['hi90']
        o['p_down'], o['p_flat'], o['p_up'] = R['Pcal'][:, 0], R['Pcal'][:, 1], R['Pcal'][:, 2]
        o['pred_delta'] = R['mu'] * df['tol'] * np.where([V.M.higher_better(m) for m in df.metric], 1, -1)
        o.to_csv(f'{OUTR}/v2_oof_{label}.csv', index=False)
    rep.pop('_loro_R', None)
    print('loss-delta hypothesis ...', flush=True)
    rep['loss_delta_hypothesis'] = loss_delta_hypothesis(recs, df, X)
    json.dump(rep, open(f'{OUTR}/v2_validation.json', 'w'), indent=1, default=float)
    # final model on all rows (+ residual scales from LORO) for the CLI
    w = 1.0 / (df['se_z'].values ** 2 + VM.TAU2)
    mfull = VM.MeanModel().fit(X, df['zc'].values, w)
    lo = pd.read_csv(f'{OUTR}/v2_oof_LORO.csv')
    sig = VM.group_sigma(df['zc'].values - lo['mu_z'].values, df['se_z'].values, df['group'].values)
    s = np.sqrt(np.array([sig.get(g, sig['_all']) for g in df['group']]) + df['se_z'].values ** 2)
    nr = (df['zc'].values - lo['mu_z'].values) / s
    pickle.dump(dict(model=mfull, cols=list(X.columns), sigma=sig, q80=VM.conformal_q(nr, df['group'].values, 0.2),
                     q90=VM.conformal_q(nr, df['group'].values, 0.1)), open(f'{OUTM}/v2_full.pkl', 'wb'))
    for k, v in rep['schemes'].items():
        print(k, json.dumps(dict(cls=v['classification'], reg=v['regression']['v2'], common=v.get('common_rows_with_v1'), v1=v.get('v1_saved_model'))))
    print('HYP', json.dumps(rep['loss_delta_hypothesis'])[:1500])


if __name__ == '__main__':
    main()
