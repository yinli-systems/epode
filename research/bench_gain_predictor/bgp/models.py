"""Small-data models for P(up / flat / down) per (transition, metric).

Classes are ordered: 0 = down, 1 = flat, 2 = up (improvement direction, |z| > 1 tolerance).
All models pool every benchmark and model size in one long table (partial pooling through group / family features and
L2 shrinkage), which is the hierarchical-prior part: a benchmark with few rows borrows strength from its group and from
all groups.
"""
import warnings
import numpy as np
warnings.filterwarnings("ignore")
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from . import data as D

CLS = np.array([-1, 0, 1])
EPS = 1e-4


def _norm(P):
    P = np.clip(P, EPS, 1); return P / P.sum(1, keepdims=True)


class BaseRate:
    """P(class | stage, group) with Dirichlet smoothing to P(class | group) and to the global rate."""
    name = 'base_rate'

    def fit(self, df, X=None):
        self.glob = np.bincount(df['y'] + 1, minlength=3) + 1.0; self.glob /= self.glob.sum()
        self.g, self.sg = {}, {}
        for g, s in df.groupby('group'):
            c = np.bincount(s['y'] + 1, minlength=3); self.g[g] = (c + 3 * self.glob) / (c.sum() + 3)
        for (st, g), s in df.groupby(['stage', 'group']):
            c = np.bincount(s['y'] + 1, minlength=3); pr = self.g.get(g, self.glob); self.sg[(st, g)] = (c + 3 * pr) / (c.sum() + 3)
        return self

    def predict_proba(self, df, X=None):
        return _norm(np.array([self.sg.get((st, g), self.g.get(g, self.glob)) for st, g in zip(df['stage'], df['group'])]))


class LR:
    """Multinomial logistic regression (L2) on standardized design (features + group x feature interactions + rules)."""
    name = 'logreg'

    def __init__(self, C=0.3, cols=None):
        self.C, self.cols = C, cols

    def fit(self, df, X):
        self.cols_ = list(X.columns) if self.cols is None else [c for c in X.columns if c.startswith(tuple(self.cols))]
        Xs = X[self.cols_].values
        self.sc = StandardScaler().fit(Xs)
        self.m = LogisticRegression(C=self.C, max_iter=3000, class_weight=None).fit(self.sc.transform(Xs), df['y'].values)
        return self

    def predict_proba(self, df, X):
        P = np.zeros((len(X), 3)); p = self.m.predict_proba(self.sc.transform(X[self.cols_].values))
        for j, c in enumerate(self.m.classes_): P[:, c + 1] = p[:, j]
        return _norm(P)


def _mono(cols):
    # rule features are signed (+ = improvement), so z must be non-decreasing in them
    return [1 if c.startswith('r_') else 0 for c in cols]


class GBR:
    """Gradient-boosted regression of z (delta in tolerance units, clipped), monotone in the rule features; class
    probabilities from a Gaussian predictive distribution whose width per metric group is estimated out-of-fold."""
    name = 'gbr_ordinal'

    def __init__(self, clip=8.0, inner=5, **kw):
        self.clip, self.inner = clip, inner
        self.kw = dict(max_iter=250, learning_rate=0.05, max_depth=3, min_samples_leaf=8, l2_regularization=1.0) | kw

    def _m(self, cols):
        return HistGradientBoostingRegressor(monotonic_cst=_mono(cols), random_state=0, **self.kw)

    def fit(self, df, X):
        z = df['z'].clip(-self.clip, self.clip).values
        self.m = self._m(list(X.columns)).fit(X.values, z)
        # out-of-fold residual scale per group (honest predictive width)
        res = np.full(len(df), np.nan); grp = df['run_id'].values
        k = min(self.inner, len(set(grp)))
        if k < 2:  # no inner CV (used inside the ensemble's own inner loop): inflate in-sample residuals
            res = (z - self.m.predict(X.values)) * 1.6
        else:
            for tr, te in GroupKFold(k).split(X, z, grp):
                mm = self._m(list(X.columns)).fit(X.values[tr], z[tr]); res[te] = z[te] - mm.predict(X.values[te])
        r = pd.Series(np.abs(res), index=df.index)
        glob = np.nanmedian(np.abs(res)) * 1.4826 + 0.3
        self.sig = {g: (np.nanmedian(r[df['group'] == g]) * 1.4826 * n / (n + 10) + glob * 10 / (n + 10)) if n else glob
                    for g, n in ((g, int(np.isfinite(res[df['group'].values == g]).sum())) for g in D.GROUPS)}
        self.glob_sig = glob
        return self

    def predict_mu(self, X):
        return self.m.predict(X.values)

    def predict_proba(self, df, X):
        mu = self.predict_mu(X); s = np.array([max(self.sig.get(g, self.glob_sig), 0.4) for g in df['group']])
        pd_ = norm.cdf((-1 - mu) / s); pu = 1 - norm.cdf((1 - mu) / s)
        return _norm(np.c_[pd_, 1 - pd_ - pu, pu])


# Prior effect sizes (z = delta / nonreg tolerance, + = improvement) per unit of each rule feature, taken from the measured
# cases listed in the task / memory notes. Used as an offset: the boosted model only learns the residual.
RULE_BETA = {'r_kodcode_he': 3.5, 'r_longmath_gsmchat': 2.0, 'r_concise_gsmchat': 0.5, 'r_rope': 5.0, 'r_lc_code': 3.0,
             'r_sft1_mmlu': 3.0, 'r_longchosen_stop': 2.0, 'r_soup': 1.0, 'r_merge_gap': 1.0, 'r_soup_parent': 2.0,
             'r_dpo_imbalance': 3.0, 'r_antirep': 4.0, 'r_if': 2.0, 'r_mathdpo': 1.3, 'r_prune': 10.0, 'r_post_know': 1.0, 'r_shortchosen_if': 1.5}


def rule_offset(X, clip=8.0):
    o = np.zeros(len(X))
    for c, b in RULE_BETA.items():
        if c in X: o += b * X[c].values
    return np.clip(o, -clip, clip)


class PriorGBR(GBR):
    """GBR on the residual after the rule prior offset (hierarchical prior: rules are the prior mean, data the update)."""
    name = 'prior_gbr'

    def __init__(self, **kw):
        super().__init__(**kw); self.kw.update(max_iter=150, l2_regularization=3.0, min_samples_leaf=12)

    def fit(self, df, X):
        off = rule_offset(X, self.clip)
        d2 = df.copy(); d2['z'] = df['z'].clip(-self.clip, self.clip).values - off
        return super().fit(d2, X)

    def predict_mu(self, X):
        return rule_offset(X, self.clip) + self.m.predict(X.values)


class GBC:
    name = 'gb_classifier'

    def __init__(self, **kw):
        self.kw = dict(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=10, l2_regularization=2.0) | kw

    def fit(self, df, X):
        self.m = HistGradientBoostingClassifier(random_state=0, **self.kw).fit(X.values, df['y'].values)
        return self

    def predict_proba(self, df, X):
        P = np.zeros((len(X), 3)); p = self.m.predict_proba(X.values)
        for j, c in enumerate(self.m.classes_): P[:, c + 1] = p[:, j]
        return _norm(P)


class Ensemble:
    """Stacked mean of: full logreg, rules-only logreg (known pitfalls + group intercepts), monotone ordinal GBR and a GB
    classifier, mixed with the stage x group base rate. Member weights and a power (temperature) calibration are chosen on
    inner group-k-fold out-of-fold predictions (never on the rows being scored)."""
    name = 'ensemble'

    def __init__(self, inner=4):
        self.inner = inner

    def _members(self, inner=True):
        return [LR(C=0.3), PriorGBR(inner=3 if inner else 0), GBR(inner=3 if inner else 0), GBC(), BaseRate()]

    @staticmethod
    def _grid():
        ws = []
        st = [0, 0.25, 0.5, 0.75, 1.0]
        for a in st:
            for b in st:
                for c in st:
                    for d in st:
                        if abs(a + b + c + d - 1) < 1e-9: ws.append((a, b, c, d))
        return ws

    def _combine(self, Ps, w, wb):
        return _norm((1 - wb) * sum(wi * p for wi, p in zip(w, Ps[:4])) + wb * Ps[4])

    STRONG = ('r_kodcode_he', 'r_longmath_gsmchat', 'r_rope', 'r_lc_code', 'r_sft1_mmlu', 'r_longchosen_stop', 'r_dpo_imbalance',
              'r_prune', 'r_soup_parent', 'r_mathdpo', 'r_shortchosen_if')

    @classmethod
    def _active(cls, X):
        """Rows where one of the measured, task-listed pitfalls fires."""
        return np.any([np.abs(X[c].values) > 1e-9 for c in cls.STRONG if c in X], axis=0)

    def _search(self, oof, y):
        idx = np.arange(len(y)); best = (1e9, None)
        for w in self._grid():
            for wb in (0.05, 0.15, 0.3):
                Q0 = self._combine([o for o in oof], w, wb)
                for T in np.linspace(0.6, 2.0, 15):
                    Q = _norm(Q0 ** (1 / T)); ll = -np.mean(np.log(Q[idx, y]))
                    if ll < best[0]: best = (ll, (w, wb, T))
        return best

    def fit(self, df, X):
        self.mem = [m.fit(df, X) for m in self._members()]
        grp = df['run_id'].values; k = min(self.inner, len(set(grp)))
        oof = [np.zeros((len(df), 3)) for _ in range(5)]
        for tr, te in GroupKFold(k).split(X, df['y'], grp):
            ms = [m.fit(df.iloc[tr], X.iloc[tr]) for m in self._members(inner=False)]
            for j, m in enumerate(ms): oof[j][te] = m.predict_proba(df.iloc[te], X.iloc[te])
        y = df['y'].values + 1
        act = self._active(X)
        glob = self._search(oof, y)
        self.par = {False: glob[1], True: glob[1]}
        for a in (False, True):  # separate stacking for rows where a known pitfall rule fires
            mk = act == a
            if mk.sum() >= 20: self.par[a] = self._search([o[mk] for o in oof], y[mk])[1]
        self.inner_logloss = glob[0]
        return self

    def predict_proba(self, df, X):
        Ps = [m.predict_proba(df, X) for m in self.mem]; act = self._active(X); out = np.zeros((len(X), 3))
        for a in (False, True):
            mk = act == a
            if mk.any():
                w, wb, T = self.par[a]
                out[mk] = _norm(self._combine([p[mk] for p in Ps], w, wb) ** (1 / T))
        return out

    def predict_mu(self, X):
        act = self._active(X)
        return np.where(act, self.mem[1].predict_mu(X), self.mem[2].predict_mu(X))
