"""Predictor v2: continuous delta (in tolerance units z) with a predictive distribution, then up/flat/down from it.

Mean model mu(x): average of
  * ridge regression on the standardized v1 design (features + metric-group x feature interactions + rule features):
    partial pooling across benchmarks and families through the shared coefficients and L2 shrinkage;
  * gradient-boosted trees (HistGradientBoostingRegressor, absolute-error loss) with MONOTONIC constraints on the known-pitfall
    rule features (each rule can only push the prediction in its measured direction).
  Both are fitted with NOISE-AWARE weights w = 1 / (se_z^2 + tau^2): rows whose label is mostly sampling noise (HumanEval,
  OpenBookQA, small judge sets) count less. se_z = binomial SE of the delta (rho = 0.7) / tolerance.
Predictive distribution: z_obs ~ t_5(mu, s_g), s_g^2 = sigma_g^2 + se_z^2, sigma_g = model error of metric group g, estimated
  from out-of-fold residuals of OTHER runs only (cross-conformal / CV+: the test run's own residual is never used).
Intervals: split-conformal per metric group (Mondrian) on normalized OOF residuals of other runs -> 80% / 90% intervals in z,
  converted to points with the tolerance.
Classes: P(up) = P(z_obs > 1), P(down) = P(z_obs < -1), P(flat) = rest (same thresholds as the v1 labels).
"""
import warnings
import numpy as np
warnings.filterwarnings('ignore')
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

DF_T = 5
TAU2 = 1.0


class MeanModel:
    def __init__(self, alpha=30.0, w_tree=0.5, seed=0):
        self.alpha, self.w_tree, self.seed = alpha, w_tree, seed

    def fit(self, X, z, w):
        self.cols = list(X.columns); Xv = X.values.astype(float)
        self.sc = StandardScaler().fit(Xv); Xs = np.nan_to_num(self.sc.transform(Xv))
        zc = np.clip(z, -8, 8)
        self.ridge = Ridge(alpha=self.alpha).fit(Xs, zc, sample_weight=w)
        mono = [1 if c.startswith('r_') else 0 for c in self.cols]
        self.tree = HistGradientBoostingRegressor(loss='absolute_error', max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                                                  min_samples_leaf=20, l2_regularization=1.0, monotonic_cst=mono,
                                                  random_state=self.seed).fit(Xv, zc, sample_weight=w)
        return self

    def predict(self, X):
        Xv = X[self.cols].values.astype(float)
        a = self.ridge.predict(np.nan_to_num(self.sc.transform(Xv))); b = self.tree.predict(Xv)
        return (1 - self.w_tree) * a + self.w_tree * b, a, b


def class_probs(mu, s):
    pu = 1 - student_t.cdf((1 - mu) / s, DF_T); pd = student_t.cdf((-1 - mu) / s, DF_T)
    P = np.stack([pd, 1 - pu - pd, pu], 1)
    P = np.clip(P, 1e-4, 1); return P / P.sum(1, keepdims=True)


def group_sigma(res, se, groups, w=None):
    """sigma_g^2 = max(0.05, mean(res^2) - mean(se^2)) per group (moment estimate of the model error beyond noise)."""
    out = {}
    for g in np.unique(groups):
        k = groups == g
        out[g] = float(max(0.05, np.mean(np.clip(res[k], -8, 8) ** 2) - np.mean(se[k] ** 2)))
    out['_all'] = float(max(0.05, np.mean(np.clip(res, -8, 8) ** 2) - np.mean(se ** 2)))
    return out


def conformal_q(norm_res, groups, alpha):
    out = {}
    for g in np.unique(groups):
        r = np.sort(np.abs(norm_res[groups == g])); n = len(r)
        out[g] = float(r[min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)]) if n >= 10 else None
    r = np.sort(np.abs(norm_res)); n = len(r)
    out['_all'] = float(r[min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)])
    return out
