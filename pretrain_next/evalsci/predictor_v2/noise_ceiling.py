#!/usr/bin/env python3
"""Why is the up/flat/down accuracy capped? Sampling noise of each benchmark vs the nonreg tolerance that defines the labels,
and the accuracy an ORACLE that knows the true (noise-free) change could reach.

For every modelled metric with a known item count n (v2data.N_ITEMS):
  SE_delta  standard error of a score difference: binomial sqrt(p(1-p)/n) * sqrt(2(1-rho)); rho = item-level correlation of
            parent and child outcomes (0 = independent; 0.7 = typical for a fine-tuned child, an assumption: not measured here)
  p_false   P(|measured delta| > tol | true delta = 0) = 2 Phi(-tol / SE_delta): share of "moves" that are pure noise
  ceiling   Monte Carlo: true deltas = observed deltas shrunk toward their mean so that var_true = var_obs - SE^2 (moment
            deconvolution); measured = true + N(0, SE); label from the measured value; the oracle predicts the most likely label
            given the true delta. ceiling = P(oracle right). A predictor that sees only data features cannot beat it.
Output: reports/noise_ceiling.json, reports/noise_ceiling_zh.md
"""
import json, math, os, sys
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2data as V

RHOS = (0.0, 0.7)


def oracle_acc(delta_obs, se, tol, sgn, rng, reps=200):
    d = np.asarray(delta_obs, float) * sgn; mu = d.mean(); vo = d.var()
    vt = max(vo - se ** 2, 0.0); s = math.sqrt(vt / vo) if vo > 0 else 0.0
    dt = mu + (d - mu) * s
    # P(label | true) for the three classes
    pu = 1 - norm.cdf((tol - dt) / se); pd = norm.cdf((-tol - dt) / se); pf = 1 - pu - pd
    best = np.maximum(np.maximum(pu, pd), pf)
    return float(best.mean()), float(s)


def main():
    recs = V.records(True); df = V.rows(recs)
    rng = np.random.default_rng(0); out = []
    for m, g in df.groupby('metric'):
        b = V.base_metric(m)
        if b not in V.N_ITEMS or len(g) < 8:
            continue
        tol = float(g['tol'].iloc[0]); ref = float(np.nanmedian(g['ref'])); sgn = 1.0 if V.M.higher_better(m) else -1.0
        row = dict(metric=m, rows=len(g), n_items=V.N_ITEMS[b], tol=tol, ref_median=round(ref, 2), obs_sd=round(float(g['delta'].std()), 3),
                   label_up=round(float((g.y == 1).mean()), 3), label_down=round(float((g.y == -1).mean()), 3))
        for rho in RHOS:
            se = V.se_delta(m, ref, rho)
            if b in V.MEASURED_SD and rho > 0:
                se = max(se, V.MEASURED_SD[b] * math.sqrt(2))
            acc, s = oracle_acc(g['delta'].values, se, tol, sgn, rng)
            row[f'se_delta_rho{rho}'] = round(se, 3); row[f'tol_over_se_rho{rho}'] = round(tol / se, 2)
            row[f'p_false_move_rho{rho}'] = round(float(2 * norm.cdf(-tol / se)), 3)
            row[f'oracle_ceiling_rho{rho}'] = round(acc, 3); row[f'signal_share_rho{rho}'] = round(s ** 2, 3)
        out.append(row)
    tot = sum(r['rows'] for r in out)
    summ = {f'weighted_oracle_ceiling_rho{rho}': round(sum(r[f'oracle_ceiling_rho{rho}'] * r['rows'] for r in out) / tot, 3) for rho in RHOS}
    summ['rows_covered'] = tot; summ['rows_total'] = len(df)
    json.dump(dict(summary=summ, metrics=out), open(f'{V.H}/reports/noise_ceiling.json', 'w'), indent=1)
    L = ['# 噪声上限：标签本身有多少是噪声（自动生成：`noise_ceiling.py`）', '',
         'SE_Δ = 同一 benchmark 两次分数之差的标准误（二项分布，n = 题数）。ρ = 父子模型逐题对错的相关（0 = 独立；0.7 = 微调子模型的假设值，未实测）。',
         '"假涨跌" = 真实变化为 0 时，测出来超过容差的概率。"上限" = 一个知道真实变化的完美预测器能达到的涨/平/跌准确率。', '',
         f"**加权上限（覆盖 {tot} / {len(df)} 行）：ρ=0 时 {summ['weighted_oracle_ceiling_rho0.0']:.2f}，ρ=0.7 时 {summ['weighted_oracle_ceiling_rho0.7']:.2f}**", '',
         '| 指标 | 行数 | 题数 | 容差 | SE_Δ (ρ=0 / 0.7) | 容差/SE (ρ=0.7) | 假涨跌概率 (ρ=0 / 0.7) | 真实信号占观测方差 (ρ=0.7) | 上限 (ρ=0 / 0.7) |',
         '|---|---|---|---|---|---|---|---|---|']
    for r in sorted(out, key=lambda r: -r['rows']):
        L.append(f"| {r['metric']} | {r['rows']} | {r['n_items']} | {r['tol']} | {r['se_delta_rho0.0']:.2f} / {r['se_delta_rho0.7']:.2f} | {r['tol_over_se_rho0.7']:.2f} | "
                 f"{r['p_false_move_rho0.0']:.2f} / {r['p_false_move_rho0.7']:.2f} | {r['signal_share_rho0.7']:.2f} | {r['oracle_ceiling_rho0.0']:.2f} / {r['oracle_ceiling_rho0.7']:.2f} |")
    open(f'{V.H}/reports/noise_ceiling_zh.md', 'w').write('\n'.join(L) + '\n')
    print(json.dumps(summ))
    for r in sorted(out, key=lambda r: -r['rows'])[:30]:
        print(r['metric'], r['rows'], r['tol'], r['se_delta_rho0.0'], r['se_delta_rho0.7'], r['p_false_move_rho0.7'], r['oracle_ceiling_rho0.0'], r['oracle_ceiling_rho0.7'])


if __name__ == '__main__':
    main()
