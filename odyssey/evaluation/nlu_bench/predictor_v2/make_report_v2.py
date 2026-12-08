#!/usr/bin/env python3
"""reports/v2_validation.json + noise_ceiling.json + prospective_v1.json -> reports/v2_validation_zh.md"""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); R = f'{H}/reports'
v = json.load(open(f'{R}/v2_validation.json')); nc = json.load(open(f'{R}/noise_ceiling.json'))['summary']
L = ['# 预测器 v2 验证（自动生成：`make_report_v2.py`）', '',
     f"{v['n_rows']} 行（{v['n_runs']} 个训练阶段 × 各自测过的指标），其中 v1 之后的新行 {v['n_new_rows']}。", '',
     '准确率 = 涨/平/跌三类判对的比例；方向 = 真实不是持平时，涨跌方向判对的比例；Brier 越低越好。', '',
     '## 1. 分类：v2 vs v1 vs 基线', '', '| 验证方式 | 行数 | 永远持平 | 历史频率 | v1 | v2（校准后） | v1+v2 平均 | v2 方向 | v1 方向 |', '|---|---|---|---|---|---|---|---|---|']
for s in ('LORO', 'LOFO'):
    c = v['schemes'][s].get('common_rows_with_v1')
    if c:
        L.append(f"| {s}（v1 也有的行） | {c['n']} | {c['always_flat']['acc']:.3f} | {c['base_rate']['acc']:.3f} | {c['v1']['acc']:.3f} | {c['v2']['acc']:.3f} | "
                 f"{c['v1_v2_average']['acc']:.3f} | {c['v2']['sign_acc']:.3f} | {c['v1']['sign_acc']:.3f} |")
p = v['schemes']['PROSPECTIVE']; pc = p['classification']
L.append(f"| 前瞻（新 run，只用旧数据训练） | {pc['v2']['n']} | {pc['always_flat']['acc']:.3f} | {pc['base_rate']['acc']:.3f} | {p['v1_saved_model']['acc']:.3f} | {pc['v2']['acc']:.3f} | — | {pc['v2']['sign_acc']:.3f} | — |")
L += ['', 'Brier：', '', '| 验证方式 | 历史频率 | v1 | v2 | v1+v2 平均 |', '|---|---|---|---|---|']
for s in ('LORO', 'LOFO'):
    c = v['schemes'][s].get('common_rows_with_v1')
    if c:
        L.append(f"| {s} | {c['base_rate']['brier']:.3f} | {c['v1']['brier']:.3f} | {c['v2']['brier']:.3f} | {c['v1_v2_average']['brier']:.3f} |")
L.append(f"| 前瞻 | {pc['base_rate']['brier']:.3f} | {p['v1_saved_model']['brier']:.3f} | {pc['v2']['brier']:.3f} | — |")
L += ['', f"噪声上限（`noise_ceiling_zh.md`）：知道真实变化的完美预测器，ρ=0 时 {nc['weighted_oracle_ceiling_rho0.0']:.2f}，ρ=0.7 时 {nc['weighted_oracle_ceiling_rho0.7']:.2f}。", '',
      '## 2. 回归：预计变化和区间（z = 变化 ÷ nonreg 容差，方向统一成越大越好）', '',
      '| 验证方式 | MAE(z)：猜 0 | MAE：阶段×类均值 | MAE：v2 | Spearman：阶段×类均值 | Spearman：v2 | 80% 区间覆盖 | 90% 区间覆盖 | 80% 区间宽（z） |', '|---|---|---|---|---|---|---|---|---|']
for s in ('LORO', 'LOFO', 'PROSPECTIVE'):
    r = v['schemes'][s]['regression']
    L.append(f"| {s} | {r['zero']['mae_z']:.2f} | {r['stage_group_mean']['mae_z']:.2f} | {r['v2']['mae_z']:.2f} | {r['stage_group_mean']['spearman']:.2f} | {r['v2']['spearman']:.2f} | "
             f"{r['v2'].get('cover80', float('nan')):.2f} | {r['v2'].get('cover90', float('nan')):.2f} | {r['v2'].get('width80_z', float('nan')):.1f} |")
cm = v['schemes']['LORO']['clear_moves']
L += ['', f"明显变化（|z| > 2，{cm['n']} 行）的方向：v2 {cm['v2_sign']:.2f}，阶段×类均值 {cm['stage_group_mean_sign']:.2f}（LORO）。", '',
      '## 3. 按指标类（LORO，v2）', '', '| 类 | 行数 | v2 准确率 | 历史频率 | Spearman | 80% 覆盖 | 80% 区间宽（z） |', '|---|---|---|---|---|---|---|']
for g, d in sorted(v['schemes']['LORO']['by_group'].items(), key=lambda t: -t[1]['v2'].get('n', 0)):
    if not d['v2']:
        continue
    L.append(f"| {g} | {d['v2']['n']} | {d['v2']['acc']:.2f} | {d['base']['acc']:.2f} | {d['reg']['spearman'] if d['reg']['spearman'] is not None else float('nan'):.2f} | "
             f"{d['reg'].get('cover80', float('nan')):.2f} | {d['reg'].get('width80_z', float('nan')):.1f} |")
L += ['', '## 4. 按家族（LOFO = 这个家族完全没见过）', '', '| 家族 | 行数 | v2 | 历史频率 | Spearman | 80% 覆盖 |', '|---|---|---|---|---|---|']
for g, d in sorted(v['schemes']['LOFO']['by_family'].items(), key=lambda t: -t[1]['v2'].get('n', 0)):
    if d['v2']:
        L.append(f"| {g} | {d['v2']['n']} | {d['v2']['acc']:.2f} | {d['base']['acc']:.2f} | {d['reg']['spearman'] if d['reg']['spearman'] is not None else float('nan'):.2f} | {d['reg'].get('cover80', float('nan')):.2f} |")
h = v['loss_delta_hypothesis']
L += ['', '## 5. 假设检验：loss 变化当特征（预训练套件里有 BPB 切片的行）', '',
      f"{h.get('n_rows')} 行、{h.get('n_runs')} 个 run（{h.get('suites')}），LORO。", '', '| 特征 | 准确率 | 方向 | Spearman |', '|---|---|---|---|']
for k in ('mix_features', 'mix+loss_deltas', 'loss_deltas_only'):
    if k in h:
        L.append(f"| {k} | {h[k]['cls']['acc']:.3f} | {h[k]['cls']['sign_acc']:.3f} | {h[k]['reg']['spearman']:.3f} |")
L += ['', '注意：这里的 loss 是**同一个阶段结束时**的 BPB 变化（不是"短跑之后"的探针），而且是旧的 7 个 BPB 切片，不是新套件的探针。新探针的这个检验要等 GPU 打分。']
open(f'{R}/v2_validation_zh.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
