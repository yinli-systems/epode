"""reports/validation.json -> reports/validation_zh.md (simple Chinese tables)."""
import json, os, sys
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
v = json.load(open(f'{B}/reports/validation.json'))
NAME = {'always_flat': '永远猜"持平"', 'base_rate': '按阶段×指标类的历史频率', 'rules_only': '只用已知规律', 'logreg': '正则化逻辑回归',
        'gbr_ordinal': '单调梯度提升（有序）', 'prior_gbr': '规律先验 + 梯度提升残差', 'gb_classifier': '梯度提升分类', 'ensemble': '集成（最终模型）'}
SCH = {'LORO': '留一个训练阶段（run）', 'LOFO': '留一个模型家族（Note / Verse / Canto / Saga）', 'LOLO': '留一条实验线（例如整条 epode_ev2）'}
GZH = {'knowledge': '知识（MMLU 等）', 'zh_knowledge': '中文知识（CMMLU/C-Eval）', 'commonsense': 'avg8 及其子项', 'math': '数学（8-shot/MATH）',
       'math_chat': '对话 GSM8K', 'code': '代码', 'ifeval': '指令遵循', 'multiturn': '多轮约束（MTC/Multi-IF）', 'chat_judge': '裁判打分',
       'stop': '停止 / 写到上限', 'repeat': '复读 / 循环', 'longctx': '长上下文', 'lm': 'BPB', 'other': '其他'}
f = lambda x: '—' if x is None or x != x else f'{x:.2f}'
L = [f"# 验证结果（自动生成，{v['n_rows']} 行 = {v['n_transitions']} 个训练阶段 × 各自测过的指标，{v['n_features']} 个特征）", '',
     f"标签分布：{v['class_balance']}（up = 超过 nonreg 容差变好，down = 超过容差变差，flat = 在容差内）", '',
     '指标说明：准确率越高越好；Brier（三类平方误差之和，0 最好，永远猜持平约 0.6）越低越好；ECE（校准误差）越低越好；'
     '方向准确率 = 真实结果不是"持平"时，模型判断涨/跌方向对的比例。', '']
for sch, d in v['schemes'].items():
    L += [f'## {sch}：{SCH.get(sch, sch)}', '', '| 模型 | 准确率 | Brier | log loss | ECE | 方向准确率 |', '|---|---|---|---|---|---|']
    for n, s in d['models'].items():
        L.append(f"| {NAME.get(n, n)} | {f(s['acc'])} | {f(s['brier'])} | {f(s['logloss'])} | {f(s['ece'])} | {f(s['sign_acc'])} |")
    L += ['', '### 按指标类（集成 vs 历史频率）', '', '| 指标类 | 行数 | 准确率 | Brier | 历史频率的 Brier | 提升 |', '|---|---|---|---|---|---|']
    for g, s in sorted(d['per_group'].items(), key=lambda t: -t[1]['ens']['n']):
        e, b = s['ens'], s['base']; sk = 1 - e['brier'] / b['brier'] if b['brier'] else 0
        L.append(f"| {GZH.get(g, g)} | {e['n']} | {f(e['acc'])} | {f(e['brier'])} | {f(b['brier'])} | {sk:+.0%} |")
    L += ['', '### 按模型家族', '', '| 家族 | 行数 | 准确率 | Brier | 历史频率的 Brier |', '|---|---|---|---|---|']
    for g, s in sorted(d['per_family'].items(), key=lambda t: -t[1]['ens']['n']):
        L.append(f"| {g} | {s['ens']['n']} | {f(s['ens']['acc'])} | {f(s['ens']['brier'])} | {f(s['base']['brier'])} |")
    L += ['', '### 按阶段', '', '| 阶段 | 行数 | 准确率 | Brier | 历史频率的 Brier |', '|---|---|---|---|---|']
    for g, s in sorted(d['per_stage'].items(), key=lambda t: -t[1]['ens']['n']):
        L.append(f"| {g} | {s['ens']['n']} | {f(s['ens']['acc'])} | {f(s['ens']['brier'])} | {f(s['base']['brier'])} |")
    if sch == 'LORO':
        L += ['', '### 每个 benchmark 的可信度（LORO，集成）', '',
              '可信度：高 = 行数 ≥25、准确率 ≥0.75 且比历史频率的 Brier 好 15% 以上；中 = 行数 ≥12 且准确率 ≥0.6；其余为低。', '',
              '| 指标 | 行数 | 准确率 | Brier | 历史频率准确率 | 永远猜持平准确率 | 可信度 |', '|---|---|---|---|---|---|---|']
        for m, s in sorted(d['per_metric'].items(), key=lambda t: -t[1]['ens']['n']):
            e, b, fl = s['ens'], s['base'], s['flat']
            sk = 1 - e['brier'] / b['brier'] if b['brier'] else 0
            lvl = '高' if (e['n'] >= 25 and e['acc'] >= 0.75 and sk > 0.15) else '中' if (e['n'] >= 12 and e['acc'] >= 0.6) else '低'
            L.append(f"| {m} | {e['n']} | {f(e['acc'])} | {f(e['brier'])} | {f(b['acc'])} | {f(fl['acc'])} | {lvl} |")
        L += ['', '### 校准（集成，LORO）：预测概率 vs 实际频率', '', '| 类别 | 概率区间 | 行数 | 平均预测概率 | 实际发生比例 |', '|---|---|---|---|---|']
        for c in d['calibration']:
            L.append(f"| {c['cls']} | {c['bin']} | {c['n']} | {f(c['mean_p'])} | {f(c['freq'])} |")
    L.append('')
open(f'{B}/reports/validation_zh.md', 'w').write('\n'.join(L))
print('wrote reports/validation_zh.md')
