"""Held-out (LORO) predictions for the measured effects the predictor must reproduce -> reports/known_cases_zh.md.
Each row was predicted by a model trained WITHOUT that run. Note: the rule features were written knowing these effects,
so this table shows the rules are encoded correctly, not that they were discovered from data."""
import os, re
import pandas as pd
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
o = pd.read_csv(f'{B}/reports/oof_LORO.csv')
CASES = [
    ('KodCode 讲解型代码 SFT → HumanEval 掉', r'^sagachat:(coder1|sft3|sft4)_x24q$', ['humaneval', 'humaneval_plus']),
    ('去掉 KodCode（coder2）→ HumanEval 不掉', r'^sagachat:coder2_x24q$', ['humaneval']),
    ('长 LaTeX 数学 → 对话 GSM8K 掉', r'^sagachat:(sft3_x24q|v3mp_x24q)$', ['gsm8k_chat']),
    ('简洁 N5 数学 → 对话 GSM8K 回升', r'^sagachat:v3mc_x24q$', ['gsm8k_chat']),
    ('RoPE/θ 改动不训练 → MMLU、GSM8K 掉', r'^sagak:x24q_(tg4e6|yarn)', ['mmlu', 'gsm8k', 'mmlu_pro']),
    ('旧 K1 16k 阶段 → HumanEval 塌成 pass', r'^sagak:k1_know', ['humaneval', 'he_pass_only']),
    ('SFT 第一阶段 → MMLU 掉（小模型）', r'^epode:s1_(note|verse)', ['mmlu']),
    ('裁判挑的长 chosen → 小模型停不下来', r'^epode:qp_(note|verse|canto)$', ['stop_rate', 'loop_pct']),
    ('权重平均（soup）→ avg8 涨', r'^(pre:saga_fm_x2[4-7]q|pre:saga_mxs$|pre:canto_soup|sagak:encpt_E[12]_soup$)', ['avg8']),
    ('不平衡的事实 DPO → 不敢答', r'^sagav3k:dpo4$', ['fact_correct']),
]
L = ['# 已知案例的留一预测（LORO：预测时这个 run 不在训练集里）', '',
     '注意：规律特征是按这些已知结论写的，所以这张表说明"规律编码正确、模型会用"，不能当作模型自己从数据里发现了它们。', '',
     '| 案例 | run | 指标 | 参照 | 实际 | 实际标签 | P(涨) | P(平) | P(跌) | 预测 | 对？ |', '|---|---|---|---|---|---|---|---|---|---|---|']
hit = tot = 0
for name, rx, mets in CASES:
    s = o[o.run_id.str.contains(rx) & o.metric.isin(mets)]
    for _, x in s.iterrows():
        P = [x.ensemble_p_down, x.ensemble_p_flat, x.ensemble_p_up]; pred = ['down', 'flat', 'up'][max(range(3), key=lambda i: P[i])]
        ok = pred == x.label; hit += ok; tot += 1
        L.append(f'| {name} | {x.run_id} | {x.metric} | {x.ref:.2f} | {x.new:.2f} | {x.label} | {P[2]:.2f} | {P[1]:.2f} | {P[0]:.2f} | {pred} | {"✓" if ok else "✗"} |')
L += ['', f'合计：{hit}/{tot} 判对。']
open(f'{B}/reports/known_cases_zh.md', 'w').write('\n'.join(L) + '\n')
print(f'known cases {hit}/{tot}')
