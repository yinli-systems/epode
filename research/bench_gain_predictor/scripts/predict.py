"""CLI: describe a dataset / mix + stage -> P(up / flat / down) for every benchmark the reference model was measured on.

Examples
  # replay a historical case honestly (model refitted WITHOUT that run, then compared with what really happened)
  .venv/bin/python scripts/predict.py --case sagachat:coder1_x24q
  # new SFT mix on Saga x24q, described by hand
  .venv/bin/python scripts/predict.py --family saga7b --stage sft --parent sagachat:x24q --chat-ref sagachat:tf_x24q_F3 \
      --mix dom_math=0.5,math_concise=0.4,dom_code=0.3,code_kod=0.3,replay_share=0.2 --hp lr=1e-4,emb_lr=1e-4,steps=400
  # same but featurize a real jsonl file (heuristics are printed; override any with --mix)
  .venv/bin/python scripts/predict.py --family saga7b --stage sft --parent sagachat:x24q --data /path/new_sft.jsonl
  # merge
  .venv/bin/python scripts/predict.py --family saga7b --stage merge --merge sagachat:dpo3m_x24q:0.5,sagachat:chat3_x24q:0.5
  --json  prints machine-readable output; --all  shows every metric, not only the headline ones.
"""
import sys, os, json, pickle, argparse, copy
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bgp import data as D, models as MD, metrics as M
from bgp.featurize import featurize

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE_ZH = {'r_kodcode_he': 'KodCode 式讲解型代码 → HumanEval 掉（coder1 对 coder2：35.4→27.4）',
           'r_longmath_gsmchat': '长 LaTeX 数学 → 对话 GSM8K 掉 3–5', 'r_concise_gsmchat': '简洁数学（N5）→ 对话 GSM8K 涨',
           'r_rope': 'RoPE/θ 改动 → MMLU −3 / GSM8K −9（不训练时）', 'r_lc_code': '长上下文/预训练文本阶段 → 代码塌成 `pass`（旧 K1）',
           'r_sft1_mmlu': '从 base 做第一轮 SFT → MMLU 掉（Note −3.6，Verse −1.7）',
           'r_longchosen_stop': '裁判挑的长回答 → 小模型停不下来、复读', 'r_soup': '权重平均 → avg8 约 +1、补回 MMLU/HE',
           'r_merge_gap': '平均对象在这一项上更好/更差', 'r_soup_parent': '在 soup 上继续训练会先丢掉 soup 加成',
           'r_dpo_imbalance': '不平衡的事实类 DPO → 拒答', 'r_antirep': '在线反复读偏好对 → 循环/写到上限减少',
           'r_if': '指令遵循（已核对）数据 → IFEval 涨', 'r_mathdpo': '数学过重的 DPO → 对话 GSM8K 掉',
           'r_prune': '专家剪枝 → 全面下降，代码最多', 'r_shortchosen_if': '偏好对里 chosen 普遍更短 → 写得太少，IFEval/多轮约束掉', 'r_post_know': '后训练对 MMLU 只会持平或下降'}


def kv(s):
    out = {}
    for part in (s or '').split(','):
        if '=' in part:
            k, v = part.split('=', 1)
            try: out[k.strip()] = float(v)
            except ValueError: out[k.strip()] = v.strip()
    return out


def confidence_table():
    p = f'{B}/reports/validation.json'
    if not os.path.exists(p): return {}
    v = json.load(open(p)); s = v['schemes'].get('LORO') or next(iter(v['schemes'].values()))
    out = {}
    for m, d in s['per_metric'].items():
        e, b = d['ens'], d['base']
        skill = 1 - e['brier'] / b['brier'] if b.get('brier') else 0
        lvl = '高' if (e['n'] >= 25 and e['acc'] >= 0.75 and skill > 0.15) else '中' if (e['n'] >= 12 and e['acc'] >= 0.6) else '低'
        out[m] = dict(n=e['n'], acc=e['acc'], skill=skill, level=lvl)
    return out


def predict_rows(model, cols, recs, r):
    recs = dict(recs); recs[r['run_id']] = r
    df = D.add_rules(D.build_rows(recs, only={r['run_id']}, predict=True)).reset_index(drop=True)
    if df.empty: sys.exit('no metrics: the parent / chat-ref has no scores in the same eval_suite')
    X = D.design(df, cols)
    P = model.predict_proba(df, X); mu = model.predict_mu(X)
    df['p_down'], df['p_flat'], df['p_up'] = P[:, 0], P[:, 1], P[:, 2]
    df['exp_delta'] = mu * df['tol'] * np.where([M.higher_better(m) for m in df['metric']], 1, -1)
    rc = [c for c in df.columns if c.startswith('r_')]
    df['rules'] = [', '.join(c for c in rc if abs(row[c]) > 1e-9) for _, row in df[rc].iterrows()]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case'); ap.add_argument('--family', default='saga7b'); ap.add_argument('--stage', default='sft')
    ap.add_argument('--parent'); ap.add_argument('--chat-ref'); ap.add_argument('--merge'); ap.add_argument('--suite')
    ap.add_argument('--mix'); ap.add_argument('--hp'); ap.add_argument('--data'); ap.add_argument('--json', action='store_true')
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    recs = D.load_records()
    truth = None
    if a.case:
        if a.case not in recs: sys.exit(f'unknown run {a.case}')
        r = copy.deepcopy(recs[a.case]); truth = r['scores']
        # honest replay: refit without this run (its rows are removed from training)
        train = D.add_rules(D.build_rows({k: v for k, v in recs.items()})).reset_index(drop=True)
        train = train[train.run_id != a.case].reset_index(drop=True)
        X = D.design(train); cols = list(X.columns)
        print(f'refitting without {a.case} ({len(train)} rows)…', file=sys.stderr)
        model = MD.Ensemble().fit(train, X)
        r = dict(r); r['scores'] = {}
    else:
        pk = pickle.load(open(f'{B}/models/ensemble.pkl', 'rb')); model, cols = pk['model'], pk['cols']
        data = {}
        if a.data:
            kind, f = featurize(a.data); data.update(f)
            print(f'featurized {a.data} as {kind}: ' + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in f.items()}, ensure_ascii=False), file=sys.stderr)
        data.update(kv(a.mix))
        hp = kv(a.hp)
        mp = None
        if a.merge:
            mp = []
            for part in a.merge.split(','):
                rid, w = part.rsplit(':', 1); mp.append([rid, float(w)])
        parent = a.parent or (max(mp, key=lambda t: t[1])[0] if mp else None)
        if parent not in recs: sys.exit(f'--parent must be a known run_id (got {parent}); see records/*.jsonl')
        suite = a.suite or recs[parent].get('eval_suite')
        r = dict(run_id='new:candidate', family=a.family, line=recs[parent].get('line'), eval_suite=suite, stage=a.stage,
                 parent=None if mp else parent, merge_parents=mp, chat_ref=a.chat_ref, scores={}, data=data, hp=hp, notes='CLI')
    df = predict_rows(model, cols, recs, r)
    if truth:
        df['true_new'] = df['metric'].map(truth)
        z = (df['true_new'] - df['ref']) / df['tol'] * np.where([M.higher_better(m) for m in df['metric']], 1, -1)
        df['truth'] = np.where(z > 1, 'up', np.where(z < -1, 'down', 'flat'))
    conf = confidence_table()
    df['conf'] = df['metric'].map(lambda m: conf.get(m, {}).get('level', '低'))
    if not a.all: df = df[df['metric'].isin(M.HEADLINE) | df['metric'].str.startswith('ev2_')]
    df = df.sort_values('metric', key=lambda s: s.map(lambda m: M.HEADLINE.index(m) if m in M.HEADLINE else 99))
    if a.json:
        print(df[['metric', 'ref', 'p_up', 'p_flat', 'p_down', 'exp_delta', 'conf', 'rules'] + (['true_new', 'truth'] if truth else [])].to_json(orient='records', force_ascii=False))
        return
    print(f"\n{'指标':<16}{'参照':>8}{'P(涨)':>8}{'P(平)':>8}{'P(跌)':>8}{'预计Δ':>8}  可信度" + ('   实际' if truth else ''))
    for _, x in df.iterrows():
        line = f"{x['metric']:<16}{x['ref']:>8.2f}{x['p_up']:>8.2f}{x['p_flat']:>8.2f}{x['p_down']:>8.2f}{x['exp_delta']:>+8.2f}  {x['conf']}"
        if truth and x['true_new'] == x['true_new']:
            pred = ['down', 'flat', 'up'][int(np.argmax([x['p_down'], x['p_flat'], x['p_up']]))]
            line += f"   {x['true_new']:.2f} ({x['truth']}{' ✓' if pred == x['truth'] else ' ✗'})"
        print(line)
    act = sorted({c for s in df['rules'] for c in s.split(', ') if c})
    if act:
        print('\n触发的已知规律：'); [print('  -', RULE_ZH.get(c, c)) for c in act]
    pr = 1.0
    for _, x in df.iterrows(): pr *= (1 - x['p_down'])
    print(f"\n所有列出的指标都不退步（nonreg 通过）的近似概率：{pr:.2f}（按各指标独立相乘，偏保守）")


if __name__ == '__main__':
    main()
