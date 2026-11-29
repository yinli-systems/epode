#!/usr/bin/env python3
"""How well did each EXISTING loss / BPB slice track each benchmark? (history validation, CPU, read-only inputs)

Inputs (read-only):
  bench_gain_predictor/records/pretrain.jsonl   pretraining / mid / soup checkpoints with bpb_<domain> (clean held-out, eval18),
                                                bpb_val (trainer validation, partly seen) and benchmarks, per eval suite
  evalsci/raw/podM/opt/saga_chat/runs/*/log.jsonl   SFT / DPO training logs (in-domain val_loss, DPO loss)
  bench_gain_predictor/records/saga_chat.jsonl  benchmark scores of those chat runs (and their parents)
Outputs: history/loss_vs_bench.json and history/loss_vs_bench_zh.md

Two questions, inside one (eval suite, family) at a time (never across suites or families):
  A. level: Spearman rank correlation across checkpoints between -loss and the benchmark (bootstrap 90% CI)
  B. change: for every (child, parent) edge where the benchmark moved by more than its nonreg tolerance, does the loss
     move the same way (sign agreement)? Base rate for a useless signal is 0.5.
usage: <bench_gain_predictor>/.venv/bin/python loss_vs_bench.py
"""
import glob, json, math, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

B = '/path/to/Epode-Saga7B/bench_gain_predictor'
HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, B)
from bgp import metrics as M  # noqa: E402  (read-only import of the existing predictor)

LOSSES = ['bpb', 'bpb_val', 'bpb_clean_alt', 'bpb_wiki_en', 'bpb_wiki_zh', 'bpb_edu_en', 'bpb_code_py', 'bpb_code_doc', 'bpb_math', 'bpb_math_web']
BENCH = ['avg8', 'mmlu', 'mmlu_pro', 'gsm8k', 'math', 'humaneval', 'mbpp', 'ceval', 'hellaswag', 'arc_c']
# the loss slice that "should" track each benchmark if loss reflected capability
ALIGNED = {'mmlu': 'bpb_wiki_en', 'mmlu_pro': 'bpb_wiki_en', 'gsm8k': 'bpb_math', 'math': 'bpb_math', 'humaneval': 'bpb_code_py',
           'mbpp': 'bpb_code_py', 'ceval': 'bpb_wiki_zh', 'avg8': 'bpb_edu_en', 'hellaswag': 'bpb_edu_en', 'arc_c': 'bpb_edu_en'}


def load():
    rows = [json.loads(l) for l in open(f'{B}/records/pretrain.jsonl')]
    return {r['run_id']: r for r in rows}


def boot_ci(x, y, n=1000, seed=0):
    r = np.random.default_rng(seed); x, y = np.asarray(x), np.asarray(y); out = []
    for _ in range(n):
        i = r.integers(0, len(x), len(x))
        if len(set(x[i])) > 2 and len(set(y[i])) > 2:
            out.append(spearmanr(x[i], y[i]).correlation)
    return (float(np.nanpercentile(out, 5)), float(np.nanpercentile(out, 95))) if out else (float('nan'), float('nan'))


def main():
    recs = load(); res = dict(level=[], change=[], change_summary=[], sft=[])
    groups = {}
    for r in recs.values():
        groups.setdefault((r['eval_suite'], r['family']), []).append(r)
    for (suite, fam), rs in sorted(groups.items()):
        for L in LOSSES:
            for Bm in BENCH:
                pts = [(r['scores'][L], r['scores'][Bm]) for r in rs if L in r['scores'] and Bm in r['scores']]
                if len(pts) < 6:
                    continue
                x = [-p[0] for p in pts]; y = [p[1] for p in pts]
                if len(set(x)) < 3 or len(set(y)) < 3:
                    continue
                rho = spearmanr(x, y).correlation; lo, hi = boot_ci(x, y)
                res['level'].append(dict(suite=suite, family=fam, loss=L, bench=Bm, n=len(pts), rho=round(float(rho), 3), ci90=[round(lo, 3), round(hi, 3)],
                                         aligned=ALIGNED.get(Bm) == L))
        # change: parent edges inside the suite
        for L in LOSSES:
            for Bm in BENCH:
                agree = tot = flat_loss_moves = 0; ex = []
                tol = M.tol(Bm)
                for r in rs:
                    p = recs.get(r.get('parent') or '')
                    if not p or p.get('eval_suite') != suite:
                        continue
                    if not all(L in z['scores'] and Bm in z['scores'] for z in (r, p)):
                        continue
                    db = r['scores'][Bm] - p['scores'][Bm]; dl = r['scores'][L] - p['scores'][L]
                    if abs(db) <= tol:
                        continue
                    tot += 1
                    if abs(dl) < 0.003:
                        flat_loss_moves += 1
                    if (db > 0) == (dl < 0):
                        agree += 1
                    elif len(ex) < 3:
                        ex.append(f"{r['run_id']}: d{Bm} {db:+.2f}, d{L} {dl:+.4f}")
                if tot >= 4:
                    res['change'].append(dict(suite=suite, family=fam, loss=L, bench=Bm, n_moves=tot, sign_agree=round(agree / tot, 3),
                                              loss_flat_while_bench_moved=flat_loss_moves, disagree_examples=ex))
    # SFT / DPO training logs: in-domain val loss vs benchmark change
    chat = {json.loads(l)['run_id']: json.loads(l) for l in open(f'{B}/records/saga_chat.jsonl')}
    for f in sorted(glob.glob(f'{EV}/raw/podM/opt/saga_chat/runs/*/log.jsonl')):
        name = f.split('/')[-2]; ev = [json.loads(l) for l in open(f) if l.strip()]
        vl = [e['val_loss'] for e in ev if 'val_loss' in e]
        loss = [e['loss'] for e in ev if 'loss' in e and 'step' in e]
        r = chat.get(f'sagachat:{name}')
        if r is None:
            continue
        p = chat.get(r.get('parent') or '') or chat.get(r.get('chat_ref') or '')
        row = dict(run=name, stage=r.get('stage'), parent=r.get('parent'), val_loss_first=vl[0] if vl else None, val_loss_last=vl[-1] if vl else None,
                   train_loss_first=round(float(np.mean(loss[:3])), 4) if loss else None, train_loss_last=round(float(np.mean(loss[-3:])), 4) if loss else None)
        for Bm in ('mmlu', 'humaneval', 'gsm8k', 'gsm8k_chat', 'ifeval_ps', 'avg8', 'mbpp'):
            if p and Bm in r['scores'] and Bm in p['scores']:
                row['d_' + Bm] = round(r['scores'][Bm] - p['scores'][Bm], 2)
        res['sft'].append(row)
    df = pd.DataFrame(res['level'])
    json.dump(res, open(f'{HERE}/loss_vs_bench.json', 'w'), indent=1, ensure_ascii=False)
    write_md(res, df)


def write_md(res, df):
    L = ['# 历史验证：现有 loss / BPB 能不能反映 benchmark（自动生成：`history/loss_vs_bench.py`）', '',
         '只在同一个评测套件、同一个模型家族内部比较。ρ = Spearman 秩相关（-loss 对 benchmark，越接近 1 越好），括号是 bootstrap 90% 区间。', '']
    # headline: aligned slice per benchmark, per group
    L += ['## A. 水平：对口的 BPB 切片 vs benchmark（每组 checkpoint 数 n）', '', '| 套件 / 家族 | benchmark | 对口切片 | n | ρ | 90% 区间 | 最好的切片（ρ） |', '|---|---|---|---|---|---|---|']
    for (s, f, b), g in df.groupby(['suite', 'family', 'bench']):
        al = g[g.aligned]
        best = g.sort_values('rho', ascending=False).iloc[0]
        if al.empty:
            continue
        a = al.iloc[0]
        L.append(f"| {s} / {f} | {b} | {a['loss']} | {a['n']} | {a['rho']:+.2f} | [{a['ci90'][0]:+.2f}, {a['ci90'][1]:+.2f}] | {best['loss']} ({best['rho']:+.2f}) |")
    L += ['', '## B. 变化：benchmark 真的变了（超过 nonreg 容差）时，loss 的方向对不对', '',
          '0.5 = 和抛硬币一样。"loss 几乎没动" = |Δloss| < 0.003（nonreg 的 bpb 容差）但 benchmark 超过容差地变了。', '',
          '| 套件 / 家族 | loss | benchmark | 变动次数 | 方向一致率 | loss 几乎没动 | 反例 |', '|---|---|---|---|---|---|---|']
    for c in sorted(res['change'], key=lambda c: (c['suite'], c['family'], c['bench'], c['loss'])):
        if c['loss'] not in ('bpb', 'bpb_val', ALIGNED.get(c['bench'])):
            continue
        L.append(f"| {c['suite']} / {c['family']} | {c['loss']} | {c['bench']} | {c['n_moves']} | {c['sign_agree']:.2f} | {c['loss_flat_while_bench_moved']} | {'; '.join(c['disagree_examples'][:2])} |")
    L += ['', '## C. 后训练：训练日志里的 loss vs benchmark 变化（Saga 对话线，pod M）', '',
          '| run | 阶段 | val loss 首→末 | train loss 首→末 | ΔMMLU | ΔHumanEval | ΔGSM8K | Δ对话GSM8K | ΔIFEval |', '|---|---|---|---|---|---|---|---|---|']
    for r in res['sft']:
        vl = f"{r['val_loss_first']:.3f}→{r['val_loss_last']:.3f}" if r['val_loss_first'] is not None else '—'
        tl = f"{r['train_loss_first']:.3f}→{r['train_loss_last']:.3f}" if r['train_loss_first'] is not None else '—'
        g = lambda k: f"{r[k]:+.2f}" if k in r else '—'
        L.append(f"| {r['run']} | {r['stage']} | {vl} | {tl} | {g('d_mmlu')} | {g('d_humaneval')} | {g('d_gsm8k')} | {g('d_gsm8k_chat')} | {g('d_ifeval_ps')} |")
    open(f'{HERE}/loss_vs_bench_zh.md', 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
