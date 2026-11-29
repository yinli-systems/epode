#!/usr/bin/env python3
"""7B (Saga) 训练日志事后分析：loss / gnorm / router_cv / lr / val BPB / 跳步，按步数分桶，找尖峰和平台。
用法: python3 postmortem_7b_logs.py <logs_root> > out.md   （logs_root 下有 main/ stable3/ mid41/ ... 各自的 log.jsonl）"""
import json, sys, os, statistics as st
root = sys.argv[1]
RUNS = ["main", "stable2", "stable3", "mid39", "mid39_lrB_20261116", "mid40", "mid41", "mid41B"]
def load(f):
    rows, ev = [], []
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        (ev if 'event' in r else rows).append(r)
    return rows, ev
def med(x): return st.median(x) if x else float('nan')
print("# 7B 日志事后分析（自动生成）\n")
for run in RUNS:
    f = os.path.join(root, run, "log.jsonl")
    if not os.path.exists(f): continue
    rows, ev = load(f)
    rows = [r for r in rows if 'loss' in r]
    if not rows: continue
    # dedupe by step (restarts re-log steps): keep the last occurrence
    by = {}
    for r in rows: by[r['step']] = r
    rows = [by[k] for k in sorted(by)]
    print(f"## {run}: steps {rows[0]['step']}–{rows[-1]['step']} ({len(rows)} 条记录)\n")
    starts = [e for e in ev if e.get('event') == 'start']
    for s in starts:
        a = s['args']
        print(f"- start@{s['step']}: lr={a.get('lr')} flat_lr={a.get('flat_lr')} emb_lr={a.get('emb_lr')} warmup={a.get('warmup')} steps={a.get('steps')} decay={a.get('decay_steps')} anneal {a.get('anneal_start')}->{a.get('anneal_to')} micro={a.get('micro')}x{a.get('accum')} workers={a.get('num_workers')} outer_every={a.get('outer_every')}")
    skips = [e for e in ev if e.get('event') == 'step_skipped']
    print(f"- 跳过的步（gnorm > k×EMA 守卫）: {len(skips)}" + (": " + ", ".join(f"{e['step']}(gn {e['gnorm']} / ema {e['gnorm_ema']})" for e in skips) if skips else ""))
    # spikes: gnorm > 3x running median of previous 200 records; loss > median+4*MAD of previous 200
    sp_g, sp_l = [], []
    for i in range(50, len(rows)):
        win = rows[max(0, i - 200):i]
        mg = med([w['gnorm'] for w in win]); ml = med([w['loss'] for w in win])
        mad = med([abs(w['loss'] - ml) for w in win]) or 1e-3
        if rows[i]['gnorm'] > 3 * mg: sp_g.append((rows[i]['step'], rows[i]['gnorm'], round(mg, 3)))
        if rows[i]['loss'] > ml + 6 * mad and rows[i]['loss'] > ml + 0.05: sp_l.append((rows[i]['step'], rows[i]['loss'], round(ml, 3)))
    print(f"- 记录里的 gnorm 尖峰（>3×前 200 条中位数）: {len(sp_g)} " + str(sp_g[:15]))
    print(f"- loss 尖峰（>中位数+6 MAD 且 +0.05）: {len(sp_l)} " + str(sp_l[:15]))
    nb = 12; n = len(rows); print("\n| 步数段 | lr | loss 中位 | gnorm 中位 | gnorm p99 | gnorm_ema | router_cv(MoE 第1层) | cv_mean | 其余层 cv 中位 | load_max | dead | tok/s |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for b in range(nb):
        seg = rows[b * n // nb:(b + 1) * n // nb]
        if not seg: continue
        g = sorted(r['gnorm'] for r in seg)
        oth = [med(r['cv_layers'][1:]) for r in seg if r.get('cv_layers')]
        print(f"| {seg[0]['step']}–{seg[-1]['step']} | {seg[len(seg)//2]['lr']:.2e} | {med([r['loss'] for r in seg]):.4f} | {g[len(g)//2]:.3f} | {g[min(len(g)-1, int(.99*len(g)))]:.3f} | {med([r['gnorm_ema'] for r in seg]):.3f} | {med([r.get('router_cv',0) for r in seg]):.3f} | {med([r.get('cv_mean',0) for r in seg]):.3f} | {med(oth):.3f} | {med([r.get('load_max',0) for r in seg]):.2f} | {max(r.get('dead',0) for r in seg)} | {med([r.get('tok_s',0) for r in seg]):.0f} |")
    vals = [e for e in ev if e.get('event') == 'val']
    if vals:
        vb = {}
        for v in vals: vb[v['step']] = v
        vals = [vb[k] for k in sorted(vb)]
        keys = list(vals[0]['bpb'].keys())
        sel = vals if len(vals) <= 14 else [vals[i * (len(vals) - 1) // 13] for i in range(14)]
        print("\n| val 步 | mean | " + " | ".join(keys) + " |\n|" + "---|" * (len(keys) + 2))
        for v in sel: print(f"| {v['step']} | {v['mean']:.4f} | " + " | ".join(f"{v['bpb'].get(k, float('nan')):.4f}" for k in keys) + " |")
    print()
