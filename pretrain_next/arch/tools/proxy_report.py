#!/usr/bin/env python3
"""代理实验汇总（读 runs/<name>/log.jsonl）。每个 run 一行：最后一次 val 的各域 BPB 和均值、指定步数的 val、tok/s 中位数、
gnorm 中位 / p99 / 跳步、首个 MoE 层负载 CV、最后一次监控（嵌入行范数、增益最大值、router 范数、最大 logit、最大注意力 logit、激活 RMS 最大）。
用法: python3 proxy_report.py RUNS_DIR name1 name2 ... [--step N] [--json]
分支 run（BRANCH_FROM）只记录分叉之后的步；需要和母 run 拼起来看曲线时用 --json 输出再处理。"""
import json, sys, os, statistics as st
args = [x for x in sys.argv[1:] if not x.startswith('--')]
root, names = args[0], args[1:]
at = None
if '--step' in sys.argv: at = int(sys.argv[sys.argv.index('--step') + 1]); names = [n for n in names if n != str(at)]
rows = []
for n in names:
    f = os.path.join(root, n, 'log.jsonl')
    if not os.path.exists(f): rows.append(dict(name=n, missing=True)); continue
    tr, val, mon, skip = {}, {}, None, 0
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        e = r.get('event')
        if e is None and 'loss' in r: tr[r['step']] = r
        elif e == 'val': val[r['step']] = r
        elif e == 'mon': mon = r
        elif e == 'step_skipped': skip += 1
    if not tr: rows.append(dict(name=n, empty=True)); continue
    steps = sorted(tr); g = sorted(tr[s]['gnorm'] for s in steps)
    vs = sorted(val); vlast = val[vs[-1]] if vs else None
    vat = val.get(at) if at else None
    d = dict(name=n, last_step=steps[-1], loss_last50=round(st.mean(tr[s]['loss'] for s in steps[-5:]), 4),
             tok_s=int(st.median(tr[s]['tok_s'] for s in steps[1:]) if len(steps) > 1 else 0), gnorm_med=g[len(g) // 2], gnorm_p99=g[int(.99 * (len(g) - 1))], skipped=skip,
             cv_first_moe_last=tr[steps[-1]].get('cv_layers', [None])[0], cv_first_moe_max=max((tr[s].get('cv_layers') or [0])[0] for s in steps),
             load_max_last=tr[steps[-1]].get('load_max'),
             val_step=vs[-1] if vs else None, val=vlast['bpb'] if vlast else None, val_mean=vlast['mean'] if vlast else None,
             val_at=(vat['mean'] if vat else None))
    if mon:
        d.update(mon_step=mon['step'], emb=mon.get('emb'), gain_absmax=max(mon.get('gain_absmax', {0: 0}).values()), router_norm_first=(mon.get('router_norm') or [None])[0],
                 router_norm_last=(mon.get('router_norm') or [None])[-1], lam_max=max(mon['lam']) if mon.get('lam') else None,
                 logit_absmax=mon.get('logit_absmax'), attn_logit_absmax=max(mon.get('attn_logit_absmax') or [0]), act_rms_max=max(mon.get('act_rms') or [0]))
    rows.append(d)
if '--json' in sys.argv:
    print(json.dumps(rows, indent=1)); sys.exit()
doms = ['code_doc', 'code_py', 'edu_en', 'math', 'math_web', 'wiki_en', 'wiki_zh']
print('| run | 步 | val 均值 | ' + ' | '.join(doms) + ' | tok/s | gnorm 中位 / p99 | 跳步 | 首 MoE 层 CV 末 / 最大 | 嵌入 p50 / max / 保留行 | 增益最大 | router 范数 首 / 末 | λ 最大 | logit 最大 | 注意力 logit 最大 |')
print('|' + '---|' * (len(doms) + 13))
for d in rows:
    if d.get('missing') or d.get('empty'): print(f"| {d['name']} | (无日志) |"); continue
    v = d['val'] or {}
    e = d.get('emb') or {}
    print(f"| {d['name']} | {d['val_step']} | {d['val_mean']} | " + ' | '.join(str(v.get(k, '')) for k in doms) +
          f" | {d['tok_s']:,} | {d['gnorm_med']} / {d['gnorm_p99']} | {d['skipped']} | {d['cv_first_moe_last']} / {d['cv_first_moe_max']} | {e.get('p50')} / {e.get('max')} / {e.get('reserved')} | {d.get('gain_absmax')} | {d.get('router_norm_first')} / {d.get('router_norm_last')} | {d.get('lam_max')} | {d.get('logit_absmax')} | {d.get('attn_logit_absmax')} |")
