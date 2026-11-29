#!/usr/bin/env python3
"""代理网格分析（第 2 版协议）：同 token 和同算力两种对照 + 收敛曲线 + 稳定性闸门。

每个"臂" = 一个主 run（WSD H=2000，最后 400 步衰减）+ 一个分支 run（主 run 第 800 步分叉，H=1000，衰减 200 步），名字为 NAME 和 NAME_h1000。
- 同 token：两个 H 的衰减终点 val BPB（0.26B / 0.52B token）。
- 同算力：FLOPs/token 由配置算（grid_flagship.flops_tok：6×激活含 head + 注意力），每个臂两点 (C1,BPB1)、(C2,BPB2)，
  在 log C 上线性插值 / 外推到目标算力 C*（默认 = 参照臂的 C2）；超出 [C1,C2] 的标"外推"。
- 收敛：stable 段每 200 步的 val（衰减前），给出"达到参照臂第 1000 步 stable BPB 所需 token"。
- 稳定性（STABILITY_PLAN 的闸门，代理版）：跳步数、loss 尖峰数（> 前 20 条中位数 + 0.05 且 > 6 MAD）、gnorm 中位 / p99、
  gnorm_ema 漂移（stable 段末 / 第 500 步）、首 MoE 层 CV 最大、增益最大、注意力 logit 最大、λ 最大、残差 RMS 最大（最后一次 mon）。
用法: python3 proxy_analyze.py RUNS_DIR --ref W1_lr30 ARM1 ARM2 ... [--json]
"""
import json, math, os, sys, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_flagship import flops_tok

TOK_STEP = 64 * 4096
DOMS = ['code_doc', 'code_py', 'edu_en', 'math', 'math_web', 'wiki_en', 'wiki_zh']

def load(root, name):
    f = os.path.join(root, name, 'log.jsonl')
    if not os.path.exists(f): return None
    tr, val, mons, skip, start = {}, {}, [], 0, None
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        e = r.get('event')
        if e is None and 'loss' in r: tr[r['step']] = r
        elif e == 'val': val[r['step']] = r
        elif e == 'mon': mons.append(r)
        elif e == 'step_skipped': skip += 1
        elif e == 'start' and start is None: start = r
    return dict(tr=tr, val=val, mons=mons, skip=skip, start=start)

def spikes(tr):
    s = sorted(tr); L = [tr[k]['loss'] for k in s]; n = 0
    for i in range(20, len(L)):
        w = L[i - 20:i]; m = st.median(w); mad = st.median(abs(x - m) for x in w) or 1e-6
        if L[i] > m + 0.05 and L[i] > m + 6 * mad: n += 1
    return n

def arm(root, name):
    M = load(root, name); B = load(root, name + '_h1000')
    if not M or not M['start']: return dict(name=name, missing=True)
    cfg = json.load(open(M['start']['args']['cfg'])); F = flops_tok(cfg)
    steps_main = M['start']['args']['steps']
    v2 = M['val'].get(steps_main); v1 = B['val'].get(1000) if B else None
    stable = {s: v['mean'] for s, v in M['val'].items() if s <= steps_main - M['start']['args']['decay_steps']}
    tr = M['tr']; ks = sorted(tr)
    g = sorted(tr[k]['gnorm'] for k in ks) if ks else [0]
    ema = lambda s: min((abs(k - s), tr[k]['gnorm_ema']) for k in ks)[1] if ks else None
    last_stable = steps_main - M['start']['args']['decay_steps']
    mon = M['mons'][-1] if M['mons'] else {}
    d = dict(name=name, lr=M['start']['args']['lr'], cfg=os.path.basename(M['start']['args']['cfg']), gflop_tok=F / 1e9,
             params=M['start'].get('params'), active=M['start'].get('report', {}).get('active_with_head'),
             last_step=ks[-1] if ks else 0, done=bool(v2),
             bpb_h2000=v2['mean'] if v2 else None, bpb_h1000=v1['mean'] if v1 else None,
             dom_h2000=v2['bpb'] if v2 else None, dom_h1000=v1['bpb'] if v1 else None, stable=stable,
             tok_s=int(st.median(tr[k]['tok_s'] for k in ks[5:])) if len(ks) > 5 else None,
             skipped=M['skip'] + (B['skip'] if B else 0), spikes=spikes(tr), gnorm_med=g[len(g) // 2], gnorm_p99=g[int(.99 * (len(g) - 1))],
             gnorm_ema_drift=(ema(last_stable) / ema(500)) if ks and ks[-1] >= last_stable else None,
             cv_first_max=max((tr[k].get('cv_layers') or [0])[0] for k in ks[20:]) if len(ks) > 20 else None,
             cv_mean_last=tr[ks[-1]].get('cv_mean') if ks else None,
             gain_max=max((mon.get('gain_absmax') or {0: 0}).values()), attn_logit_max=max(mon.get('attn_logit_absmax') or [0]),
             lam_max=max(mon.get('lam') or [0]), act_rms_max=max(mon.get('act_rms') or [0]), emb_max=(mon.get('emb') or {}).get('max'))
    return d

def at_compute(d, Cstar):
    if not (d.get('bpb_h1000') and d.get('bpb_h2000')): return None, None, None
    F = d['gflop_tok'] * 1e9; C1, C2 = F * 1000 * TOK_STEP, F * 2000 * TOK_STEP
    x = math.log(Cstar / C1) / math.log(C2 / C1)
    out = d['bpb_h1000'] + (d['bpb_h2000'] - d['bpb_h1000']) * x
    dom = {k: d['dom_h1000'][k] + (d['dom_h2000'][k] - d['dom_h1000'][k]) * x for k in DOMS}
    return out, dom, ('外推' if x > 1.001 or x < -0.001 else '')

def main():
    a = [x for x in sys.argv[1:]]
    root = a[0]; ref = a[a.index('--ref') + 1] if '--ref' in a else None
    names = [x for x in a[1:] if not x.startswith('--') and x != ref]
    if ref: names = [ref] + names
    R = [arm(root, n) for n in names]
    R = [r for r in R if not r.get('missing')]
    rr = next((r for r in R if r['name'] == ref), R[0])
    Cstar = rr['gflop_tok'] * 1e9 * 2000 * TOK_STEP
    thr = rr['stable'].get(1000)
    for r in R:
        r['bpb_matched_c'], r['dom_matched_c'], r['matched_note'] = at_compute(r, Cstar)
        # tokens (stable curve) to reach the ref's step-1000 stable BPB, linear interpolation between val points
        r['tok_to_ref1000'] = None
        if thr:
            pts = sorted(r['stable'].items())
            for (s0, b0), (s1, b1) in zip(pts, pts[1:]):
                if b0 > thr >= b1:
                    r['tok_to_ref1000'] = (s0 + (s1 - s0) * (b0 - thr) / (b0 - b1)) * TOK_STEP; break
    if '--json' in a:
        print(json.dumps(dict(Cstar=Cstar, ref=rr['name'], arms=R), indent=1)); return
    print(f"目标算力 C* = {Cstar:.3e} FLOPs（= {rr['name']} 的 H2000）；参照 stable 第 1000 步 BPB = {thr}")
    print('| 臂 | LR | GFLOP/token | BPB H1000 | BPB H2000（同 token） | 同算力 BPB | 相对参照 | 到达参照 1000 步 stable 的 token（M） | 跳步 / 尖峰 | gnorm 中位 / p99 | gnorm_ema 漂移 | 首 MoE CV 最大 | 增益最大 | 注意力 logit 最大 | λ 最大 | 残差 RMS 最大 | tok/s（代理，4 个并行） |')
    print('|' + '---|' * 17)
    for r in R:
        f = lambda x, n=4: ('—' if x is None else (f'{x:.{n}f}' if isinstance(x, float) else str(x)))
        rel = (r['bpb_matched_c'] - rr['bpb_matched_c']) if (r['bpb_matched_c'] and rr['bpb_matched_c']) else None
        tt = f"{r['tok_to_ref1000'] / 1e6:.0f}" if r['tok_to_ref1000'] else '—'
        print(f"| {r['name']} | {r['lr']} | {r['gflop_tok']:.3f} | {f(r['bpb_h1000'])} | {f(r['bpb_h2000'])} | {f(r['bpb_matched_c'])}{r['matched_note'] or ''} | "
              f"{('%+.4f' % rel) if rel is not None else '—'} | {tt} | {r['skipped']} / {r['spikes']} | {r['gnorm_med']} / {r['gnorm_p99']} | {f(r['gnorm_ema_drift'], 2)} | "
              f"{r['cv_first_max']} | {r['gain_max']} | {r['attn_logit_max']} | {r['lam_max']} | {r['act_rms_max']} | {r['tok_s']} |")
    print()
    print('| 臂 | 同算力各域 BPB: ' + ' | '.join(DOMS) + ' |')
    print('|' + '---|' * (len(DOMS) + 1))
    for r in R:
        if r['dom_matched_c']:
            print(f"| {r['name']} | " + ' | '.join(f"{r['dom_matched_c'][k]:.4f}" for k in DOMS) + ' |')

if __name__ == '__main__':
    main()
