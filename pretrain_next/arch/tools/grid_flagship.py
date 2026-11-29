#!/usr/bin/env python3
"""旗舰形状网格（d 2048–3584，激活约 2.4–2.6B）：全尺寸配置 + 按固定规则缩小的代理配置 + 预测吞吐 / 显存 / 500B 天数。

参数公式和 kf12_model.parameter_report 相同（复用 shape_calc.report）。
代理映射规则（所有组合同一个规则，保持被测的结构比例）：
  宽度 ×1/2（d、dense_ff、exp_ff、shared_ff；head_dim 固定 128，所以头数 ×1/2，n_kv ×1/2 —— GQA 比例不变），
  深度 ×1/3（全尺寸层数都取 3 的倍数、前 3 层 dense → 代理 1 层 dense，比例精确），
  专家个数、top-k、窗口、全局层间隔、vocab 不变。
  => 代理的 trunk 激活参数 ≈ 全尺寸的 1/12（各组合之间的比例保持），head（65,536 × d）只缩小 1/2，
     所以代理的 head 占比更大 —— 比较时用"同算力"（FLOPs，含 head 和注意力）插值，同时报告"同 token"。

吞吐预测（不是测量）：tok/s = 2 卡 × 有效 FLOP/s(d) / FLOP/token；有效 FLOP/s 由 epic_lab 在同一天、同一套栈上实测的
  3 个全尺寸形状反推（/opt/pretrain_next/epic_lab_20261129/status.py，20 步，各 1 次）：
    d2048 L27 64×1408 k6 sh2816 nd1 → 137,594；d2560 L28 56×1280 k4 sh2560 → 131,644；d3072 L26 44×1408 k3 sh1536 → 134,111（tangent 形状）
  再乘专家粒度系数（bench 半深度实测：exp_ff/d 每减半 −16.9%，每加倍 +2.2%）和层数系数（启动受限：每层固定开销，按 bench 第 10 轮
  "每步 ~5,800 个小空隙"估 —— 层数多 10% 约慢 2%，这个系数是猜的，标注为猜测）。误差估计 ±10%，**必须由吞吐线实测替换**。
显存（每卡，双卡切分，micro 8 × 4k）：9 B/param × 总参数 + 112 GB（epic 三个形状实测峰值减去 9 B/param 后分别是 111 / 111 / 113 GB，基本不随形状变）。
用法: python3 grid_flagship.py [--write]   （--write 把 JSON 写到 ../configs/grid/）
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shape_calc import report

def mk(d, L, ne, k, ff, sh, nd=3, nkv=None, v=65536, ge=4, win=1024, dff=None):
    nh = d // 128
    if nkv is None:
        nkv = 4 if nh % 4 == 0 else (6 if nh % 6 == 0 else 7)
    return dict(vocab=v, d=d, n_layer=L, n_head=nh, n_kv=nkv, head_dim=128, n_dense=nd, dense_ff=dff or 3 * d, n_exp=ne, top_k=k,
                exp_ff=ff, shared_ff=sh, seq=4096, window=win, global_every=ge, rope_theta=100000.0, rope_theta_global=1000000.0,
                softcap=30.0, aux_alpha=0.0001)

# ---------------------------------------------------------------- full-size grid (names: family_shape)
GRID = {
    # width vs depth at matched active (~2.4-2.5B incl head) and matched total (~14.3-14.9B); expert ff ~0.5 d
    'W1_d2048_L36_e64x1024k6_sh2048': mk(2048, 36, 64, 6, 1024, 2048),
    'W0_d2048_L45_e64x896k5_sh1024':  mk(2048, 45, 64, 5, 896, 1024),
    'W2_d2304_L30_e64x1152k6_sh1152': mk(2304, 30, 64, 6, 1152, 1152),
    'W3_d2560_L27_e56x1280k4_sh2560': mk(2560, 27, 56, 4, 1280, 2560),
    'W4_d3072_L24_e48x1408k3_sh2048': mk(3072, 24, 48, 3, 1408, 2048),
    'W5_d3584_L21_e36x1792k2_sh1792': mk(3584, 21, 36, 2, 1792, 1792),
    # expert granularity at d2048 L36 (same active, same total) and at d3072
    'G1_d2048_L36_e32x2048k3_sh2048': mk(2048, 36, 32, 3, 2048, 2048),
    'G2_d2048_L36_e128x512k12_sh2048': mk(2048, 36, 128, 12, 512, 2048),
    'G3_d3072_L24_e96x704k6_sh2048':  mk(3072, 24, 96, 6, 704, 2048),
    # shared expert size (same active: 1 routed expert <-> 1024 shared)
    'S1_d2048_L36_e64x1024k7_sh1024': mk(2048, 36, 64, 7, 1024, 1024),
    # attention local:global (window 1024): 1:5 and 1:1 instead of 1:3
    'A1_d2048_L36_ge6': mk(2048, 36, 64, 6, 1024, 2048, ge=6),
    'A2_d2048_L36_ge2': mk(2048, 36, 64, 6, 1024, 2048, ge=2),
}
# technique arms (proxy only, on W1): name -> (base, env)
TECH = {
    'T1_W1_mtp03': ('W1_d2048_L36_e64x1024k6_sh2048', 'KF_MTP=0.3'),
    'T2_W1_normctl': ('W1_d2048_L36_e64x1024k6_sh2048', 'KF_ROUTER_WD=8.9 KF_GAIN_WD=2.7 KF_LAM_CLAMP=1'),
}
REF = {   # reference rows (not proxied with this rule)
    'saga7b_x24q': mk(2048, 24, 44, 4, 1024, 2048, nd=2, dff=6144),
    'shapeA_d3072_L26_k4': mk(3072, 26, 44, 4, 1408, 3072, nd=2, dff=9216),
    'tangent_v1_d3072_L26_k3 (epic)': mk(3072, 26, 44, 3, 1408, 1536, nd=2, dff=9216),
    'epic_2048_balanced': mk(2048, 27, 64, 6, 1408, 2816, nd=1, dff=6144),
    'epic_2560_balanced': mk(2560, 28, 56, 4, 1280, 2560, nd=2, dff=7680),
}
MEASURED = {'tangent_v1_d3072_L26_k3 (epic)': 134111, 'epic_2048_balanced': 137594, 'epic_2560_balanced': 131644}
MEASURED_LATER = {'tangent_v1_d3072_L26_k3 (epic)': '136,208（full40 稳态）/ 136,560（long400 中位）/ 139,562（owner-cache mixed12 + head pack，full40）'}

def proxy(c):
    p = dict(c, d=c['d'] // 2, n_layer=c['n_layer'] // 3, n_head=c['n_head'] // 2, n_kv=max(1, c['n_kv'] // 2), n_dense=max(1, c['n_dense'] // 3),
             dense_ff=c['dense_ff'] // 2, exp_ff=c['exp_ff'] // 2, shared_ff=c['shared_ff'] // 2)
    assert c['n_layer'] % 3 == 0 and c['n_head'] % 2 == 0, c
    return p

def flops_tok(c, seq=4096, mask=0.55):
    """training FLOPs/token = 6 × active (incl head) + attention 12·L_eff·n_head·hd·ctx (ctx: local min(win,seq)/2, global seq/2, × doc-mask 0.55)"""
    r = report(c); L = c['n_layer']; ge = c['global_every']
    g = sum(1 for i in range(L) if (i % ge == ge - 1) or i == L - 1)
    ctx = ((L - g) * min(c['window'], seq) / 2 + g * seq / 2) * mask
    return 6 * r['active_with_head'] + 12 * c['n_head'] * c['head_dim'] * ctx

def _eff_raw(c):   # measured effective FLOP/s per pair at the three epic shapes, by width
    pts = {k: MEASURED[k] * flops_tok(REF[k]) for k in MEASURED}
    e = {2048: pts['epic_2048_balanced'], 2560: pts['epic_2560_balanced'], 3072: pts['tangent_v1_d3072_L26_k3 (epic)']}
    d = c['d']
    if d <= 2048: return e[2048]
    if d >= 3072: return e[3072]
    lo, hi = (2048, 2560) if d <= 2560 else (2560, 3072)
    return e[lo] + (e[hi] - e[lo]) * (d - lo) / (hi - lo)

REF_GRAN = {2048: 1408 / 2048, 2560: 1280 / 2560, 3072: 1408 / 3072}
REF_L = {2048: 27, 2560: 28, 3072: 26}
def gran(c):
    d0 = min(REF_GRAN, key=lambda x: abs(x - c['d'])); x = math.log2((c['exp_ff'] / c['d']) / REF_GRAN[d0])
    return 1 + (0.022 * x if x >= 0 else 0.169 * x)
def depth_pen(c):   # GUESS: launch-bound fixed cost per layer, ~2% per +10% layers at equal FLOPs
    d0 = min(REF_L, key=lambda x: abs(x - c['d'])); return (REF_L[d0] / c['n_layer']) ** 0.2

def predict(c, seq=4096):
    tok = _eff_raw(c) * gran(c) * depth_pen(c) / flops_tok(c, seq)
    r = report(c)
    mem = 9 * r['total'] / 1e9 + 112 * seq / 4096 * (8 / 4 if seq > 4096 else 1) ** 0 * (4096 / seq if seq > 4096 else 1)
    # 112 GB: measured peak minus 9 B/param state is 111 / 111 / 113 GB on the three epic shapes (micro 8, 4k), i.e. roughly constant;
    # at 8k / 16k the micro is halved / quartered so the activation bytes stay ~constant (tokens per micro fixed)
    return dict(tok_s=tok, days=500e9 / tok / 86400, mem_gb=mem, flop_g=flops_tok(c, seq) / 1e9)

def rows():
    out = []
    for grp, D in (('ref', REF), ('grid', GRID)):
        for n, c in D.items():
            r = report(c); p = predict(c); p8 = predict(c, 8192)
            row = dict(name=n, group=grp, d=c['d'], L=c['n_layer'], total_b=r['total'] / 1e9, active_b=r['active_with_head'] / 1e9,
                       head_share=c['vocab'] * c['d'] / r['active_with_head'], gflop_tok=p['flop_g'], pred_tok_s=p['tok_s'],
                       pred_tok_s_8k=p8['tok_s'], measured_tok_s=MEASURED.get(n), days_500b=p['days'], mem_gb=p['mem_gb'])
            if grp == 'grid':
                q = proxy(c); rq = report(q)
                row.update(proxy_total_m=rq['total'] / 1e6, proxy_active_m=rq['active_with_head'] / 1e6, proxy_gflop_tok=flops_tok(q) / 1e9,
                           proxy_head_share=q['vocab'] * q['d'] / rq['active_with_head'])
            out.append(row)
    return out

if __name__ == '__main__':
    R = rows()
    if '--write' in sys.argv:
        od = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'configs', 'grid'); os.makedirs(od, exist_ok=True)
        for n, c in GRID.items():
            json.dump(c, open(f'{od}/full_{n}.json', 'w'), indent=1)
            json.dump(proxy(c), open(f'{od}/proxy_{n}.json', 'w'), indent=1)
        json.dump(R, open(f'{od}/grid_table.json', 'w'), indent=1)
    if '--json' in sys.argv:
        print(json.dumps(R, indent=1)); sys.exit()
    print('| 组合 | d | 层 | 总参数 B | 激活 B（含 head） | head 占激活 | GFLOP/token | 预测 tok/s 4k | 预测 8k | 实测 4k | 500B 天数（预测，全 4k） | 每卡显存 GB（预测） | 代理 总 / 激活 M | 代理 head 占比 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in R:
        m = f"{r['measured_tok_s']:,}" if r['measured_tok_s'] else '—'
        px = f"{r['proxy_total_m']:.0f} / {r['proxy_active_m']:.0f}" if 'proxy_total_m' in r else '—'
        ph = f"{r['proxy_head_share']:.0%}" if 'proxy_head_share' in r else '—'
        print(f"| {r['name']} | {r['d']} | {r['L']} | {r['total_b']:.2f} | {r['active_b']:.3f} | {r['head_share']:.1%} | {r['gflop_tok']:.1f} | "
              f"{r['pred_tok_s']:,.0f} | {r['pred_tok_s_8k']:,.0f} | {m} | {r['days_500b']:.1f} | {r['mem_gb']:.0f} | {px} | {ph} |")
