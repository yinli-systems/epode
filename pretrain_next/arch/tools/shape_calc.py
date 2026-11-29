#!/usr/bin/env python3
"""旗舰候选形状计算器：参数量（和 kf12_model.parameter_report 同一公式）、每 token FLOPs、显存、预测 tok/s、500B 天数。

预测方法（不是测量，误差约 ±10%）：
  tok/s(X) = 114,419（形状 A 实测，双卡 pair + TE MXFP8 + DeepGEMM wgrad，4k，bench/RESULTS_zh.md 第 9 轮）
             × FLOP/token(A) / FLOP/token(X) × eff(X) / eff(A)
  eff：宽度效率（reports/moe23b：d3072 49.4%，d2560 ~45.5%，d2048 44.6%，d3584/d4096 按 d3072 计，保守）
       × 专家粒度效率（bench 半深度实测：22×2816 top2 +2.2%，44×1408 top4 基准，88×704 top8 −16.9%；按 exp_ff 插值）
  FLOP/token = 6 × 激活参数（含 head）+ 注意力 12 × L × n_head × hd × ctx_eff（训练 = 3× 前向；
       ctx_eff：局部层 min(window, seq)/2，全局层 seq/2，再乘文档掩码系数 0.55——bench 的真实数据中位文档 407 token，FA 只占 9.6%）
显存（每卡，双卡 pair_shard，micro 8 × 4k）：9 B/param（fp32 grad 4 + bf16 工作副本 2 全量；fp32 master 4 + bf16 动量 2 各一半）
       + 激活：形状 A 实测 263 GB − 9×15.57 = 123 GB，按 L × (d + top_k×exp_ff×2/3 + shared_ff/3) 线性缩放。
       ZeRO-2（梯度也分片）时 7 B/param。
用法: python3 shape_calc.py [--json]
"""
import json, math, sys

A_TOKS = 114419.0
def eff_width(d):
    return {2048: .446, 2560: .455, 3072: .494}.get(d, .494 if d > 3072 else .446)
def eff_gran(exp_ff, d):
    r = exp_ff / d                       # A: 1408/3072 = 0.458
    # bench: r=0.917 -> +2.2%, r=0.458 -> 0, r=0.229 -> -16.9%  (piecewise linear in log2 r)
    x = math.log2(r / 0.458)
    return 1 + (0.022 * x if x >= 0 else 0.169 * x)

def report(c):
    attn = c['d'] * 2 * c['n_head'] * c['head_dim'] + c['d'] * 2 * c['n_kv'] * c['head_dim'] + c['n_head'] * c['head_dim'] * c['d']
    expert = 3 * c['d'] * c['exp_ff']; shared = 3 * c['d'] * c['shared_ff']; dense = 3 * c['d'] * c['dense_ff']
    n_moe = c['n_layer'] - c['n_dense']; emb = c['vocab'] * c['d'] * (1 if c.get('tied', True) else 2)
    trunk = c['n_layer'] * attn + n_moe * (c['n_exp'] * expert + shared) + c['n_dense'] * dense
    active = c['n_layer'] * attn + n_moe * (c['top_k'] * expert + shared) + c['n_dense'] * dense
    head = c['vocab'] * c['d']
    return dict(total=trunk + emb, active_with_head=active + head, trunk=trunk, active_trunk=active, emb=emb)

def flops_tok(c, seq=4096, mask=0.55):
    r = report(c); L = c['n_layer']; g = sum(1 for i in range(L) if (i % c['global_every'] == c['global_every'] - 1) or i == L - 1)
    ctx = ((L - g) * min(c['window'], seq) / 2 + g * seq / 2) * mask
    return 6 * r['active_with_head'] + 12 * c['n_head'] * c['head_dim'] * ctx

A = dict(vocab=65536, d=3072, n_layer=26, n_head=24, n_kv=4, head_dim=128, n_dense=2, dense_ff=9216, n_exp=44, top_k=4, exp_ff=1408,
         shared_ff=3072, window=1024, global_every=4)
def act_unit(c):
    return c['n_layer'] * (c['d'] + c['top_k'] * c['exp_ff'] * 2 / 3 + c['shared_ff'] / 3) * (c['n_head'] * c['head_dim'] / c['d']) ** 0
ACT_A = 263 - 9 * report(A)['total'] / 1e9

def predict(c, seq=4096):
    f = flops_tok(c, seq); fa = flops_tok(A, 4096)
    tok = A_TOKS * fa / f * (eff_width(c['d']) * eff_gran(c['exp_ff'], c['d'])) / (eff_width(A['d']) * eff_gran(A['exp_ff'], A['d']))
    r = report(c); act = ACT_A * act_unit(c) / act_unit(A) * seq / 4096
    return dict(flop_tok_g=f / 1e9, tok_s=tok, days_500b=500e9 / tok / 86400, mem_zero1_gb=9 * r['total'] / 1e9 + act,
                mem_zero2_gb=7 * r['total'] / 1e9 + act, act_gb=act)

CANDS = {
    'saga7b_x24q': dict(vocab=65536, d=2048, n_layer=24, n_head=16, n_kv=4, head_dim=128, n_dense=2, dense_ff=6144, n_exp=44, top_k=4, exp_ff=1024, shared_ff=2048, window=1024, global_every=4),
    'A_d3072_L26_e44x1408_k4': A,
    'B_d2560_L30_e64x1024_k6': dict(vocab=65536, d=2560, n_layer=30, n_head=20, n_kv=4, head_dim=128, n_dense=2, dense_ff=7680, n_exp=64, top_k=6, exp_ff=1024, shared_ff=2560, window=1024, global_every=4),
    'C_d3072_L24_e76x896_k6': dict(vocab=65536, d=3072, n_layer=24, n_head=24, n_kv=4, head_dim=128, n_dense=2, dense_ff=9216, n_exp=76, top_k=6, exp_ff=896, shared_ff=3072, window=1024, global_every=4),
    # same active as A, more experts (sparser): needs ZeRO-2 or fewer bytes/param
    'D_d3072_L26_e64x1408_k4': dict(A, n_exp=64),
    'E_d3072_L26_e88x704_k8': dict(A, n_exp=88, top_k=8, exp_ff=704),
    'F_d3072_L26_e22x2816_k2': dict(A, n_exp=22, top_k=2, exp_ff=2816),
    # deeper (same width): more active and total
    'G_d3072_L32_e44x1408_k4': dict(A, n_layer=32, n_dense=3),
    # smaller active, faster
    'H_d2560_L28_e56x1280_k4': dict(vocab=65536, d=2560, n_layer=28, n_head=20, n_kv=4, head_dim=128, n_dense=2, dense_ff=7680, n_exp=56, top_k=4, exp_ff=1280, shared_ff=2560, window=1024, global_every=4),
    # wider, bigger active
    'I_d3584_L28_e48x1536_k4': dict(vocab=65536, d=3584, n_layer=28, n_head=28, n_kv=4, head_dim=128, n_dense=2, dense_ff=10752, n_exp=48, top_k=4, exp_ff=1536, shared_ff=3584, window=1024, global_every=4),
    'J_d4096_L28_e48x1792_k4': dict(vocab=65536, d=4096, n_layer=28, n_head=32, n_kv=8, head_dim=128, n_dense=2, dense_ff=12288, n_exp=48, top_k=4, exp_ff=1792, shared_ff=4096, window=1024, global_every=4),
    # A with 3 dense layers (first-MoE-layer balance) and 98K vocab variants
    'A3_d3072_L26_nd3': dict(A, n_dense=3),
    'A_v98k': dict(A, vocab=98304),
    'A_v131k': dict(A, vocab=131072),
    'A_untied': dict(A, tied=False),
    # recommended candidates (filled after proxies): primary / fallback
    'P_d3072_L28_e64x1408_k4_nd3': dict(A, n_layer=28, n_dense=3, n_exp=64),
    'Q_d3072_L26_e48x1408_k4_nd3': dict(A, n_dense=3, n_exp=48),
}

if __name__ == '__main__':
    rows = []
    for k, c in CANDS.items():
        r = report(c); p = predict(c); p8 = predict(c, 8192); p16 = predict(c, 16384)
        rows.append(dict(name=k, total_b=r['total'] / 1e9, active_b=r['active_with_head'] / 1e9, ratio=r['total'] / r['active_with_head'], **p,
                         tok_s_8k=p8['tok_s'], tok_s_16k=p16['tok_s'], mem8k_zero1=p8['mem_zero1_gb']))
    if '--json' in sys.argv:
        print(json.dumps(rows, indent=1)); sys.exit()
    print('| 形状 | 总参数 B | 激活 B（含 head） | 总/激活 | GFLOP/token | 预测 tok/s（4k，整机） | 500B 天数（全 4k） | 每卡显存 ZeRO-1 GB | ZeRO-2 GB | 8k tok/s | 16k tok/s |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['name']} | {r['total_b']:.2f} | {r['active_b']:.3f} | {r['ratio']:.1f} | {r['flop_tok_g']:.1f} | {r['tok_s']:,.0f} | {r['days_500b']:.1f} | {r['mem_zero1_gb']:.0f} | {r['mem_zero2_gb']:.0f} | {r['tok_s_8k']:,.0f} | {r['tok_s_16k']:,.0f} |")
