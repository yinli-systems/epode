#!/usr/bin/env python3
"""epic15a19: model FLOPs/token, BF16-equivalent MFU, precision-adjusted MFU, estimated HFU (software-side estimates).
Assumptions (stated, not measured by hardware counters):
  * B300 dense peak: BF16 2.25 PFLOP/s/GPU, FP8 (MXFP8) 4.5 PFLOP/s/GPU.
  * Matmul FLOPs/token = 6 x active matmul params (incl. tied LM head and router) ; attention = 12 x H x hd x ctx per layer,
    ctx = measured mean attended keys per query under EOT document masking (code/attn_ctx_stats.py on bench reels 'real':
    local 569.2, global 869.3).
  * FP8 share: routed experts fwd + dgrad (2/3 of expert FLOPs) FP8, expert wgrad BF16 (DeepGEMM BF16 wgrad);
    TE MXFP8 dense projections (attn qkv/o, shared, dense FFN) fwd+dgrad+wgrad FP8; attention, router, LM head BF16.
  * HFU adds: expert padding rows (each expert padded to 16, +16*E rows per micro), CE/softcap recompute of the head is not counted.
usage: mfu_calc.py CFG tok_s [tok_s ...]"""
import json, sys
PB, P8 = 2.25e15, 4.5e15
CTX_L, CTX_G = 569.16, 869.30
def flops(c, micro=8):
    d, L, H, hd, kv = c['d'], c['n_layer'], c['n_head'], c['head_dim'], c['n_kv']
    attn_p = d*2*H*hd + d*2*kv*hd + H*hd*d
    nm = L - c['n_dense']; g = sum(1 for i in range(L) if i % c['global_every'] == c['global_every']-1 or i == L-1)
    exp_act = nm*c['top_k']*3*d*c['exp_ff']; shared = nm*3*d*c['shared_ff']; dense = c['n_dense']*3*d*c['dense_ff']
    router = nm*c['n_exp']*d; head = c['vocab']*d; attn_proj = L*attn_p
    f = {'experts': 6*exp_act, 'te_dense': 6*(attn_proj+shared+dense), 'router': 6*router, 'head': 6*head,
         'attention': 12*H*hd*((L-g)*CTX_L + g*CTX_G)}
    rows = micro*c['seq']*c['top_k']; pad = 16*c['n_exp']
    f['expert_padding_waste'] = 6*exp_act*pad/rows
    return f
c = json.load(open(sys.argv[1])); f = flops(c)
model = sum(v for k, v in f.items() if k != 'expert_padding_waste')
fp8 = f['experts']*2/3 + f['te_dense']; bf16 = model - fp8
out = dict(cfg=sys.argv[1].split('/')[-1], flops_per_token=f, model_flops_per_token=model, fp8_fraction=fp8/model, runs=[])
for t in map(float, sys.argv[2:]):
    per_gpu = t/2
    out['runs'].append(dict(tok_s=t, mfu_bf16_equiv=per_gpu*model/PB, mfu_precision_adjusted=per_gpu*(fp8/P8 + bf16/PB),
                            hfu_est_bf16_equiv=per_gpu*(model + f['expert_padding_waste'])/PB))
print(json.dumps(out, indent=1))
