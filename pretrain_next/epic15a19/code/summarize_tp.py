#!/usr/bin/env python3
"""epic15a19: summarize full-size throughput runs: steady tok/s (steps>=10 windows), peak mem, power, MFU (software-side estimate).
usage: summarize_tp.py RUN_NAME CFG [...]  (pairs)"""
import json, sys, statistics, csv, math, os
W = '/opt/pretrain_next/epic15a19_20261129'
PEAK_BF16 = 2.5e15   # B300 dense BF16 per GPU (vendor spec, assumption); FP8 = 2x
def report(c):
    attn = c['d']*2*c['n_head']*c['head_dim'] + c['d']*2*c['n_kv']*c['head_dim'] + c['n_head']*c['head_dim']*c['d']
    expert = 3*c['d']*c['exp_ff']; shared = 3*c['d']*c['shared_ff']; dense = 3*c['d']*c['dense_ff']
    nm = c['n_layer']-c['n_dense']; emb = c['vocab']*c['d']
    trunk = c['n_layer']*attn + nm*(c['n_exp']*expert+shared) + c['n_dense']*dense
    act = c['n_layer']*attn + nm*(c['top_k']*expert+shared) + c['n_dense']*dense
    router = nm*c['n_exp']*c['d']
    return dict(total=trunk+emb+router, active=act+emb+nm*c['n_exp']*c['d'], attn=attn, nm=nm)
def attn_flops_tok(c, mean_doc):
    # causal attention fwd+bwd FLOPs/token = 3 * 2 * 2 * n_head*hd * ctx_eff ; ctx_eff = mean attended keys per query
    L = c['n_layer']; g = sum(1 for i in range(L) if i % c['global_every'] == c['global_every']-1 or i == L-1)
    ctx_local = min(c['window'], mean_doc/2); ctx_glob = mean_doc/2
    return 12*c['n_head']*c['head_dim']*((L-g)*ctx_local + g*ctx_glob)
out = {}
args = sys.argv[1:]
for name, cfgp in zip(args[::2], args[1::2]):
    c = json.load(open(cfgp)); r = report(c)
    ev = [json.loads(l) for l in open(f'{W}/logs/{name}.log') if l.startswith('{')]
    steps = [e for e in ev if 'tok_s' in e and e.get('step', 0) >= 10]
    tok = [e['tok_s'] for e in steps]
    peak = max((e.get('peak_gib', 0) for e in steps), default=None)
    pw = []
    pf = f'{W}/logs/{name}.power.csv'
    if os.path.exists(pf):
        for row in csv.reader(open(pf)):
            try: pw.append((int(row[1]), float(row[2].split()[0]), float(row[4].split()[0])))
            except Exception: pass
    busy = [p for p in pw if p[2] > 50]
    st = statistics.median(tok) if tok else None
    # model FLOPs/token: 6*active matmul params + attention (doc-masked: mean_doc estimated 2048 -> conservative upper bound; also report full-seq)
    f6 = 6*r['active']
    fa_full = attn_flops_tok(c, c['seq'])
    out[name] = dict(cfg=os.path.basename(cfgp), total_params_formula=r['total'], active_params_formula=r['active'],
                     steady_tok_s_median=st, tok_s_windows=tok, tok_s_per_gpu=st/2 if st else None, peak_gib=peak,
                     power_w_median_busy=statistics.median([p[1] for p in busy]) if busy else None,
                     flops_tok_6N=f6, flops_tok_attn_fullseq_upper=fa_full,
                     mfu_bf16_equiv_6N=st*f6/(2*PEAK_BF16) if st else None,
                     mfu_bf16_equiv_6N_plus_attn_upper=st*(f6+fa_full)/(2*PEAK_BF16) if st else None,
                     final_loss=steps[-1]['loss'] if steps else None)
print(json.dumps(out, indent=1))
