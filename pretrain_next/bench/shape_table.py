#!/usr/bin/env python3
"""Shape grid table: config -> total / active params (kf12_model.parameter_report formula), matmul FLOPs/token (6 x active incl. head),
measured whole-pod tok/s (median of the 10-step windows after step 10), per-GPU TFLOP/s, peak memory, relative to a reference run.
usage: shape_table.py REF_LOG LOG [LOG ...]   (cfg path is read from the log's first line)"""
import json, re, statistics, sys
def report(c):
    att = c['d'] * 2 * c['n_head'] * c['head_dim'] + c['d'] * 2 * c['n_kv'] * c['head_dim'] + c['n_head'] * c['head_dim'] * c['d']
    ex, sh, de = 3 * c['d'] * c['exp_ff'], 3 * c['d'] * c['shared_ff'], 3 * c['d'] * c['dense_ff']
    nm = c['n_layer'] - c['n_dense']; emb = c['vocab'] * c['d']
    trunk = c['n_layer'] * att + nm * (c['n_exp'] * ex + sh) + c['n_dense'] * de
    act = c['n_layer'] * att + nm * (c['top_k'] * ex + sh) + c['n_dense'] * de
    return emb + trunk, act + emb
def run(p):
    head = open(p).readline(); cfg = re.search(r'cfg=(\S+)', head).group(1); rows = []
    for l in open(p):
        if l.startswith('{') and '"tok_s"' in l:
            d = json.loads(l)
            if d['step'] > 10: rows.append(d)
    c = json.load(open(cfg)); tot, act = report(c)
    if not rows: return dict(name=p.split('/')[-1][:-4], cfg=cfg, tot=tot, act=act, tok=None)
    tok = statistics.median(r['tok_s'] for r in rows)
    return dict(name=p.split('/')[-1][:-4], cfg=cfg, tot=tot, act=act, tok=tok, peak=max(r['peak_gib'] for r in rows),
                tf=6 * act * tok / 2 / 1e12, loss=rows[-1]['loss'], c=c)
ref = run(sys.argv[1]); out = [ref] + [run(p) for p in sys.argv[2:]]
print('| run | d / layers | experts | vocab | total B | active B | GFLOP/token | tok/s (pod) | vs ref | TFLOP/s per GPU | peak GiB |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for r in out:
    c = json.load(open(r['cfg']))
    e = f"{c['n_exp']}x{c['exp_ff']} top-{c['top_k']}, shared {c['shared_ff']}, dense {c['n_dense']}x{c['dense_ff']}"
    if r['tok'] is None:
        print(f"| {r['name']} | {c['d']} / {c['n_layer']} | {e} | {c['vocab']} | {r['tot']/1e9:.2f} | {r['act']/1e9:.2f} | {6*r['act']/1e9:.1f} | failed / no data | | | |"); continue
    print(f"| {r['name']} | {c['d']} / {c['n_layer']} | {e} | {c['vocab']} | {r['tot']/1e9:.2f} | {r['act']/1e9:.2f} | {6*r['act']/1e9:.1f} | {r['tok']:,.0f} | "
          f"{100*(r['tok']/ref['tok']-1):+.1f}% | {r['tf']:.0f} | {r['peak']:.0f} |")
