#!/usr/bin/env python3
"""Table of the architecture proxies: held-out BPB per domain (+ avg8), relative to a_base. usage: arch17_report.py [names...]"""
import glob, json, os, sys
R = '/opt/keyframe-v12-20261106/runs17'
names = sys.argv[1:] or sorted(os.path.basename(p)[6:-10] for p in glob.glob(f'{R}/proxy_a_*.eval.json'))
rows = {}
for n in names:
    try:
        e = json.load(open(f'{R}/proxy_{n}.eval.json'))
    except Exception:
        continue
    bpb = e.get('bpb', {}); bpb = {k: (v['bpb'] if isinstance(v, dict) else v) for k, v in bpb.items()}
    log = [json.loads(l) for l in open(f'{R}/proxy_{n}/log.jsonl') if '"loss"' in l]
    rows[n] = dict(bpb=bpb, avg8=e.get('avg8', e.get('mc', {}).get('avg8')), loss=log[-1]['loss'] if log else None,
                   tok_s=round(sum(r['tok_s'] for r in log[-50:]) / max(1, len(log[-50:]))) if log else None, steps=log[-1]['step'] if log else 0)
if not rows:
    sys.exit('no results yet')
doms = sorted({d for r in rows.values() for d in r['bpb']})
base = rows.get('a_base') or rows.get('t2_base')
print('run'.ljust(10) + ''.join(d[:9].rjust(10) for d in doms) + '    meanΔ%   avg8   loss   tok/s')
for n, r in rows.items():
    cells, deltas = [], []
    for d in doms:
        v = r['bpb'].get(d)
        if v is None:
            cells.append(''.rjust(10)); continue
        if base and n not in ('a_base', 't2_base') and d in base['bpb']:
            dl = (v / base['bpb'][d] - 1) * 100; deltas.append(dl); cells.append(f'{v:.4f}{dl:+.1f}'.rjust(10)[-10:])
        else:
            cells.append(f'{v:.4f}'.rjust(10))
    md = f'{sum(deltas) / len(deltas):+.2f}' if deltas else ''
    print(n.ljust(10) + ''.join(cells) + f' {md:>8} {str(r["avg8"]):>6} {r["loss"]:.4f} {r["tok_s"]}' if r['loss'] else n)
