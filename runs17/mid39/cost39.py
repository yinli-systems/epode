import json, collections
c = collections.defaultdict(lambda: [0, 0.0, 0, 0])
for l in open('/opt/t18/weak/m39/ds_cost.jsonl'):
    r = json.loads(l); x = c[r['purpose'].split('_B_')[0]]; x[0] += 1; x[1] += r['usd']; x[2] += r['in']; x[3] += r['out']
for k, (n, u, i, o) in sorted(c.items(), key=lambda kv: -kv[1][1]): print(f'{k:22s} req {n:6d}  ${u:7.3f}  in {i/1e6:6.2f}M out {o/1e6:6.2f}M  per-req ${u/max(1,n):.5f}')
print('TOTAL $%.3f' % sum(v[1] for v in c.values()))
