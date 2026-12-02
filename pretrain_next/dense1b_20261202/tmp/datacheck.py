import json, glob, os
D = '/opt/pretrain_next/dense1b_20261202'
mix = dict(x.split('=') for x in open(f'{D}/mix_dense1b.txt').read().strip().split(','))
tot = 0
for c, w in mix.items():
    j = json.load(open(f'{D}/reels/{c}/CHUNK.json'))
    comp = 'compacted' if 'compaction' in j else 'NOT_compacted'
    ver = os.path.exists(f'/opt/fd1t/fix_blockers/verified/{c}.ok')
    tok = j.get('stats', {}).get('tokens', 0); tot += tok
    print(f'{c:20s} w={float(w):.4f} {tok/1e9:6.1f}B {comp:13s} verified_now={ver}')
print('total tokens in snapshot', round(tot / 1e9, 1), 'B')
