import json, glob, os, collections, time
R = '/opt/fd1t/reels_s1'; g = collections.Counter(); n = 0; newest = []
for f in glob.glob(f'{R}/*_c[0-9][0-9][0-9]/CHUNK.json'):
    j = json.load(open(f)); t = j.get('stats', {}).get('tokens', 0); dom = os.path.basename(os.path.dirname(f)).rsplit('_c', 1)[0]
    g[j.get('group', dom)] += t; n += t; newest.append((j.get('built_utc', ''), os.path.basename(os.path.dirname(f)), t))
print('TOTAL_B', round(n / 1e9, 1), 'chunks', len(newest))
for k, v in g.most_common(): print(f'  {k:12s} {v/1e9:7.1f}B')
for b, c, t in sorted(newest)[-8:]: print('  newest', b, c, round(t / 1e9, 2))
