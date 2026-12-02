import json, glob, os, collections
a = json.load(open('/opt/fd1t/code/accepted_cuts.json'))
tok = collections.Counter()
for f in glob.glob('/opt/fd1t/reels_s1/zh*_c*/CHUNK.json'):
    for k, v in json.load(open(f))['tokens_by_source'].items(): tok[k] += v
print('zh packed by source (B):', {k: round(v / 1e9, 1) for k, v in tok.most_common()})
print('zh accepted cuts:', [k for k, v in a.items() if isinstance(v, dict) and v.get('group') == 'zh'])
print('zh excluded:', {k: [s for s in v if 'zh' in s or 'chinese' in s.lower()] for k, v in a.items() if k.startswith('_') and isinstance(v, dict)})
