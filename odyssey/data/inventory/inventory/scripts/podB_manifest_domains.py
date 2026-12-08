#!/usr/bin/env python3
"""Per-domain table of the pod-B backup tarballs (/workspace/keyframe_v12_20261106/backup_podB/data13|14|16) from their manifest.json
(no tar is read). tokens = bytes/2 for *.u16 files (uint16 reels, bpe49152 tokenizer era)."""
import json, collections, csv, os
O = os.path.dirname(os.path.abspath(__file__)) + '/../raw/'
rows = collections.defaultdict(lambda: [0, 0, 0, 0])   # key -> files, bytes, u16files, u16bytes
for d in ('data13', 'data14', 'data16'):
    m = json.load(open(O + f'podB_{d}_manifest.json'))
    for p, size, kind in m['files']:
        if kind != 'f': continue
        parts = p.split('/')
        top = parts[0]
        dom = parts[1] if len(parts) > 2 else parts[0]
        k = (d, top, dom)
        rows[k][0] += 1; rows[k][1] += size
        if p.endswith('.u16'): rows[k][2] += 1; rows[k][3] += size
out = os.path.dirname(O.rstrip('/')) + '/podB_manifest_domains.csv'
with open(out, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['backup_dir', 'top', 'domain', 'files', 'bytes', 'u16_files', 'u16_bytes', 'tokens_est_bytes_div_2'])
    for (d, top, dom), (n, b, un, ub) in sorted(rows.items()):
        w.writerow([d, top, dom, n, b, un, ub, ub // 2])
print(out, len(rows))
