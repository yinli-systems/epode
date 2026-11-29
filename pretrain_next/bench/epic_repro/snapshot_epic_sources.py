#!/usr/bin/env python3
"""只读快照：把 epic 某个候选的 source_manifest 里列出的全部源文件复制到 bench/epic_snapshot_20261129/<名字>/，
保留原绝对路径结构，并逐个核对 sha256。不修改、不移动 epic 的任何文件。
用法: python3 snapshot_epic_sources.py <source_manifest.json> <快照名>"""
import hashlib, json, os, shutil, sys
man, name = sys.argv[1], sys.argv[2]
dst = f'/opt/pretrain_next/bench/epic_snapshot_20261129/{name}'
os.makedirs(dst, exist_ok=False)
m = json.load(open(man))
paths = dict(m['source_hashes'])
paths[man] = None
ok = bad = 0
rec = {}
for p, want in sorted(paths.items()):
    q = dst + p
    os.makedirs(os.path.dirname(q), exist_ok=True)
    shutil.copy2(p, q)
    got = hashlib.sha256(open(q, 'rb').read()).hexdigest()
    rec[p] = got
    if want is None or got == want: ok += 1
    else: bad += 1; print('MISMATCH', p)
json.dump(dict(manifest=man, files=rec, ok=ok, mismatch=bad), open(dst + '/SNAPSHOT_SHA256.json', 'w'), indent=1)
print(json.dumps(dict(dst=dst, ok=ok, mismatch=bad)))
