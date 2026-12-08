#!/usr/bin/env python3
"""used_shards_report.py - read-only: which decon/text shards are already packed into FINISHED reels (reels_s1/_used/<domain>.txt), their
size on disk, whether a same-size copy exists in the Epode /workspace backup listing (optional file of "size path" lines), per domain."""
import glob, json, os, sys
R = "/opt/fd1t"
bk = {}
if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
    for l in open(sys.argv[1]):
        sz, p = l.split(None, 1); bk[p.strip().split("flagship_data_1t_20261130/", 1)[-1]] = int(sz)
first = open(glob.glob(f"{R}/reels_s1/_used/*.txt")[0]).readline().strip()
print("format example:", first[:160])
tot = {}
for f in sorted(glob.glob(f"{R}/reels_s1/_used/*.txt")):
    d = os.path.basename(f)[:-4]; k = b = miss = inbk = 0
    for l in open(f):
        p = l.strip().split()[0] if l.strip() else ""
        if not p: continue
        q = p if p.startswith("/") else f"{R}/{p}"
        if not os.path.exists(q): miss += 1; continue
        s = os.path.getsize(q); k += 1; b += s
        rel = q.split(f"{R}/", 1)[-1]
        if bk.get(rel) == s: inbk += 1
    tot[d] = dict(shards=k, GB=round(b / 1e9, 1), missing=miss, in_workspace_backup=inbk)
print(json.dumps(tot, indent=0))
print("TOTAL_GB", round(sum(v["GB"] for v in tot.values()), 1))
