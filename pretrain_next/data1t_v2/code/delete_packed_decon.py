#!/usr/bin/env python3
"""delete_packed_decon.py [--dry] -  delete the LOCAL copies of the decontaminated text shards that are
already packed into FINISHED reels (reels_s1/_used/<domain>.txt), 2,044 shards / 127.8 GB at approval time. A shard is deleted only if
  - its domain has no reel chunk still being built (every reels_s1/<domain>_cNNN has CHUNK.json) and no build_reels.py runs for it,
  - local .zst and its .cdone marker exist,
  - the network-volume backup (/workspace/flagship_data_1t_20261130 via Epode) holds a file of exactly the same size (listing argv),
  - it is NOT among Epode's own decon/text shards (the hourly pull_epode_loop would copy it back).
Only the .zst text is removed; the .cdone marker stays (verify_reels.py checks it). Every deletion -> logs/delete_packed_decon_20261201.log."""
import glob, os, subprocess, sys
R = "/opt/fd1t"; dry = "--dry" in sys.argv
WS = f"{R}/logs/ws_decon_list_20261201.txt"; EP = f"{R}/logs/epode_decon_list_20261201.txt"
ws = {}
for l in open(WS):
    sz, p = l.split(None, 1); ws[p.strip()] = int(sz)                       # "decon/text/<g>/<s>/<shard>"
ep = {l.split(None, 1)[1].strip().lstrip("./") for l in open(EP)}           # "<g>/<s>/<shard>"
running = subprocess.run("ps -eo cmd", shell=True, capture_output=True, text=True).stdout
log = None if dry else open(f"{R}/logs/delete_packed_decon_20261201.log", "a")
tot = dict(n=0, gb=0.0); skip = {}
def sk(k): skip[k] = skip.get(k, 0) + 1
for f in sorted(glob.glob(f"{R}/reels_s1/_used/*.txt")):
    d = os.path.basename(f)[:-4]
    chunks = glob.glob(f"{R}/reels_s1/{d}_c[0-9]*")
    if any(not os.path.exists(c + "/CHUNK.json") for c in chunks) or f"--domain {d} " in running:
        print("SKIP domain (reel being built)", d); continue
    for l in open(f):
        p = l.strip().split()[0] if l.strip() else ""
        if not p: continue
        if not os.path.exists(p): sk("already_gone"); continue
        if not os.path.exists(p + ".cdone"): sk("no_cdone"); continue
        rel = p.split(f"{R}/", 1)[1]; sz = os.path.getsize(p)
        if ws.get(rel) != sz: sk("no_backup_same_size"); continue
        if rel.split("decon/text/", 1)[1] in ep: sk("also_on_epode_would_be_repulled"); continue
        tot["n"] += 1; tot["gb"] += sz / 1e9
        if not dry:
            os.remove(p); log.write(f"{p}\t{sz}\tpacked_in_reels+backup_same_size\n")
print(("DRY " if dry else "") + f"DELETE {tot['n']} shards {tot['gb']:.1f} GB; skipped {skip}")
