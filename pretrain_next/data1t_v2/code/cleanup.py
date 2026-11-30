#!/usr/bin/env python3
"""cleanup.py [--dry] - free disk on the new pod: for every decon/text/<g>/<s>/<shard> with .cdone whose record
count matches the decon scan (kept = keep-mask sum from decon/scan/*/<g>__<s>__<shard>.npz, or docs - dropped from the Epode
info.json), delete that shard's norm/<g>/<s>/<shard> (+ .shipped) and clean/<g>/<s>/<shard> text. Keeps .fdone / .stats.json / manifests,
decon/text, audit, models. Only paths under /opt/fd1t. Every deletion -> logs/cleanup.log (path, bytes, reason)."""
import glob, io, json, os, sys, time
import numpy as np, zstandard as zstd
R = "/opt/fd1t"; dry = "--dry" in sys.argv; log = open(f"{R}/logs/cleanup.log", "a"); freed = 0; ok = bad = 0


def nlines(p):
    n = 0
    with open(p, "rb") as fh:
        for _ in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8"): n += 1
    return n


def expected(g, s, b):
    for f in glob.glob(f"{R}/decon/scan/*/{g}__{s}__{b}.npz"):
        return int(np.load(f)["keep"].sum())
    for f in (f"{R}/decon/scan_e/{g}__{s}__{b}.info.json",):
        if os.path.exists(f):
            d = json.load(open(f)); return int(d["docs"]) - int(d["dropped"])
    return None


for c in sorted(glob.glob(f"{R}/decon/text/*/*/part-*.jsonl.zst.cdone")):
    p = c[:-6]; g, s, b = p.split("/")[-3], p.split("/")[-2], os.path.basename(p)
    victims = [x for x in (f"{R}/norm/{g}/{s}/{b}", f"{R}/clean/{g}/{s}/{b}") if os.path.exists(x)]
    if not victims or not os.path.exists(p): continue
    exp = expected(g, s, b)
    if exp is None: continue                       # cannot verify yet -> keep
    try:
        got = nlines(p)
    except Exception as e:  # corrupt decon output (e.g. writer killed mid-shard): never delete its inputs; quarantine for regeneration
        bad += 1; log.write(f"{time.strftime('%F %T')}\tCORRUPT_DECON\t{p}\t{type(e).__name__}\n")
        continue                                  # report only (decon now belongs to another loop): never touch its outputs
    if got != exp:
        bad += 1; log.write(f"{time.strftime('%F %T')}\tSKIP_MISMATCH\t{p}\tlines={got}\texpected={exp}\n"); continue
    ok += 1
    for v in victims:
        sz = os.path.getsize(v); freed += sz
        log.write(f"{time.strftime('%F %T')}\t{'DRY ' if dry else ''}DELETE\t{v}\t{sz}\tdecon verified ({got} docs) -> {p}\n")
        if not dry:
            os.remove(v)
            if v.startswith(f"{R}/norm/") and os.path.exists(v + ".shipped"): os.remove(v + ".shipped")
log.flush(); print(json.dumps(dict(verified_shards=ok, mismatches=bad, freed_GB=round(freed / 1e9, 1), dry=dry)))
