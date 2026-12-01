#!/usr/bin/env python3
"""prof_backlog.py - read-only per-group backlog + per-stage throughput from marker mtimes (speedup agent 2026-12-01).
Stages: norm (unfiltered) -> clean .fdone -> decon/text .cdone -> dedup/sig .npz -> reels (_used). Rates over the last H hours."""
import glob, json, os, sys, time, collections
R = "/opt/fd1t"; H = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0; now = time.time(); cut = now - H * 3600
GB = 1e9
used = set()
for f in glob.glob(f"{R}/reels_s1/_used/*.txt"):
    used |= set(open(f).read().split())
acc = {s: c for s, c in json.load(open(f"{R}/code/accepted_cuts.json")).items() if not s.startswith("_")}
rows = collections.defaultdict(lambda: collections.Counter())
for g in sorted(os.listdir(f"{R}/norm")):
    for sdir in glob.glob(f"{R}/norm/{g}/*"):
        s = os.path.basename(sdir); a = "acc" if s in acc else "na"
        for p in glob.glob(f"{sdir}/part-*.jsonl.zst"):
            b = os.path.basename(p)
            if os.path.exists(f"{R}/clean/{g}/{s}/{b}.fdone"): continue
            st = "shipped" if os.path.exists(p + ".shipped") else ("claimed" if os.path.exists(p + ".tlock") else "todo")
            rows[(g, a)][f"norm_{st}_GB"] += os.path.getsize(p) / GB
            rows[(g, a)][f"norm_{st}_n"] += 1
for fd in glob.glob(f"{R}/clean/*/*/part-*.jsonl.zst.fdone"):
    g, s = fd.split("/")[-3:-1]; b = os.path.basename(fd)[:-6]; a = "acc" if s in acc else "na"
    sj = fd[:-6] + ".stats.json"; bi = bo = 0
    try:
        j = json.load(open(sj)); bi, bo = j.get("bytes_in", 0), j.get("bytes_out", 0)
    except Exception: pass
    if os.path.getmtime(fd) > cut:
        rows[(g, a)]["filt_inGB_rate"] += bi / GB / H; rows[(g, a)]["filt_n_rate"] += 1 / H
    dt = f"{R}/decon/text/{g}/{s}/{b}"
    if not os.path.exists(dt + ".cdone"):
        rows[(g, a)]["clean_wait_decon_GB"] += bo / GB; rows[(g, a)]["clean_wait_decon_n"] += 1
for cd in glob.glob(f"{R}/decon/text/*/*/part-*.jsonl.zst.cdone"):
    p = cd[:-6]; g, s = p.split("/")[-3:-1]; b = os.path.basename(p); a = "acc" if s in acc else "na"
    sz = os.path.getsize(p) / GB if os.path.exists(p) else 0
    if os.path.getmtime(cd) > cut:
        rows[(g, a)]["decon_GB_rate"] += sz / H
    sig = f"{R}/dedup/sig/{g}__{s}__{b}.npz"
    if not os.path.exists(sig): rows[(g, a)]["decon_wait_sig_GB"] += sz
    elif os.path.getmtime(sig) > cut: rows[(g, a)]["sig_GB_rate"] += sz / H
    if p not in used and os.path.exists(sig): rows[(g, a)]["signed_unpacked_GB"] += sz
    if p in used: rows[(g, a)]["packed_decon_GB_still_on_disk"] += sz
print(f"window {H}h  (GB = 1e9 bytes; rates GB/h)")
for k in sorted(rows):
    print(k[0], k[1], " ".join(f"{x}={v:.1f}" for x, v in sorted(rows[k].items())))
tot = collections.Counter()
for ch in glob.glob(f"{R}/reels_s1/*/CHUNK.json"):
    try:
        j = json.load(open(ch)); d = os.path.basename(os.path.dirname(ch)); t = j["stats"].get("tokens", 0)
        tot[j.get("group", d)] += t / 1e9
        if os.path.getmtime(ch) > cut: tot["_built_last_window_" + d] += t / 1e9
    except Exception as e: print("bad", ch, e)
print("REELS Btok:", json.dumps({k: round(v, 2) for k, v in sorted(tot.items())}))
