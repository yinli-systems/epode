#!/usr/bin/env python3
"""ws_dedup_delete.py (rr gateway; 2026-12-03 00:10Z, = delete the confirmed duplicates of the 11-29 /workspace
survey, ~506 GiB, of which ~220 GiB were already removed on 11-29). Successor of workspace_survey/scripts/dedup_delete_verified.py.

Safety rules (a file is deleted only if ALL hold):
  * its group is "确定重复" in workspace_survey/duplicates.csv and its directory is a "建议可删" copy (pairs.tsv);
    never inside epode_pod_backup_20261129 / podm_backup_20261129 / saga_foundation_100b_20261126 / our 1T backup dirs, never HF cache blobs
    (skipped.tsv); a pair where one directory contains the other is skipped;
  * it is >= 64 MiB, a regular file (no symlink), and a file of the SAME size in the keeper directory has the SAME full-file sha256 (read now);
  * the keeper file is not the same inode / realpath.
/workspace load rules (geesefs jams): one file read at a time; a 1 MiB health probe before every file (> 5 s -> wait 60 s and retry);
every rm runs under /opt/ws_slot.sh (one of the two /workspace writer slots). Every decision is logged (TSV) with sizes and hashes.
usage: ws_dedup_delete.py pairs.tsv [--dry-run]       log: /opt/ws_dedup_20261203/decisions.tsv"""
import hashlib, os, subprocess, sys, time
W = "/workspace/"; MIN = 64 << 20; DRY = "--dry-run" in sys.argv
OUT = "/opt/ws_dedup_20261203"; os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/decisions{'_dry' if DRY else ''}.tsv", "a")
def log(*a):
    line = "\t".join([time.strftime("%FT%TZ", time.gmtime())] + [str(x) for x in a]); print(line, flush=True); LOG.write(line + "\n"); LOG.flush()
def probe():
    while True:
        t = time.time()
        try:
            r = subprocess.run(["timeout", "10", "head", "-c", "1M", "/workspace/AGENTS.md"], capture_output=True); ok = r.returncode == 0
        except Exception: ok = False
        dt = time.time() - t
        if ok and dt < 5: return
        log("PROBE_SLOW", round(dt, 1)); time.sleep(60)
cache = {}
def sha(p):
    if p not in cache:
        probe(); h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(16 << 20), b""): h.update(b)
        cache[p] = h.hexdigest()
    return cache[p]
def big(d):
    out = []
    for r, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(r, f)
            if os.path.islink(p) or not os.path.isfile(p): continue
            s = os.path.getsize(p)
            if s >= MIN: out.append((p, s))
    return out
freed = 0
pairs = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip()]
for g, k, d in pairs:
    kd, dd = W + k, W + d
    if kd.startswith(dd.rstrip("/") + "/") or dd.startswith(kd.rstrip("/") + "/") or kd == dd: log("SKIP_NESTED", g, k, d); continue
    if not os.path.isdir(dd): log("SKIP_GONE", g, d); continue
    if not os.path.isdir(kd): log("SKIP_NO_KEEPER_DIR", g, k); continue
    probe(); df = big(dd)
    if not df: log("SKIP_EMPTY", g, d); continue
    sizes = {s for _, s in df}; kf = [(p, s) for p, s in big(kd) if s in sizes]
    for p, s in df:
        cands = [m for m, ms in kf if ms == s and os.path.realpath(m) != os.path.realpath(p)]
        if not cands: log("KEEP_NO_SIZE_MATCH", g, p, s); continue
        hp = sha(p); m = next((m for m in cands if sha(m) == hp), None)
        if m is None: log("KEEP_HASH_DIFF", g, p, s, hp[:16]); continue
        if os.stat(m).st_ino == os.stat(p).st_ino: log("KEEP_SAME_INODE", g, p); continue
        if DRY: log("WOULD_DELETE", g, p, s, hp, "keeper", m); freed += s; continue
        probe(); r = subprocess.run(["/opt/ws_slot.sh", "rm", "--", p], capture_output=True, text=True)
        if r.returncode == 0 and not os.path.exists(p): log("DELETED", g, p, s, hp, "keeper", m); freed += s
        else: log("DELETE_FAILED", g, p, r.stderr[:200])
log("FREED_GIB", round(freed / 2**30, 1), "DRY" if DRY else "REAL")
