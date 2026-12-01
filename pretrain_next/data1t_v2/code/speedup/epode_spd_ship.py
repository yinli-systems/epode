#!/usr/bin/env python3
"""epode_spd_ship.py - runs ON the new pod (speedup agent 2026-12-01): feeds the Epode offload workers and finalises their results.
Ship: en_web norm shards in critical-path order (next_shards_crit, FD_FIRST_GROUPS=en_web) -> Epode spd/inbox (+ .ready), one scp stream,
  only while Epode /opt free > 165 GB, pending < 2 x workers and < 8 GB, and <= 2 other xfer-key transfer streams running (main 14:15). Claim .tlock (kept
  until finalise), then norm .shipped (next_shards / next_shards_crit / ship_to_epode4 all skip .shipped shards).
Finalise: Epode publishes into /opt/fd1t_e/decon/text + dedup/sig, which pull_epode_loop.sh brings here. When this pod's copy of the decon
  text has the worker's md5 and the sig arrays match, write clean/<g>/<s>/<b>.fdone + .stats.json, audit samples, decon/scan_e info, then
  delete the Epode copies (only files our worker produced, listed in its done record). Stop: touch logs/spd_ship.stop"""
import glob, hashlib, json, os, subprocess, sys, time
R = "/opt/fd1t"; ST = f"{R}/spd_state"; KEY = f"{R}/.ssh/xfer_ed25519"; H = "root@${POD_IP}"
SSH = ["ssh", "-i", KEY, "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-p", "<PORT>", H]
SCP = ["scp", "-q", "-i", KEY, "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes", "-P", "<PORT>"]
WORKERS = int(os.environ.get("SPD_WORKERS", "10")); FREE_MIN = 165e9; PEND_BYTES = 8e9
PY = f"{R}/venv/bin/python"
import numpy as np


def log(*a):
    with open(f"{R}/logs/spd_ship.log", "a") as f: print(time.strftime("%H:%M:%S"), *a, file=f, flush=True)


def rsh(cmd, timeout=300):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout).stdout


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def xfers():
    """number of xfer-key transfer STREAMS (an rsync/scp whose parent is not itself a matching rsync/scp, e.g. rsync's forked child)"""
    pids = set(subprocess.run(["pgrep", "-f", "^(rsync|scp) .*xfer_ed25519"], capture_output=True, text=True).stdout.split())
    n = 0
    for p in pids:
        try:
            pp = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1]
        except Exception: continue
        n += pp not in pids
    return n


def finalise():
    os.makedirs(f"{ST}/done", exist_ok=True); os.makedirs(f"{ST}/final", exist_ok=True)
    subprocess.run(["nice", "-n", "19", "rsync", "-r", "-e", " ".join(SSH[:-1]), f"{H}:/opt/fd1t_e/spd/done/", f"{ST}/done/"], capture_output=True, timeout=600)
    for j in sorted(glob.glob(f"{ST}/done/*.json")):
        key = os.path.basename(j)[:-5]
        if os.path.exists(f"{ST}/final/{key}"): continue
        r = json.load(open(j)); g, s, b = r["g"], r["s"], r["b"]
        dec = f"{R}/decon/text/{g}/{s}/{b}"; sig = f"{R}/dedup/sig/{key}.npz"
        if not (os.path.exists(dec + ".cdone") and os.path.exists(sig) and os.path.getsize(dec) == r["decon_size"]): continue   # not pulled yet
        if md5(dec) != r["decon_md5"]: log("VERIFY_FAIL decon", key); continue
        z = np.load(sig)
        if hashlib.md5(z["keys"].tobytes() + z["exact"].tobytes()).hexdigest() != r["sig_arr_md5"]: log("VERIFY_FAIL sig", key); continue
        cd = f"{R}/clean/{g}/{s}"; os.makedirs(cd, exist_ok=True)
        json.dump(r["stats"], open(f"{cd}/{b}.stats.json", "w"), ensure_ascii=False)
        if not os.path.exists(f"{cd}/{b}.fdone"): open(f"{cd}/{b}.fdone", "w").write("ok\n")
        ad = f"{R}/audit/{g}/{s}/filter_shards/{b}/shards"; os.makedirs(ad, exist_ok=True)
        json.dump(r["samples"], open(f"{ad}/{b}.samples.json", "w"), ensure_ascii=False)
        os.makedirs(f"{R}/decon/scan_e", exist_ok=True)
        json.dump(dict(dropped=r["decon_dropped"], **(r["decon_info"] or {})), open(f"{R}/decon/scan_e/{key}.info.json", "w"), ensure_ascii=False)
        rsh(f"rm -f '/opt/fd1t_e/decon/text/{g}/{s}/{b}' '/opt/fd1t_e/decon/text/{g}/{s}/{b}.cdone' '/opt/fd1t_e/dedup/sig/{key}.npz'; "
            f"mkdir -p /opt/fd1t_e/spd/final; mv '/opt/fd1t_e/spd/done/{key}.json' /opt/fd1t_e/spd/final/")
        open(f"{ST}/final/{key}", "w").write(time.strftime("%FT%TZ") + "\n")
        try: os.rmdir(f"{R}/norm/{g}/{s}/{b}.tlock")
        except OSError: pass
        log("FINAL", key, r["filter"], "sec", r["sec"], "in_MB", round(r["in_size"] / 1e6))


def ship_some():
    st = rsh("df -B1 --output=avail /opt | tail -1; du -sb /opt/fd1t_e/spd/inbox | cut -f1; find /opt/fd1t_e/spd/inbox -name '*.ready' | wc -l; "
             "ls /opt/fd1t_e/spd/claim/*/error 2>/dev/null | wc -l").split()
    if len(st) < 4: log("epode status failed", st); return
    free, pb, nready, nerr = int(st[0]), int(st[1]), int(st[2]), int(st[3])
    if nerr: log(f"WARNING {nerr} worker errors on Epode (spd/claim/*/error)")
    if free < FREE_MIN or nready >= 2 * WORKERS or pb >= PEND_BYTES:
        return
    if xfers() > 2: return                          # main 14:15: a 3rd stream is OK for new pod -> Epode /opt (never /workspace)
    env = dict(os.environ, FD_FIRST_GROUPS="en_web")
    cand = subprocess.run([PY, f"{R}/code/speedup/next_shards_crit.py", "60"], capture_output=True, text=True, env=env, cwd=R).stdout.split()
    cand = [c for c in cand if c.split("/")[1] == "en_web"]
    for f in cand[: max(0, 2 * WORKERS - nready)]:
        p = f"{R}/{f}"; g, s, b = f.split("/")[1:4]
        if os.path.exists(f"{R}/clean/{g}/{s}/{b}.fdone") or os.path.exists(p + ".shipped"): continue
        try: os.mkdir(p + ".tlock")
        except FileExistsError: continue
        ok = False
        try:
            rsh(f"mkdir -p /opt/fd1t_e/spd/inbox/{g}/{s}")
            t = time.time()
            if subprocess.run(["nice", "-n", "19"] + SCP + [p, f"{H}:/opt/fd1t_e/spd/inbox/{g}/{s}/{b}"], timeout=1800).returncode == 0:
                if rsh(f"[ $(stat -c %s '/opt/fd1t_e/spd/inbox/{g}/{s}/{b}') = {os.path.getsize(p)} ] && touch '/opt/fd1t_e/spd/inbox/{g}/{s}/{b}.ready' && echo OK").strip() == "OK":
                    open(p + ".shipped", "w").write("spd\n"); ok = True
                    log("SHIP", f, f"{os.path.getsize(p) / 1e6:.0f}MB {time.time() - t:.0f}s")
        finally:
            if not ok: os.rmdir(p + ".tlock")      # shipped: keep the claim until finalise (a filter loop holding a stale candidate list
                                                    # would otherwise re-claim it between .shipped and its own fdone check)
        if not ok: log("ship failed", f); return
        pb += os.path.getsize(p); nready += 1
        if pb >= PEND_BYTES or nready >= 2 * WORKERS: return


def main():
    os.makedirs(ST, exist_ok=True)
    while not os.path.exists(f"{R}/logs/spd_ship.stop"):
        try: finalise()
        except Exception as e: log("finalise error", repr(e))
        try: ship_some()
        except Exception as e: log("ship error", repr(e))
        time.sleep(60)
    log("stopped")


if __name__ == "__main__":
    main()
