#!/usr/bin/env python3
"""epode_spd_worker.py - runs ON the Epode pod (speedup agent 2026-12-01). One process = one worker; start N of them (taskset, nice 19).
Inbox  /opt/fd1t_e/spd/inbox/<g>/<s>/<shard> (+ <shard>.ready written by the new-pod shipper after the transfer finished).
Per shard, with an md5-identical copy of the new pod's code in /opt/fd1t_e/spd/code (same functions the new pod runs):
  1 filter_docs.run_shard (exactly what `filter_docs.py --in stage4/<g>/<s>/<b> --procs 1` does per shard; source = shard name)
  2 decontam.scan_shard (new-pod master_index13, min-hits 1, materialize) -> spd/out/decon/<g>/<s>/<b>
  3 neardup_join.sig_shard on the decon output -> spd/out/sig
  4 publish: sig -> /opt/fd1t_e/dedup/sig/<g>__<s>__<b>.npz (atomic rename), then decon text -> /opt/fd1t_e/decon/text/<g>/<s>/<b>,
    then its .cdone (so pull_epode_loop.sh never sees a .cdone without the body / sig), then spd/done/<g>__<s>__<b>.json (sizes, md5,
    stats, scan info) for the shipper's verification. Inbox shard + clean intermediate deleted (our own files).
Yield: before claiming a shard (20 s probe): wait if visible non-worker processes (long-context SFT / other project) use > 2 cores
while the cgroup is throttled in > 10% of periods, or they use > 12 cores, or /opt free < 160 GB.
Stop: touch /opt/fd1t_e/spd/stop (current shard finishes)."""
import glob, hashlib, json, os, shutil, sys, time
CODE = "/opt/fd1t_e/spd/code"; IDX = "/opt/fd1t_e/spd/master_index13.npz"
SP = os.environ.get("SPD_RUN", "/opt/fd1t_e/spd")      # inbox / work / done / logs (tests use a separate dir)
E = os.environ.get("SPD_PUB", "/opt/fd1t_e")            # publish root: decon/text + dedup/sig (pulled by pull_epode_loop.sh)
ONCE = os.environ.get("SPD_ONCE", "0") == "1"
sys.path[:0] = [f"{CODE}/pipeline", f"{CODE}/pipeline/lib"]
import numpy as np
import filter_docs as F, decontam as D, neardup_join as NJ
THR_MAX = float(os.environ.get("SPD_THR_MAX", "0.10")); OTHERS_MAX = float(os.environ.get("SPD_OTHERS_MAX", "12")); FREE_MIN = int(os.environ.get("SPD_FREE_MIN_GB", "160")) * 10**9
WID = os.environ.get("SPD_WID", str(os.getpid()))


def log(*a):
    with open(f"{SP}/logs/worker_{WID}.log", "a") as f: print(time.strftime("%H:%M:%S"), *a, file=f, flush=True)


def cg_stat():
    d = {}
    for l in open("/sys/fs/cgroup/cpu.stat"):
        k, v = l.split(); d[k] = int(v)
    return d


def others_ticks():
    """CPU ticks of every visible process that is not one of our workers (the cgroup's usage_usec on Epode also counts processes
    outside this container's view and exceeds cpu.max, so it is not usable as a load signal; measured 2026-12-01)."""
    t = 0
    for q in os.listdir("/proc"):
        if not q.isdigit(): continue
        try:
            if b"epode_spd_worker" in open(f"/proc/{q}/cmdline", "rb").read(): continue
            st = open(f"/proc/{q}/stat").read(); r = st[st.rfind(")") + 2:].split(); t += int(r[11]) + int(r[12])
        except Exception: pass
    return t


def busy():
    c0 = cg_stat(); o0 = others_ticks(); time.sleep(20); c1 = cg_stat(); o1 = others_ticks()
    thr = (c1["nr_throttled"] - c0["nr_throttled"]) / max(1, c1["nr_periods"] - c0["nr_periods"])
    others = max(0, o1 - o0) / os.sysconf("SC_CLK_TCK") / 20
    free = shutil.disk_usage("/opt").free
    # 14:30: throttling alone is not a reason to yield: with no visible co-tenant (others ~0) it comes from load outside this container's
    # view (Epode usage_usec ~32 cores > cpu.max 23.8 with only our workers visible). Yield when a visible job (long-context SFT, other
    # project) is active and the cgroup is throttled, or when visible others exceed OTHERS_MAX, or disk is low.
    return (thr > THR_MAX and others > 2) or others > OTHERS_MAX or free < FREE_MIN, f"throttled {thr:.0%} others {others:.1f}", free / 1e9


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def sig_arr_md5(p):
    z = np.load(p); return hashlib.md5(z["keys"].tobytes() + z["exact"].tobytes()).hexdigest()


def one(p):
    g, s, b = p.split("/")[-3:]
    W = f"{SP}/work/{WID}"; shutil.rmtree(W, ignore_errors=True)
    t0 = time.time()
    cl_dir = f"{W}/clean/{g}/{s}"; os.makedirs(cl_dir, exist_ok=True)
    _, res = F.run_shard((p, cl_dir, f"{W}/audit/{g}/{s}/filter_shards/{b}", "auto", b)); t1 = time.time()
    cl = f"{cl_dir}/{b}"; dec = f"{W}/decon/{g}/{s}/{b}"; scan = f"{W}/scan.npz"
    _, ndrop, info = D.scan_shard((cl, scan, 1, dec)); t2 = time.time()
    sig = f"{W}/sig.npz"; NJ.sig_shard((dec, sig)); t3 = time.time()
    key = f"{g}__{s}__{b}"
    rec = dict(g=g, s=s, b=b, filter=res, decon_dropped=ndrop, decon_info=info, stats=json.load(open(cl + ".stats.json")),
               decon_size=os.path.getsize(dec), decon_md5=md5(dec), sig_size=os.path.getsize(sig), sig_md5=md5(sig), sig_arr_md5=sig_arr_md5(sig),
               samples=json.load(open(f"{W}/audit/{g}/{s}/filter_shards/{b}/shards/{b}.samples.json")),
               sec=dict(filter=round(t1 - t0, 1), decon=round(t2 - t1, 1), sig=round(t3 - t2, 1)), in_size=os.path.getsize(p), worker=WID,
               code_md5={m: md5(f"{CODE}/pipeline/{m}") for m in ("filter_docs.py", "decontam.py", "neardup_join.py", "lib/quality_next.py")},
               env={k: os.environ.get(k, "") for k in ("FD_FAST_REP", "FD_FAST_LID", "FD_EARLY_TRUNC", "DECON_BITMAP")}, done_utc=time.strftime("%FT%TZ", time.gmtime()))
    os.makedirs(f"{E}/dedup/sig", exist_ok=True); os.makedirs(f"{E}/decon/text/{g}/{s}", exist_ok=True)
    shutil.move(sig, f"{E}/dedup/sig/{key}.npz.spdtmp"); os.replace(f"{E}/dedup/sig/{key}.npz.spdtmp", f"{E}/dedup/sig/{key}.npz")
    shutil.move(dec, f"{E}/decon/text/{g}/{s}/{b}.spdtmp"); os.replace(f"{E}/decon/text/{g}/{s}/{b}.spdtmp", f"{E}/decon/text/{g}/{s}/{b}")
    open(f"{E}/decon/text/{g}/{s}/{b}.cdone", "w").write("ok\n")
    json.dump(rec, open(f"{SP}/done/{key}.json.tmp", "w"), ensure_ascii=False); os.replace(f"{SP}/done/{key}.json.tmp", f"{SP}/done/{key}.json")
    os.remove(p); os.remove(p + ".ready"); shutil.rmtree(W, ignore_errors=True)
    log("done", key, res, rec["sec"], f"in {rec['in_size']/1e6:.0f}MB")


def main():
    for d in ("logs", "done", "work", "claim"): os.makedirs(f"{SP}/{d}", exist_ok=True)
    z = np.load(IDX); D.S.grams, D.S.bench, D.S.names = z["grams"], z["bench"], z["names"]
    if os.environ.get("DECON_BITMAP", "0") == "1": D.build_bits()       # exact prefilter (speedup 2026-12-01), identical output
    F.LID.load(); log("start", "env", {k: os.environ.get(k) for k in ("FD_FAST_REP", "FD_FAST_LID", "FD_EARLY_TRUNC", "DECON_BITMAP")})
    while not os.path.exists(f"{SP}/stop") and not os.path.exists("/opt/fd1t_e/spd/stop"):
        todo = sorted(r[:-6] for r in glob.glob(f"{SP}/inbox/*/*/*.ready"))
        took = False
        todo = [p for p in todo if not os.path.exists(f"{SP}/claim/{os.path.basename(p)}")]
        if todo:                                       # one 20 s load probe per claim round (not per candidate: avoids a slow ramp-up)
            b, cores, free = busy()
            if b: log(f"yield: {cores}, free {free:.0f} GB"); todo = []
        for p in todo:
            c = f"{SP}/claim/{os.path.basename(p)}"
            try: os.mkdir(c)
            except FileExistsError: continue
            try: one(p); took = True
            except Exception as e: log("ERROR", p, repr(e)); open(c + "/error", "w").write(repr(e))
            break
        if not took:
            if ONCE and not todo: break
            time.sleep(30)
    log("stopped")


if __name__ == "__main__":
    main()
