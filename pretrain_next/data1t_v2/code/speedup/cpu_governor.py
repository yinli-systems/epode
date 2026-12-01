#!/usr/bin/env python3
"""cpu_governor.py - keeps the new pod's GPU jobs from starving (speedup agent 2026-12-01, after main's request: total container use
<= ~46 of 54.4 cores while any GPU process runs, and no growth in nr_throttled).
Every 20 s: cgroup usage + throttling, CPU of our filter processes (filter_docs.py --in stage4/..., loops nf4/nf5), GPU busy =
`nvidia-smi --query-compute-apps` lists any process. Filter CPU budget K = BUDGET(46 GPU busy / 52 idle) - others, minus 4 per window
with throttling; K moves down fast (any amount) and up slowly (+2 per step); clamp [MIN_K 4, MAX_K 40].
Applies K by re-pinning (taskset -a -p) every governed process onto the first K CPUs of POOL (no kill, they just get fewer cores) and writes
logs/nf5_maxi = K so loop v5 starts no more instances than cores. Log: logs/cpu_governor.log. Stop: touch logs/cpu_governor.stop"""
import os, re, subprocess, time
R = "/opt/fd1t"; HZ = os.sysconf("SC_CLK_TCK"); W = 20
BUSY_BUDGET = float(os.environ.get("GOV_BUDGET_GPU", "46")); IDLE_BUDGET = float(os.environ.get("GOV_BUDGET_IDLE", "52"))
MIN_K, MAX_K = 6, 72
POOL = list(range(128, 168)) + list(range(186, 236))      # never 168-185 (dedup cluster pin); first K CPUs of this list are used


def cpuset(k):
    return ",".join(map(str, POOL[:k]))
# v2 14:05: ALL our data-pipeline workers share one CPU set of K cores (filters nf4/nf5, post loop decon/sig, build_reels, speedup tests);
# nice still orders them inside the set (reels nice 5 > filters/post nice 19). Not governed: the dedup cluster (single thread, critical
# path, keeps its own pin), fix_blockers, ingest, other agents (they count as 'others').
PAT = re.compile(rb"^/opt/fd1t/venv/bin/python (/opt/fd1t/code/pipeline/(filter_docs|filter_docs_spd|decontam|neardup_join_spd)\.py|"
                 rb"/opt/fd1t/code/pipeline/neardup_join\.py sig|code/build_reels\.py)")


def cg():
    d = {}
    for l in open("/sys/fs/cgroup/cpu.stat"):
        k, v = l.split(); d[k] = int(v)
    return d


LOW = re.compile(rb"pipeline/(filter_docs|filter_docs_spd|decontam)\.py|pipeline/neardup_join\.py sig")
LOW_MAX = int(os.environ.get("GOV_LOW_MAX", "72"))   # 14:45 (main: launch-first priorities): filters + post-loop decon/sig capped to the first
                                                   # LOW_MAX CPUs of the set; build_reels / speedup tests use all K (and nice 5 wins the overlap)
LOWSET = set()


def filter_pids():
    out = {}
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ")
            if not PAT.search(cmd): continue
            if LOW.search(cmd): LOWSET.add(p)
            st = open(f"/proc/{p}/stat").read(); r = st[st.rfind(")") + 2:].split()
            out[p] = int(r[11]) + int(r[12])
        except Exception: pass
    return out


def gpu_busy():
    """18:50: a GPU counts as busy when its utilization is > 10% in any of 3 samples (1 s apart). A compute-app listing is not enough: a
    process stuck in D state on the hung /workspace mount still holds 13.5 GB of GPU0 at 0% utilization, which kept the budget at 46."""
    try:
        for _ in range(3):
            o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
            if any(int(x) > 10 for x in o.split() if x.strip().isdigit()): return True
            time.sleep(1)
        return False
    except Exception:
        return True                                   # unknown -> assume busy (conservative)


def log(*a):
    with open(f"{R}/logs/cpu_governor.log", "a") as f: print(time.strftime("%H:%M:%S"), *a, file=f, flush=True)


def main():
    K = int(os.environ.get("GOV_START_K", "16"))
    while not os.path.exists(f"{R}/logs/cpu_governor.stop"):
        c0 = cg(); f0 = filter_pids(); time.sleep(W); c1 = cg(); f1 = filter_pids()
        use = (c1["usage_usec"] - c0["usage_usec"]) / 1e6 / W
        thr = c1["nr_throttled"] - c0["nr_throttled"]; per = max(1, c1["nr_periods"] - c0["nr_periods"])
        fcpu = sum(max(0, t - f0.get(p, t)) for p, t in f1.items()) / HZ / W
        others = max(0.0, use - fcpu); busy = gpu_busy(); budget = BUSY_BUDGET if busy else IDLE_BUDGET
        tgt = int(budget - others) - (4 if thr > 0.1 * per else 0)
        newK = max(MIN_K, min(MAX_K, tgt if tgt < K else min(tgt, K + 2)))
        lowK = max(2, min(newK, LOW_MAX)) if busy else newK     # GPUs idle: filters/post may fill all K (reels still win by nice 5)
        for p in f1:
            subprocess.run(["taskset", "-a", "-p", "-c", cpuset(lowK if p in LOWSET else newK), p], capture_output=True)
        open(f"{R}/logs/nf5_maxi.tmp", "w").write(f"{max(2, min(lowK, newK // 2))}\n"); os.replace(f"{R}/logs/nf5_maxi.tmp", f"{R}/logs/nf5_maxi")
        log(f"use {use:.1f} data {fcpu:.1f} others {others:.1f} throttled {thr}/{per} gpu_busy {busy} budget {budget:.0f} K {K}->{newK} low {lowK} data_procs {len(f1)}")
        K = newK
    log("stopped")


if __name__ == "__main__":
    main()
