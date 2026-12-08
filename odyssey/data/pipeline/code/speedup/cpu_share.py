#!/usr/bin/env python3
"""cpu_share.py [SECONDS] - CPU cores used per process category over a window (reads /proc twice; read-only). speedup agent 2026-12-01."""
import os, sys, time, re, collections
W = float(sys.argv[1]) if len(sys.argv) > 1 else 30; HZ = os.sysconf("SC_CLK_TCK")
def snap():
    d = {}
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            st = open(f"/proc/{p}/stat").read(); rest = st[st.rfind(")") + 2:].split()
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")[:300]
            d[p] = (int(rest[11]) + int(rest[12]), cmd, int(rest[16]), rest[0])
        except Exception: pass
    return d
def cat(cmd):
    for pat, name in [(r"filter_docs.py --in stage4/en_web", "filter en_web"), (r"filter_docs.py --in stage4/zh", "filter zh"),
                      (r"filter_docs.py --in stage4/(\w+)", "filter other"), (r"filter_docs", "filter ?"), (r"build_reels.py --domain (\w+)", "build_reels"),
                      (r"decontam.py scan", "decon(post loop)"), (r"neardup_join.py sig", "sig(post loop)"), (r"fix_blockers/neardup_join.py cluster", "fix_blockers dedup test"),
                      (r"neardup_join.py cluster", "dedup cluster"), (r"fix_blockers/", "fix_blockers other"), (r"ingest_hf", "ingest"),
                      (r"synth/|fmt_follow|concise_reason", "fmt/synth agents"), (r"rsync|ssh ", "rsync/ssh"), (r"merge.py|dpo_train|loglik|VLLM|vllm|train", "SFT/eval (other agent)"),
                      (r"prof_stages|cpu_share", "speedup agent")]:
        if re.search(pat, cmd): return name
    return "other: " + cmd.split(" ")[0][-40:]
a = snap(); time.sleep(W); b = snap(); use = collections.Counter(); nproc = collections.Counter(); dstate = 0
for p, (t, cmd, nice, state) in b.items():
    if state == "D": dstate += 1
    if p in a and a[p][1] == cmd:
        dt = (t - a[p][0]) / HZ / W
        if dt > 0.01: use[cat(cmd) + f" [nice {nice}]"] += dt; nproc[cat(cmd) + f" [nice {nice}]"] += 1
tot = sum(use.values())
print(f"window {W}s  total cores {tot:.1f}  D-state procs {dstate}")
for k, v in use.most_common(): print(f"{v:6.2f} cores  {nproc[k]:3d} procs  {k}")
try: print(open("/sys/fs/cgroup/cpu.stat").read().split("nr_periods")[1][:80].replace("\n", " "))
except Exception: pass
