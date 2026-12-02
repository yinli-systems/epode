#!/bin/bash
# tput_numa_flag.sh: this host is 2x AMD EPYC 9555 (2 sockets, SMT off;
# node0 = CPUs 0-63, node1 = 64-127) and BOTH GPUs hang off node1. The trainer's KF_CPU_AFFINITY default KF_CPU_SETS='0-31,128-159;32-63,160-191'
# (written for the data pod's Intel layout) pinned rank0 to 0-31 and rank1 to 32-63 = the FAR socket. Re-measure with each rank on the GPU's
# socket (KF_CPU_SETS="64-95;96-127"); CPU placement only, numerics unchanged. The reels copy workers are moved to node0 (0-63) first.
export NCCL_NVLS_ENABLE=0 KF_CPU_SETS="64-95;96-127"
export UV_CACHE_DIR=/opt/cache/uv PIP_CACHE_DIR=/opt/cache/pip HF_HOME=/opt/hf_home VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/virtualenv TMPDIR=/opt/tmp
O=/opt/flag_setup/gates.txt; say(){ echo "$(date -u +%T) $*" >> $O; }
until [ "$(tail -1 $O | grep -c GATES_DONE)" = 1 ] && grep -q "(c) rc" $O && [ $(grep -c GATES_DONE $O) -ge 2 ]; do sleep 20; done
for p in $(pgrep -f restore_reels_flag.sh) $(pgrep -x rsync) $(pgrep -x md5sum); do taskset -a -cp 0-63 $p > /dev/null 2>&1; done
say "NUMA: reels copy workers moved to node0 (0-63); trainer ranks -> node1 ($KF_CPU_SETS)"
cd /opt/pretrain_next/rebuild_owner/tools
say "tput 4M numa start"; bash run_v3fix_4m.sh restore_4M_numa > /opt/flag_setup/restore_4M_numa.out 2>&1; say "4M numa rc=$?"
say "tput 1M numa start"; bash run_v3fix.sh restore_1M_numa 120 FA_DISABLE_2CTA=1 > /opt/flag_setup/restore_1M_numa.out 2>&1; say "1M numa rc=$?"
/opt/te-venv/bin/python - >> $O 2>&1 <<'PY'
import json, statistics as s
R = "/dev/shm/extreme_tp_20261129/runs"
def m(r, lo, hi):
    try:
        L = [json.loads(l) for l in open(f"{R}/{r}/log.jsonl")]
        v = [e["tok_s"] for e in L if "tok_s" in e and lo <= e.get("step", -1) <= hi]; d = [e for e in L if e.get("event") == "done"]
        aff = [e for e in L if e.get("event") == "cpu_affinity"]
        return f"median {s.median(v):.0f} n={len(v)} wall_tok_s {d[-1]['wall_tok_s']:.0f}" if v and d else "n/a", (aff[:1] or [{}])[0].get("cpus", [])[:2]
    except Exception as e: return f"ERR {e}", None
for r, lo, hi in [("v3fix_4M_fa1cta", 11, 20), ("restore_4M_nonvls", 11, 20), ("restore_4M_numa", 11, 20),
                  ("v3fix_1M_fa1cta", 40, 120), ("restore_1M_nonvls", 40, 120), ("restore_1M_numa", 40, 120)]:
    print("TPUT", r, *m(r, lo, hi))
PY
say "TPUT_NUMA_DONE"
