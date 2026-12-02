#!/bin/bash
# sched_test_flag.sh: this pod's GPUs are power-capped at 1100 W like the data pod's but
# clock ~3% lower at that power (1402-1425 vs 1447-1462 MHz, silicon variation) - not fixable in software. What IS different: no stuck
# 13.9 GB process on GPU0 here, so ~14 GiB more headroom than the data pod where the 4M schedule (14 rows/micro, peak 254.5 GiB) was sized.
# Test bigger micros at 4M (same 1024 rows = 4,194,304 tokens per step, same data order): s15 = 15x68+4, s16 = 16x64. Report tok_s,
# peak_gib, alloc_retries, and the per-step loss / gnorm / data_sha256 vs the reference 4M run (only summation order may differ).
export NCCL_NVLS_ENABLE=0 KF_CPU_SETS="64-95;96-127"
export UV_CACHE_DIR=/opt/cache/uv PIP_CACHE_DIR=/opt/cache/pip HF_HOME=/opt/hf_home VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/virtualenv TMPDIR=/opt/tmp
O=/opt/flag_setup/gates.txt; say(){ echo "$(date -u +%T) $*" >> $O; }
until grep -q SWEEP_DONE $O; do sleep 20; done
cd /opt/pretrain_next/rebuild_owner/tools
S15=$(python3 -c "print(','.join(['15']*68 + ['4']))"); S16=$(python3 -c "print(','.join(['16']*64))")
for k in s15 s16; do v=S15; [ $k = s16 ] && v=S16
  say "SCHED $k start"; bash run_v3fix_4m.sh sched4M_$k FA_DISABLE_2CTA=1 KF_MICRO_SCHEDULE=${!v} > /opt/flag_setup/sched4M_$k.out 2>&1; say "SCHED $k rc=$?"
done
/opt/te-venv/bin/python - >> $O 2>&1 <<'PY'
import json
R = "/dev/shm/extreme_tp_20261129/runs"
def L(r):
    try: return [json.loads(l) for l in open(f"{R}/{r}/log.jsonl")]
    except Exception: return []
ref = {e["step"]: e for e in L("v3fix_4M_fa1cta") if e.get("event") == "step_audit"}
for r in ("restore_4M_numa", "sched4M_s15", "sched4M_s16"):
    x = L(r); a = {e["step"]: e for e in x if e.get("event") == "step_audit"}; st = [s for s in sorted(a) if s in ref]
    tk = [e["tok_s"] for e in x if "tok_s" in e and e.get("step", 0) >= 10]
    pk = max([e.get("peak_gib", 0) for e in x] or [0]); ar = max([e.get("alloc_retries", 0) for e in x] or [0])
    if not st: print("SCHEDRES", r, "no step_audit (failed?)", "peak", pk); continue
    k = next(k for k in a[st[0]] if "sha" in k)
    same = sum(a[s][k] == ref[s][k] for s in st); dl = max(abs(a[s]["loss_full"] - ref[s]["loss_full"]) for s in st)
    dg = max(abs(a[s]["gnorm_full"] - ref[s]["gnorm_full"]) / ref[s]["gnorm_full"] for s in st)
    print(f"SCHEDRES {r} tok_s(mean steps>=10) {round(sum(tk)/len(tk)) if tk else None} peak_gib {pk} alloc_retries {ar} steps {len(st)} sha_same {same} max|dloss| {dl:.2e} gnorm_rel {dg*100:.3f}%")
PY
say "SCHED_DONE"
