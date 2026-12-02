#!/bin/bash
# nccl_sweep_flag.sh (2026-12-02 18:47Z): with NVLS unavailable on this host the remaining 4M gap to the data pod is ~1.4%
# (202,322 vs 205,168 tok/s at step 20, NUMA already fixed). Sweep the NVLink P2P collective settings at 4M (20 steps each), then for the
# best one: 30-step numeric gate (same criteria: data_sha256 30/30, skipped 0, |dloss| <= 2e-4, gnorm rel <= 0.04%) + 1M 120-step throughput.
# Only communication settings change (reduction order may differ bitwise, as with any NCCL algorithm) - the gate decides.
export NCCL_NVLS_ENABLE=0 KF_CPU_SETS="64-95;96-127"
export UV_CACHE_DIR=/opt/cache/uv PIP_CACHE_DIR=/opt/cache/pip HF_HOME=/opt/hf_home VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/virtualenv TMPDIR=/opt/tmp
O=/opt/flag_setup/gates.txt; say(){ echo "$(date -u +%T) $*" >> $O; }
until grep -q TPUT_NUMA_DONE $O; do sleep 20; done
cd /opt/pretrain_next/rebuild_owner/tools; R=/dev/shm/extreme_tp_20261129/runs
tok20(){ /opt/te-venv/bin/python -c "
import json,sys
L=[json.loads(l) for l in open('$R/'+sys.argv[1]+'/log.jsonl') if '\"tok_s\"' in l]; v=[e['tok_s'] for e in L if e['step']>=10]
print(round(sum(v)/len(v)) if v else 0)" $1 2>/dev/null || echo 0; }
declare -A V=( [ch16]="NCCL_MIN_NCHANNELS=16 NCCL_MAX_NCHANNELS=16" [ch64]="NCCL_MIN_NCHANNELS=64 NCCL_MAX_NCHANNELS=64" [ll128]="NCCL_PROTO=LL128" [ch24]="NCCL_MIN_NCHANNELS=24 NCCL_MAX_NCHANNELS=24" )
best=numa; bv=$(tok20 restore_4M_numa); say "SWEEP baseline restore_4M_numa (steps 10,20 mean) $bv"
for k in ch16 ch64 ll128 ch24; do
  say "SWEEP $k start (${V[$k]})"; bash run_v3fix_4m.sh sweep4M_$k FA_DISABLE_2CTA=1 ${V[$k]} > /opt/flag_setup/sweep4M_$k.out 2>&1
  t=$(tok20 sweep4M_$k); say "SWEEP $k tok_s $t (baseline $bv)"; [ "$t" -gt "$bv" ] && { bv=$t; best=$k; }
done
say "SWEEP best $best $bv"
if [ $best != numa ]; then
  say "GATE30 $best start"; bash run_v3fix.sh gate30_$best 30 FA_DISABLE_2CTA=1 ${V[$best]} > /opt/flag_setup/gate30_$best.out 2>&1
  sed "s/restore_gate30_nonvls/gate30_$best/" /opt/flag_setup/gate_sha.py > /opt/flag_setup/gate_sha_$best.py
  say "GATE30 $best: $(/opt/te-venv/bin/python /opt/flag_setup/gate_sha_$best.py 2>&1 | tail -1)"
  say "TPUT1M $best start"; bash run_v3fix.sh tput1M_$best 120 FA_DISABLE_2CTA=1 ${V[$best]} > /opt/flag_setup/tput1M_$best.out 2>&1
  /opt/te-venv/bin/python -c "
import json,statistics as s
for r in ('v3fix_1M_fa1cta','restore_1M_numa','tput1M_$best'):
    L=[json.loads(l) for l in open('$R/'+r+'/log.jsonl') if '\"tok_s\"' in l]; v=[e['tok_s'] for e in L if 40<=e['step']<=120]
    print('TPUT1M', r, round(s.median(v)) if v else None, len(v))" >> $O 2>&1
fi
say "SWEEP_DONE"
