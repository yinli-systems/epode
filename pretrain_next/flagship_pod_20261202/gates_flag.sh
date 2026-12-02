#!/bin/bash
# gates_flag.sh (2026-12-02 ~18:10Z): RESTORE_AFTER_RESTART_zh.md §5 on the flagship pod = environment verification, no model is kept:
#  (a) 30-step numeric gate (1M, FA_DISABLE_2CTA=1) vs the restored reference run v3fix_1M_fa1cta  (|dloss| <= 2e-4, gnorm rel <= 0.04%,
#      data_sha256 30/30, skipped 0)
#  (b) 4M throughput, 20 steps (median tok_s of steps 11-20, expect ~205K)   (c) 1M throughput, 120 steps (steps 40-120, expect 184-196K)
# Waits for the code overlay from the data pod (last synced item: /opt/fd1t_audit_20261201/code). One run at a time (.gpu_lock).
# 18:12Z: this pod's NVSwitch/fabric refuses NVLS multicast (CUDA error 401 at NCCL init, 'Failed to bind NVLink SHARP'), so NVLS is off
export NCCL_NVLS_ENABLE=0
export UV_CACHE_DIR=/opt/cache/uv PIP_CACHE_DIR=/opt/cache/pip HF_HOME=/opt/hf_home VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/virtualenv TMPDIR=/opt/tmp
O=/opt/flag_setup/gates.txt; say(){ echo "$(date -u +%T) $*" >> $O; }
until [ -f /opt/fd1t_audit_20261201/code/verify_reels_fast.py ]; do sleep 20; done; sleep 30
cd /opt/pretrain_next/rebuild_owner/tools
say "gate (a) start"; bash run_v3fix.sh restore_gate30_nonvls 30 FA_DISABLE_2CTA=1 > /opt/flag_setup/gate30.out 2>&1; say "gate (a) rc=$?"
/opt/te-venv/bin/python divergence.py /dev/shm/extreme_tp_20261129/runs/v3fix_1M_fa1cta /dev/shm/extreme_tp_20261129/runs/restore_gate30_nonvls > /opt/flag_setup/gate30_divergence.txt 2>&1
say "divergence: $(tail -5 /opt/flag_setup/gate30_divergence.txt | tr '\n' ' ' | cut -c1-400)"
say "throughput (b) 4M start"; bash run_v3fix_4m.sh restore_4M_nonvls > /opt/flag_setup/restore_4M_nonvls.out 2>&1; say "(b) rc=$?"
say "throughput (c) 1M start"; bash run_v3fix.sh restore_1M_nonvls 120 FA_DISABLE_2CTA=1 > /opt/flag_setup/restore_1M_nonvls.out 2>&1; say "(c) rc=$?"
/opt/te-venv/bin/python -c "
import json,statistics as s
for r,lo,hi in [('restore_4M_nonvls',11,20),('restore_1M_nonvls',40,120)]:
    try:
        L=[json.loads(l) for l in open(f'/dev/shm/extreme_tp_20261129/runs/{r}/log.jsonl') if '\"tok_s\"' in l]
        v=[e['tok_s'] for e in L if lo<=e['step']<=hi]; print(r,'median',s.median(v) if v else None,'n',len(v),'peak_gib',max(e.get('peak_gib',0) for e in L))
    except Exception as e: print(r,'ERR',e)" >> $O 2>&1
say "GATES_DONE"
