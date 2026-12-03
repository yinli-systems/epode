#!/bin/bash
# nvls_retest_flag.sh (2026-12-02 21:28Z): after the pod restart (21:06-21:14Z) cuMulticastBindMem succeeds on this host -> NVLS
# available again. Re-test with NVLS ON (the data pod's reference configuration) + NUMA-correct CPU sets: 30-step numeric gate vs reference,
# then 4M throughput (20 steps). Compare with 202,322 (NVLS off) and the data pod's 205,168.
unset NCCL_NVLS_ENABLE; export KF_CPU_SETS="64-95;96-127"
export UV_CACHE_DIR=/opt/cache/uv PIP_CACHE_DIR=/opt/cache/pip HF_HOME=/opt/hf_home VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/virtualenv TMPDIR=/opt/tmp
O=/opt/flag_setup/gates.txt; say(){ echo "$(date -u +%T) $*" >> $O; }
cd /opt/pretrain_next/rebuild_owner/tools
say "NVLS-ON gate30 start"; bash run_v3fix.sh gate30_nvls 30 FA_DISABLE_2CTA=1 > /opt/flag_setup/gate30_nvls.out 2>&1
sed "s/restore_gate30_nonvls/gate30_nvls/" /opt/flag_setup/gate_sha.py > /opt/flag_setup/gate_sha_nvls.py
say "NVLS-ON gate30: $(/opt/te-venv/bin/python /opt/flag_setup/gate_sha_nvls.py 2>&1 | tail -1)"
say "NVLS-ON 4M start"; bash run_v3fix_4m.sh tput4M_nvls > /opt/flag_setup/tput4M_nvls.out 2>&1
/opt/te-venv/bin/python -c "
import json
for r in ('v3fix_4M_fa1cta','restore_4M_numa','tput4M_nvls'):
    try:
        L=[json.loads(l) for l in open('/dev/shm/extreme_tp_20261129/runs/'+r+'/log.jsonl')]; v=[(e['step'],round(e['tok_s'])) for e in L if 'tok_s' in e]
        print('NVLSRES', r, v, 'peak', max(e.get('peak_gib',0) for e in L))
    except Exception as e: print('NVLSRES', r, 'ERR', e)" >> $O 2>&1
grep -h -c "NVLS" /dev/shm/extreme_tp_20261129/logs/tput4M_nvls.log >> /dev/null
say "NVLS_RETEST_DONE"
